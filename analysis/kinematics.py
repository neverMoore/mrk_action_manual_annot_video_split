"""
由 landmark 序列计算运动学量：位置、角度、速度、角速度、加速度、角加速度。

输入约定
--------
seq: List[Optional[np.ndarray]]
    来自 estimating.estimate_landmarks() 的返回值，每个元素为 (33, 3) 的
    归一化关键点数组，或 None（该帧未检测到人体）。
    为了后续基于帧索引做差分，内部会把 None 帧置为 NaN，保持帧序号对齐。

坐标系与单位
------------
- x: 归一化 [0,1]，向右为正
- y: 归一化 [0,1]，向下为正（注意屏幕坐标 y 轴向下）
- z: 相对深度
- 时间单位: 秒
- 速度单位: 归一化长度 / 秒（不是米/秒，除非提供 scale）
- 角度单位: 度(deg)
- 角速度单位: 度 / 秒

实现要点
--------
1. 所有基于帧的差分都使用帧索引对齐的 NaN 感知差分（np.gradient / 手动差分），
   对缺失帧做“前向填充 + 掩码”，避免 None 造成的时间错位。
2. 提供可选的平滑（滑动平均 / Savitzky-Golay）以抑制抖动，因为 MediaPipe
   的单帧关键点存在抖动，直接差分速度噪声很大。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import landmarks as lm


# ==========================================================================
# 基础工具
# ==========================================================================
def to_array(seq: Sequence[Optional[np.ndarray]]) -> np.ndarray:
    """
    将 seq 转换为 (T, 33, 3) 的 float 数组，None 帧填充为 NaN。

    返回
    ----
    np.ndarray, shape (T, 33, 3)
    """
    if len(seq) == 0:
        return np.empty((0, lm.NUM_LANDMARKS, 3), dtype=np.float32)

    frames = []
    for item in seq:
        if item is None:
            frames.append(np.full((lm.NUM_LANDMARKS, 3), np.nan, dtype=np.float32))
        else:
            arr = np.asarray(item, dtype=np.float32)
            if arr.shape[0] < lm.NUM_LANDMARKS:
                pad = np.full((lm.NUM_LANDMARKS - arr.shape[0], arr.shape[1]), np.nan, dtype=np.float32)
                arr = np.vstack([arr, pad])
            frames.append(arr[:, :3])
    return np.stack(frames, axis=0)


def valid_mask(seq_arr: np.ndarray) -> np.ndarray:
    """
    每帧是否有效（即该帧所有关键点均非 NaN）。返回 shape (T,) 的 bool 数组。
    NaN 帧来自 estimate_landmarks 返回 None 的帧。
    """
    if seq_arr.shape[0] == 0:
        return np.zeros((0,), dtype=bool)
    return ~np.isnan(seq_arr).any(axis=(1, 2))


def fill_missing(seq_arr: np.ndarray) -> np.ndarray:
    """
    对缺失帧做前向填充（优先）+ 后向填充，用于差分时避免 NaN 传播。
    返回填充后的副本。
    """
    arr = seq_arr.copy()
    T = arr.shape[0]
    if T == 0:
        return arr
    valid = valid_mask(arr)
    if not valid.any():
        return arr

    # 以帧是否有效为粒度做插值：先对每个 (点, 维度) 沿时间做线性插值
    idx = np.arange(T)
    good = np.where(valid)[0]
    for k in range(arr.shape[1]):
        for c in range(arr.shape[2]):
            col = arr[:, k, c]
            mask = ~np.isnan(col)
            if mask.sum() >= 2:
                col[:] = np.interp(idx, idx[mask], col[mask])
            elif mask.sum() == 1:
                col[:] = col[mask][0]
    return arr


def smooth(seq_arr: np.ndarray, window: int = 5, polyorder: int = 2) -> np.ndarray:
    """
    对关键点时间序列做平滑，以抑制抖动。

    优先使用 scipy.signal.savgol_filter（保形较好），若未安装则退化为
    滑动平均。返回与输入 shape 相同的平滑结果。
    """
    if window < 3 or seq_arr.shape[0] < 3:
        return seq_arr.copy()
    window = min(window, seq_arr.shape[0] if seq_arr.shape[0] % 2 == 1 else seq_arr.shape[0] - 1)
    if window < 3:
        return seq_arr.copy()

    try:
        from scipy.signal import savgol_filter  # type: ignore

        return savgol_filter(seq_arr, window_length=window, polyorder=min(polyorder, window - 1), axis=0)
    except Exception:
        # 滑动平均替代
        kernel = np.ones(window) / window
        out = np.empty_like(seq_arr)
        for k in range(seq_arr.shape[1]):
            for c in range(seq_arr.shape[2]):
                out[:, k, c] = np.convolve(seq_arr[:, k, c], kernel, mode="same")
        return out


# ==========================================================================
# 角度
# ==========================================================================
def angle_between(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    计算两个向量之间的夹角（度）。支持批量：v1, v2 shape 为 (..., 2) 或 (..., 3)。
    返回 shape (...) 的角度数组，范围 [0, 180]。
    """
    eps = 1e-8
    n1 = np.linalg.norm(v1, axis=-1)
    n2 = np.linalg.norm(v2, axis=-1)
    cos = np.sum(v1 * v2, axis=-1) / (n1 * n2 + eps)
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def joint_angle_series(
    seq_arr: np.ndarray,
    joint: str,
    use_3d: bool = False,
) -> np.ndarray:
    """
    计算单个关节角度随时间的序列。

    参数
    ----
    seq_arr : np.ndarray (T, 33, 3)，来自 to_array()
    joint : str，JOINTS 中的关节名，如 "left_knee"
    use_3d : bool，是否使用 3D（含 z）计算角度；False 时仅用 x, y。

    返回
    ----
    np.ndarray, shape (T,)，单位为度；无效帧为 NaN。
    """
    if joint not in lm.JOINTS:
        raise KeyError(f"未知关节: {joint}, 可选: {list(lm.JOINTS)}")
    a, b, c = lm.JOINTS[joint]

    dims = 3 if use_3d else 2
    pa = seq_arr[:, a, :dims]
    pb = seq_arr[:, b, :dims]
    pc = seq_arr[:, c, :dims]

    v1 = pa - pb
    v2 = pc - pb
    return angle_between(v1, v2)


def all_joint_angles(seq_arr: np.ndarray, use_3d: bool = False) -> Dict[str, np.ndarray]:
    """
    计算所有关节的角度时间序列。返回 {关节名: (T,) 数组}。
    """
    return {name: joint_angle_series(seq_arr, name, use_3d) for name in lm.JOINTS}


# ==========================================================================
# 位置 / 速度 / 加速度
# ==========================================================================
def landmark_positions(seq_arr: np.ndarray, landmark: int) -> np.ndarray:
    """返回某个关键点的位置时间序列，shape (T, 3)。"""
    return seq_arr[:, landmark, :].copy()


def _gradient_over_time(values: np.ndarray, dt: float) -> np.ndarray:
    """
    对时间序列求导。values shape (T,) 或 (T, D)。dt 为帧间隔（秒）。
    NaN 会被视为无效并向前后传播（调用方应已 fill_missing）。
    """
    if values.shape[0] < 2:
        return np.zeros_like(values)
    if dt <= 0:
        dt = 1 / 30.0
    return np.gradient(values, dt, axis=0)


def landmark_velocity(
    seq_arr: np.ndarray,
    landmark: int,
    fps: float = 30.0,
    use_3d: bool = False,
) -> np.ndarray:
    """
    某个关键点的速度时间序列，shape (T, 2 或 3)，单位 归一化长度/秒。

    说明：对位置做中心差分（np.gradient）。调用前建议先 fill_missing + smooth。
    """
    pos = seq_arr[:, landmark, : (3 if use_3d else 2)]
    return _gradient_over_time(pos, 1.0 / fps)


def landmark_speed(
    seq_arr: np.ndarray,
    landmark: int,
    fps: float = 30.0,
    use_3d: bool = False,
) -> np.ndarray:
    """某个关键点的速率（速度模长）时间序列，shape (T,)。"""
    v = landmark_velocity(seq_arr, landmark, fps, use_3d)
    return np.linalg.norm(v, axis=1)


def landmark_acceleration(
    seq_arr: np.ndarray,
    landmark: int,
    fps: float = 30.0,
    use_3d: bool = False,
) -> np.ndarray:
    """某个关键点的加速度时间序列，shape (T, 2 或 3)。"""
    vel = landmark_velocity(seq_arr, landmark, fps, use_3d)
    return _gradient_over_time(vel, 1.0 / fps)


def all_landmark_speeds(
    seq_arr: np.ndarray,
    fps: float = 30.0,
    use_3d: bool = False,
) -> Dict[str, np.ndarray]:
    """所有关键点的速率时间序列，{关键点名: (T,)}。"""
    out = {}
    for i in range(lm.NUM_LANDMARKS):
        out[lm.LANDMARK_NAMES[i]] = landmark_speed(seq_arr, i, fps, use_3d)
    return out


# ==========================================================================
# 角速度 / 角加速度
# ==========================================================================
def joint_angular_velocity(
    seq_arr: np.ndarray,
    joint: str,
    fps: float = 30.0,
    use_3d: bool = False,
) -> np.ndarray:
    """
    关节角速度时间序列，shape (T,)，单位 度/秒。
    """
    angles = joint_angle_series(seq_arr, joint, use_3d)
    return _gradient_over_time(angles, 1.0 / fps)


def joint_angular_acceleration(
    seq_arr: np.ndarray,
    joint: str,
    fps: float = 30.0,
    use_3d: bool = False,
) -> np.ndarray:
    """关节角加速度时间序列，shape (T,)，单位 度/秒^2。"""
    omega = joint_angular_velocity(seq_arr, joint, fps, use_3d)
    return _gradient_over_time(omega, 1.0 / fps)


# ==========================================================================
# 躯干姿态
# ==========================================================================
def torso_inclination(seq_arr: np.ndarray) -> np.ndarray:
    """
    躯干与竖直方向的夹角（度），shape (T,)。
    以 左右肩中点 -> 左右髋中点 的向量，与竖直向量比较。
    直立时接近 0，弯腰/前倾时增大。
    """
    shoulder_mid = (seq_arr[:, lm.LEFT_SHOULDER, :2] + seq_arr[:, lm.RIGHT_SHOULDER, :2]) / 2.0
    hip_mid = (seq_arr[:, lm.LEFT_HIP, :2] + seq_arr[:, lm.RIGHT_HIP, :2]) / 2.0
    torso = shoulder_mid - hip_mid  # 从髋指向肩
    # 竖直向上向量（图像 y 向下，因此向上为 (0, -1)）
    up = np.array([0.0, -1.0])
    return angle_between(torso, up)


def torso_rotation(seq_arr: np.ndarray) -> np.ndarray:
    """
    肩线与水平方向夹角（度），shape (T,)。用于反映转体/侧倾。
    """
    left = seq_arr[:, lm.LEFT_SHOULDER, :2]
    right = seq_arr[:, lm.RIGHT_SHOULDER, :2]
    shoulder_vec = left - right
    horizontal = np.array([1.0, 0.0])
    return angle_between(shoulder_vec, horizontal)


# ==========================================================================
# 对称性 / 稳定性
# ==========================================================================
def symmetry_score(
    angles: Dict[str, np.ndarray],
    pairs: Optional[List[Tuple[str, str]]] = None,
) -> np.ndarray:
    """
    左右对称度时间序列，shape (T,)，范围 [0, 1]，1 表示完全对称。

    对称度 = 1 - |left - right| / 180，对每个关节对求平均。
    """
    if pairs is None:
        pairs = lm.LEFT_RIGHT_PAIRS
    diffs = []
    for left, right in pairs:
        if left in angles and right in angles:
            diffs.append(np.abs(angles[left] - angles[right]))
    if not diffs:
        return np.ones((angles[next(iter(angles))].shape[0],))
    diffs_arr = np.vstack(diffs)
    mean_diff = np.nanmean(diffs_arr, axis=0)
    return np.clip(1.0 - mean_diff / 180.0, 0.0, 1.0)


def jerk(
    seq_arr: np.ndarray,
    landmark: int,
    fps: float = 30.0,
    use_3d: bool = False,
) -> np.ndarray:
    """
    某个关键点的 jerk（加速度的导数 / 抖动度量），shape (T,)。
    jerk 越小动作越平滑。这里返回每帧 jerk 的模长。
    """
    acc = landmark_acceleration(seq_arr, landmark, fps, use_3d)
    j = _gradient_over_time(acc, 1.0 / fps)
    return np.linalg.norm(j, axis=1)


# ==========================================================================
# 一站式汇总
# ==========================================================================
def analyze_sequence(
    seq: Sequence[Optional[np.ndarray]],
    fps: float = 30.0,
    use_3d: bool = False,
    smooth_window: int = 5,
) -> Dict[str, object]:
    """
    对 estimate_landmarks 的输出做一次完整分析，返回一个可序列化的字典。

    返回字典包含：
    - "fps": float
    - "num_frames": int
    - "valid_mask": (T,) bool
    - "angles": {关节名: (T,)}                关节角度（度）
    - "angular_velocity": {关节名: (T,)}      角速度（度/秒）
    - "angular_acceleration": {关节名: (T,)}  角加速度（度/秒^2）
    - "speeds": {关键点名: (T,)}              关键点速率（归一化单位/秒）
    - "velocity": {(名称): (T, 2/3)}          关键点速度向量
    - "torso_inclination": (T,)               躯干倾角（度）
    - "torso_rotation": (T,)                  肩线倾角（度）
    - "symmetry": (T,)                        左右对称度 [0,1]
    """
    raw = to_array(seq)
    T = raw.shape[0]
    valid = valid_mask(raw)

    # 差分前：插值填补 + 平滑
    filled = fill_missing(raw)
    smoothed = smooth(filled, window=smooth_window) if T > 0 else filled

    angles = all_joint_angles(smoothed, use_3d=use_3d)
    ang_vel = {k: _gradient_over_time(v, 1.0 / fps) for k, v in angles.items()}
    ang_acc = {k: _gradient_over_time(v, 1.0 / fps) for k, v in ang_vel.items()}

    speeds = all_landmark_speeds(smoothed, fps=fps, use_3d=use_3d)
    velocity = {
        lm.LANDMARK_NAMES[i]: landmark_velocity(smoothed, i, fps=fps, use_3d=use_3d)
        for i in range(lm.NUM_LANDMARKS)
    }

    # 把无效帧的角度/速度重新置为 NaN，避免被误用
    if T > 0 and not valid.all():
        invalid = ~valid
        for d in (angles, ang_vel, ang_acc):
            for k in d:
                d[k][invalid] = np.nan
        for k in speeds:
            speeds[k][invalid] = np.nan
        for k in velocity:
            velocity[k][invalid] = np.nan

    torso_inc = torso_inclination(smoothed)
    torso_rot = torso_rotation(smoothed)
    sym = symmetry_score(angles)

    return {
        "fps": float(fps),
        "num_frames": int(T),
        "valid_mask": valid,
        "angles": angles,
        "angular_velocity": ang_vel,
        "angular_acceleration": ang_acc,
        "speeds": speeds,
        "velocity": velocity,
        "torso_inclination": torso_inc,
        "torso_rotation": torso_rot,
        "symmetry": sym,
    }
