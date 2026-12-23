# -*- coding: utf-8 -*-
"""Pseudo3d —— 纯 2D landmarks 的躯干 yaw 与关节角估计（2.5D）

只使用 MediaPipe ``pose_landmarks`` 的 2D (x, y)。**不使用 pose_world_landmarks**
（其深度不可信，尤其人体转动时）。

核心做法（Pseudo 3D / 2.5D）
----------------------------
用 2D 像素构造「躯干局部坐标系」：

    up      = normalize( 肩中点 - 髋中点 )                 # 竖直轴
    right   = normalize( 肩线 - (肩线·up)·up )             # 水平轴（去 up 分量）
    forward = normalize( up × right )                      # 第三轴

yaw 由「肩线在像平面上的长度」反推（人绕竖直轴转 yaw，肩宽按 cos 缩短）：

    d_pix    = |肩线 - (肩线·up)·up|      （肩宽像素）
    cos(yaw) = d_pix / d0                 （d0 = 正对相机时的肩宽像素）
    yaw      = arccos(clip(d_pix / d0))   （**只给绝对值**，0~90°）

关节角用 2D 像素算，但需按 yaw 做**透视校正**（反投影 → 绕轴转 -yaw → 重投影）:

    像素 (u,v) --反投影(z_ref)--> 3D --绕 up 转 -yaw--> 3D' --重投影--> 像素 (u',v')

前提：肩-肘-髋三点近似共面（健身动作基本成立）；bentover-fly 不满足。

内参
----
· 有内参：``Pseudo3D(camera=dict(fx, fy, cx, cy))`` → cx,cy 用真实主点（校正误差归零）。
· 无内参：只给 ``image_shape`` → cx,cy 退回图像中心 (W/2, H/2)（有微小残留）。
  fx,fy 只用于反投影/重投影（二者相互抵消，对角度无影响）。

z_ref
-----
外部输入（trunk 与相机的距离）。由调用方用其它方式得到。

@author: mabei
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# MediaPipe Pose 关键点索引
# ---------------------------------------------------------------------------
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26

# 躯干四点：左肩、右肩、左髋、右髋
TRUNK_INDEX = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)

# 关节角三点组：(名称, (a, 顶点, b))
JOINT_TRIPLETS: Tuple[Tuple[str, Tuple[int, int, int]], ...] = (
    ("hip", (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE)),
    ("elbow", (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST)),
    ("shoulder", (LEFT_SHOULDER, LEFT_ELBOW, LEFT_HIP)),
)

# 默认 d0（正对相机时肩宽像素）：仅在没有 d0、也没有历史时的兜底先验。
DEFAULT_D0 = 100.0

# ---------------------------------------------------------------------------
# 相机
# ---------------------------------------------------------------------------
@dataclass
class CameraParams:
    """相机内参，fx / fy / cx / cy 均为像素单位。"""

    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def from_any(
        cls,
        camera: Optional[Union[Dict[str, float], "CameraParams", np.ndarray]] = None,
        image_shape: Optional[Sequence[int]] = None,
    ) -> "CameraParams":
        """从 dict / 3x3 矩阵 / CameraParams / image_shape=(H, W) 构造。"""
        if isinstance(camera, CameraParams):
            return camera
        if camera is None:
            if image_shape is None:
                raise ValueError("需要 camera(fx,fy,cx,cy) 或 image_shape=(H, W) 之一")
            h, w = int(image_shape[0]), int(image_shape[1])
            return cls(fx=float(w), fy=float(h), cx=w / 2.0, cy=h / 2.0)
        if isinstance(camera, dict):
            keys = ("fx", "fy", "cx", "cy")
            missing = [k for k in keys if k not in camera]
            if missing:
                raise ValueError(f"camera dict 缺少字段 {missing}，当前: {camera!r}")
            return cls(**{k: float(camera[k]) for k in keys})
        arr = np.asarray(camera, dtype=np.float64)
        if arr.shape == (3, 3):
            return cls(
                fx=float(arr[0, 0]),
                fy=float(arr[1, 1]),
                cx=float(arr[0, 2]),
                cy=float(arr[1, 2]),
            )
        raise ValueError(f"无法解析 camera: {camera!r}")

    @property
    def K(self) -> np.ndarray:
        return np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def focal(self) -> float:
        return 0.5 * (self.fx + self.fy)


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def _as_array(landmarks: Any, min_dim: int = 2) -> np.ndarray:
    arr = np.asarray(landmarks, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < min_dim:
        raise ValueError("landmarks 需要 shape (N, >=%d)，当前 shape=%s"
                         % (min_dim, arr.shape))
    return arr


def _normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v * 0.0 if n < eps else v / n


def _looks_normalized(xy: np.ndarray) -> bool:
    """数值是否落在 [0,1] 附近（归一化坐标），而不是像素坐标。"""
    if xy.size == 0:
        return False
    return float(np.min(xy)) >= -0.05 and float(np.max(xy)) <= 1.05


# ---------------------------------------------------------------------------
# 结果容器
# ---------------------------------------------------------------------------
@dataclass
class Pseudo2DResult:
    """单帧结果（纯 2D）。"""

    yaw: Optional[float] = None                     # 躯干 yaw 绝对值（度）
    d_pix: Optional[float] = None                   # 肩宽像素（肩线 ⊥ up 分量）
    d0: Optional[float] = None                      # 本帧使用的 d0（正对相机肩宽像素）
    d0_mean: Optional[float] = None                 # 历史 d0 均值
    up: Optional[np.ndarray] = None                 # 躯干竖直轴 (2,)
    right: Optional[np.ndarray] = None              # 躯干水平轴 (2,)
    forward: Optional[np.ndarray] = None            # 第三轴 (2,)
    joint_angles: Optional[Dict[str, Dict[str, Optional[float]]]] = None
    joint_angles_lr: Optional[Dict[str, Dict[str, Dict[str, Optional[float]]]]] = None
    z_ref: Optional[float] = None                   # 本次校正用的 z_ref


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------
class Pseudo3D:
    """纯 2D 的躯干 yaw + 关节角估计（Pseudo 3D / 2.5D）。"""

    def __init__(
        self,
        camera: Optional[Union[Dict[str, float], "CameraParams", np.ndarray]] = None,
        image_shape: Optional[Sequence[int]] = None,
        landmarks_2d_normalized: Optional[bool] = None,
        d0: Optional[float] = None,
    ) -> None:
        """
        参数
        ----
        camera : dict / 3x3 / CameraParams / None
            真实内参 (fx, fy, cx, cy)。给了 → cx,cy 用真实主点。
        image_shape : (H, W)
            图像尺寸；camera 为空时，cx,cy 退回图像中心，fx=W, fy=H。
        landmarks_2d_normalized : bool / None
            None 时自动判断（xy 落在 [0,1] 附近 → 归一化）。
        d0 : float / None
            正对相机时的肩宽像素（正对相机 yaw=0 时 d_pix）。
            不给 → 用历史均值 / 默认先验 DEFAULT_D0。
        """
        self.camera = CameraParams.from_any(camera, image_shape)
        self.image_shape = (
            None if image_shape is None else (int(image_shape[0]), int(image_shape[1]))
        )
        self.landmarks_2d_normalized = landmarks_2d_normalized
        self.d0 = None if d0 is None else float(d0)

        # 记录每帧 d0（便于比较/判断）
        self.d0_history: List[float] = []
        self.last_result: Optional[Pseudo2DResult] = None

    # ------------------------------------------------------------------
    # 输入标准化
    # ------------------------------------------------------------------
    def _prepare_2d(self, landmarks2d: Any) -> Tuple[np.ndarray, np.ndarray]:
        """返回 (xy_pixel (N,2), visibility (N,))。"""
        arr = _as_array(landmarks2d, min_dim=2)
        xy = arr[:, :2].astype(np.float64).copy()
        vis = (
            arr[:, 3].astype(np.float64).copy()
            if arr.shape[1] > 3
            else np.ones(len(arr), dtype=np.float64)
        )

        normalized = self.landmarks_2d_normalized
        if normalized is None:
            normalized = _looks_normalized(xy)

        if normalized:
            if self.image_shape is not None:
                h, w = self.image_shape
            elif self.camera.cx > 0 and self.camera.cy > 0:
                # 没有显式图尺寸时用内参中心近似（常见约定 cx=W/2, cy=H/2）
                w, h = 2.0 * self.camera.cx, 2.0 * self.camera.cy
            else:
                raise ValueError("2D landmarks 为归一化坐标，但缺少 image_shape")
            xy[:, 0] *= w
            xy[:, 1] *= h

        return xy, vis

    # ------------------------------------------------------------------
    # 躯干局部坐标系（2D 像素）
    # ------------------------------------------------------------------
    @staticmethod
    def trunk_frame_2d(
        uv: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """由 2D 像素构造躯干局部坐标系，返回 (up, right, forward)。

        up      = normalize(肩中点 - 髋中点)
        right   = normalize(肩线 - (肩线·up)·up)     （去 up 分量）
        forward = normalize(up × right)  （在 2D 里只有 z 分量）
        """
        uv = np.asarray(uv, dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] < 2 or len(uv) <= max(TRUNK_INDEX):
            return None
        pts = uv[list(TRUNK_INDEX), :2]
        if not np.isfinite(pts).all():
            return None
        ls, rs, lh, rh = pts
        shoulder_mid = 0.5 * (ls + rs)
        hip_mid = 0.5 * (lh + rh)

        up = _normalize(shoulder_mid - hip_mid)
        if float(np.linalg.norm(up)) < 1e-6:
            return None

        d = rs - ls
        right = _normalize(d - float(np.dot(d, up)) * up)
        if float(np.linalg.norm(right)) < 1e-6:
            return None

        forward = np.array(
            [0.0, 0.0, float(up[0] * right[1] - up[1] * right[0])], dtype=np.float64
        )
        return up, right, forward

    @staticmethod
    def shoulder_width_px(uv: np.ndarray) -> Optional[float]:
        """肩线在「垂直于躯干轴」方向上的长度（像素）。= yaw 要用的 d_pix。"""
        uv = np.asarray(uv, dtype=np.float64)
        if uv.ndim != 2 or uv.shape[1] < 2 or len(uv) <= max(TRUNK_INDEX):
            return None
        pts = uv[list(TRUNK_INDEX), :2]
        if not np.isfinite(pts).all():
            return None
        ls, rs, lh, rh = pts
        shoulder_mid = 0.5 * (ls + rs)
        hip_mid = 0.5 * (lh + rh)
        up = _normalize(shoulder_mid - hip_mid)
        if float(np.linalg.norm(up)) < 1e-6:
            return None
        d = rs - ls
        perp = d - float(np.dot(d, up)) * up
        return float(np.linalg.norm(perp))

    # ------------------------------------------------------------------
    # yaw（绝对值）
    # ------------------------------------------------------------------
    @staticmethod
    def yaw_from_width(d_pix: float, d0: float) -> Optional[float]:
        """cos(yaw) = d_pix / d0 → yaw（度，0~90，只给绝对值）。"""
        if d0 is None or not np.isfinite(float(d0)) or float(d0) <= 0:
            return None
        if d_pix is None or not np.isfinite(float(d_pix)):
            return None
        c = float(np.clip(float(d_pix) / float(d0), 0.0, 1.0))
        return float(np.degrees(np.arccos(c)))

    def _resolve_d0(self, d0: Optional[float]) -> float:
        """决定本帧 d0：显式 d0 > self.d0 > 默认先验 DEFAULT_D0。

        注意：不用历史均值（历史只是记录，便于比较/判断）。
        """
        if d0 is not None and np.isfinite(float(d0)) and float(d0) > 0:
            return float(d0)
        if self.d0 is not None and np.isfinite(float(self.d0)) and float(self.d0) > 0:
            return float(self.d0)
        return float(DEFAULT_D0)

    def _record_d0(self, value: float) -> None:
        """记录本帧最终使用的 d0（用于比较/判断）。"""
        if np.isfinite(float(value)) and float(value) > 0:
            self.d0_history.append(float(value))

    @property
    def d0_mean(self) -> Optional[float]:
        return float(np.mean(self.d0_history)) if self.d0_history else None

    # ------------------------------------------------------------------
    # 2D 透视校正（关节角用）
    # ------------------------------------------------------------------
    def _unproject(self, uv: np.ndarray, z_ref: float) -> np.ndarray:
        """像素 (N,2) --反投影(深度 z_ref)--> 相机系 3D (N,3)。"""
        f = self.camera.focal
        x = (uv[:, 0] - self.camera.cx) / f * z_ref
        y = (uv[:, 1] - self.camera.cy) / f * z_ref
        return np.stack([x, y, np.full(len(uv), z_ref, dtype=np.float64)], axis=1)

    def _reproject(self, pts3: np.ndarray) -> np.ndarray:
        """相机系 3D (N,3) -> 像素 (N,2)。"""
        f = self.camera.focal
        z = np.where(np.abs(pts3[:, 2]) < 1e-9, 1e-9, pts3[:, 2])
        u = self.camera.cx + pts3[:, 0] * f / z
        v = self.camera.cy + pts3[:, 1] * f / z
        return np.stack([u, v], axis=1)

    @staticmethod
    def _rot_y(pts3: np.ndarray, deg: float) -> np.ndarray:
        """绕竖直轴 y 旋转 deg 度（相机系 y 向下）。"""
        a = np.radians(float(deg))
        c, s_ = float(np.cos(a)), float(np.sin(a))
        R = np.array(
            [[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]], dtype=np.float64
        )
        return (R @ np.asarray(pts3, dtype=np.float64).T).T

    def rectify_pixels(
        self,
        uv: np.ndarray,
        yaw_deg: Optional[float],
        z_ref: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """把 2D 像素从「转了 yaw 的姿态」校正回「正对相机」的像素位置。

        像素 --反投影(深度 z_ref)--> 3D --绕竖直轴转 -yaw--> 3D' --重投影--> 像素'

        参数
        ----
        uv     : (N,2) 像素坐标
        yaw_deg: yaw 绝对值（度，来自 yaw_from_width）
        z_ref  : 深度量级（外部输入，trunk 到相机距离）

        返回 (N,2) 校正后的像素；无法校正时返回 None。
        """
        if uv is None or yaw_deg is None:
            return None
        if not np.isfinite(float(yaw_deg)):
            return None
        if z_ref is None:
            z_ref = getattr(self, "last_z_ref", None)
        if z_ref is None or not np.isfinite(float(z_ref)) or float(z_ref) <= 0:
            return None
        uv_arr = np.asarray(uv, dtype=np.float64)[:, :2]
        p3 = self._unproject(uv_arr, float(z_ref))
        p3 = self._rot_y(p3, -float(yaw_deg))
        return self._reproject(p3)

    # ------------------------------------------------------------------
    # 关节角
    # ------------------------------------------------------------------
    @staticmethod
    def _angle2d(uv: np.ndarray, triplet: Tuple[int, int, int]) -> Optional[float]:
        """2D 三点 (a, 顶点, b) 的张角（度）。"""
        a_idx, mid_idx, b_idx = triplet
        n = len(uv)
        if max(a_idx, mid_idx, b_idx) >= n:
            return None
        if not np.isfinite(uv[[a_idx, mid_idx, b_idx]]).all():
            return None
        v1 = uv[a_idx] - uv[mid_idx]
        v2 = uv[b_idx] - uv[mid_idx]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 < 1e-9 or n2 < 1e-9:
            return None
        cos = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        return float(np.degrees(np.arccos(cos)))

    def joint_angles_2d(
        self,
        uv: np.ndarray,
        yaw_deg: Optional[float] = None,
        z_ref: Optional[float] = None,
        triplets: Optional[Dict[str, Tuple[int, int, int]]] = None,
    ) -> Optional[Dict[str, Dict[str, Optional[float]]]]:
        """2D 像素上的髋角 / 肘角 / 肩角，并按 yaw 做透视校正。

        返回 dict: {name: {"corrected": .., "raw": ..}}（度）
        """
        if uv is None:
            return None
        uv_arr = np.asarray(uv, dtype=np.float64)
        if uv_arr.ndim != 2 or uv_arr.shape[1] < 2:
            return None
        if triplets is None:
            triplets = {name: t for name, t in JOINT_TRIPLETS}

        uv_rect = self.rectify_pixels(uv_arr[:, :2], yaw_deg, z_ref)
        out: Dict[str, Dict[str, Optional[float]]] = {}
        for name, t in triplets.items():
            raw = self._angle2d(uv_arr[:, :2], t)
            corr = self._angle2d(uv_rect, t) if uv_rect is not None else None
            out[name] = {"corrected": corr, "raw": raw}
        return out

    def joint_angles_both_sides_2d(
        self,
        uv: np.ndarray,
        yaw_deg: Optional[float] = None,
        z_ref: Optional[float] = None,
    ) -> Optional[Dict[str, Dict[str, Dict[str, Optional[float]]]]]:
        """左右两侧的 2D 关节角（校正后 + raw）。"""
        left = {
            "hip": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
            "elbow": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
            "shoulder": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_HIP),
        }
        right = {
            "hip": (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
            "elbow": (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
            "shoulder": (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_HIP),
        }
        l = self.joint_angles_2d(uv, yaw_deg, z_ref, triplets=left)
        r = self.joint_angles_2d(uv, yaw_deg, z_ref, triplets=right)
        if l is None or r is None:
            return None
        return {"left": l, "right": r}

    # ------------------------------------------------------------------
    # 主入口
    # ------------------------------------------------------------------
    def solve(
        self,
        landmarks2d: Any,
        d0: Optional[float] = None,
        z_ref: Optional[float] = None,
    ) -> Optional[Pseudo2DResult]:
        """单帧 2D：返回 Pseudo2DResult（yaw 绝对值 + 关节角）。"""
        arr = _as_array(landmarks2d, min_dim=2)
        xy, vis = self._prepare_2d(arr)
        n = len(xy)

        res = Pseudo2DResult(z_ref=None if z_ref is None else float(z_ref))
        np.seterr(all="ignore")

        if n <= max(TRUNK_INDEX):
            return res
        if not np.isfinite(xy[list(TRUNK_INDEX)]).all():
            return res

        frame = self.trunk_frame_2d(xy)
        if frame is None:
            return res
        up, right, forward = frame
        res.up, res.right, res.forward = up, right, forward

        d_pix = self.shoulder_width_px(xy)
        res.d_pix = d_pix
        if d_pix is None:
            return res

        d0_used = self._resolve_d0(d0)
        self._record_d0(d0_used)
        res.d0 = d0_used
        res.d0_mean = self.d0_mean
        res.yaw = self.yaw_from_width(d_pix, d0_used)

        # 关节角（2D 像素 + yaw 透视校正；z_ref 外部输入）
        if z_ref is not None:
            self.last_z_ref = float(z_ref)
        res.z_ref = res.z_ref
        uv_px = xy
        ja = self.joint_angles_2d(uv_px, res.yaw, z_ref)
        if ja is not None:
            res.joint_angles = ja
            res.joint_angles_lr = self.joint_angles_both_sides_2d(uv_px, res.yaw, z_ref)

        self.last_result = res
        return res

    # ------------------------------------------------------------------
    # 归一化输出（可选）
    # ------------------------------------------------------------------
    def to_normalized(self, xy: np.ndarray) -> np.ndarray:
        if self.image_shape is None:
            raise ValueError("缺少 image_shape")
        h, w = self.image_shape
        out = np.asarray(xy, dtype=np.float64).copy()
        out[:, 0] /= w
        out[:, 1] /= h
        return out


# ---------------------------------------------------------------------------
# 函数式入口
# ---------------------------------------------------------------------------
def estimate_trunk_yaw(
    landmarks2d: Any,
    camera: Optional[Union[Dict[str, float], "CameraParams", np.ndarray]] = None,
    image_shape: Optional[Sequence[int]] = None,
    d0: Optional[float] = None,
    z_ref: Optional[float] = None,
    landmarks_2d_normalized: Optional[bool] = None,
) -> Optional[float]:
    """一行调用：只用 2D landmarks，返回 yaw 绝对值（度）。"""
    solver = Pseudo3D(
        camera=camera,
        image_shape=image_shape,
        landmarks_2d_normalized=landmarks_2d_normalized,
        d0=d0,
    )
    res = solver.solve(landmarks2d, d0=d0, z_ref=z_ref)
    return None if res is None else res.yaw


def _extract_frame_landmarks(frame: Any) -> Any:
    """从一帧里取 2D landmarks（支持 array / dict / 对象）。"""
    if isinstance(frame, dict):
        for k in ("landmarks2d", "landmarks", "pose_landmarks", "lm2d"):
            if k in frame:
                return frame[k]
        raise KeyError("frame dict 里找不到 2D landmarks")
    if hasattr(frame, "landmarks2d"):
        return frame.landmarks2d
    return frame


def estimate_yaw_sequence(
    frames: Sequence[Any],
    camera: Optional[Union[Dict[str, float], "CameraParams", np.ndarray]] = None,
    image_shape: Optional[Sequence[int]] = None,
    d0: Optional[float] = None,
    z_ref: Optional[float] = None,
) -> Tuple[List[Optional[float]], List[Optional[Pseudo2DResult]]]:
    """序列模式：未显式给 d0 时，自动取「本序列最大肩宽」当作 d0。

    先扫一遍所有帧的 d_pix（肩宽像素）取最大值（排除 nan）当 d0，再逐帧 solve。
    """
    solver = Pseudo3D(camera=camera, image_shape=image_shape, d0=d0)

    # 先扫一遍：取序列内最大 d_pix 作为 d0（若未显式给）
    d0_used = d0
    if d0_used is None:
        widths = []
        for fr in frames:
            try:
                lm = _extract_frame_landmarks(fr)
                xy, _ = solver._prepare_2d(lm)
                w = solver.shoulder_width_px(xy)
            except Exception:
                w = None
            if w is not None and np.isfinite(float(w)):
                widths.append(float(w))
        if widths:
            d0_used = float(max(widths))

    yaws: List[Optional[float]] = []
    results: List[Optional[Pseudo2DResult]] = []
    for fr in frames:
        try:
            lm = _extract_frame_landmarks(fr)
            res = solver.solve(lm, d0=d0_used, z_ref=z_ref)
        except Exception:
            res = None
        results.append(res)
        yaws.append(None if res is None else res.yaw)
    return yaws, results
