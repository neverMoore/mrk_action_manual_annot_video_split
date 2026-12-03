"""
从 kinematics.analyze_sequence 的结果中提取“健身打分”所需的高层特征。

这些特征是对时间序列的统计摘要，便于：
    - 展示给用户（活动度、稳定性、节奏等）
    - 作为打分器（scoring.py）的输入
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from . import landmarks as lm


def _nan_stat(func, arr: np.ndarray, default: float = float("nan")) -> float:
    """对可能含 NaN 的数组做统计，全 NaN 时返回 default。"""
    if arr is None or arr.size == 0:
        return default
    with np.errstate(invalid="ignore"):
        val = func(arr)
    return float(val) if np.isfinite(val) else default


def joint_rom(angle_series: np.ndarray) -> float:
    """
    关节活动范围 (Range of Motion)，单位度：
    取有效帧角度最大值 - 最小值。
    """
    if angle_series is None or angle_series.size == 0:
        return float("nan")
    valid = angle_series[~np.isnan(angle_series)]
    if valid.size == 0:
        return float("nan")
    return float(valid.max() - valid.min())


def summarize_joint_angles(angles: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """
    汇总每个关节的角度统计：均值、最大、最小、活动范围、标准差。
    返回 {关节名: {"mean","max","min","rom","std"}}。
    """
    summary: Dict[str, Dict[str, float]] = {}
    for name, series in angles.items():
        valid = series[~np.isnan(series)] if series is not None else np.array([])
        if valid.size == 0:
            summary[name] = {k: float("nan") for k in ("mean", "max", "min", "rom", "std")}
            continue
        summary[name] = {
            "mean": float(valid.mean()),
            "max": float(valid.max()),
            "min": float(valid.min()),
            "rom": float(valid.max() - valid.min()),
            "std": float(valid.std()),
        }
    return summary


def summarize_speeds(speeds: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """
    汇总关键点速率统计：均值、最大、标准差。
    """
    summary: Dict[str, Dict[str, float]] = {}
    for name, series in speeds.items():
        valid = series[~np.isnan(series)] if series is not None else np.array([])
        if valid.size == 0:
            summary[name] = {"mean": float("nan"), "max": float("nan"), "std": float("nan")}
            continue
        summary[name] = {
            "mean": float(valid.mean()),
            "max": float(valid.max()),
            "std": float(valid.std()),
        }
    return summary


def rep_count_from_angle(
    angle_series: np.ndarray,
    low_threshold: float = 90.0,
    high_threshold: float = 160.0,
) -> int:
    """
    基于关节角度曲线做简单的动作计数（如深蹲 / 屈臂 / 抬举）。

    规则：角度下降到 low_threshold 以下记为“down”，之后回升到
    high_threshold 以上记为一次完整动作（1 rep）。使用迟滞阈值避免抖动重复计数。

    返回：完成次数（int）。
    """
    if angle_series is None:
        return 0
    series = np.asarray(angle_series, dtype=float)
    state_down = False
    count = 0
    for a in series:
        if np.isnan(a):
            continue
        if not state_down and a <= low_threshold:
            state_down = True
        elif state_down and a >= high_threshold:
            state_down = False
            count += 1
    return count


def movement_smoothness(jerk_series: np.ndarray) -> float:
    """
    动作平滑度，单位是 jerk 的均值。数值越小越顺滑。
    """
    return _nan_stat(np.nanmean, jerk_series)


def extract_features(analysis: Dict[str, object]) -> Dict[str, object]:
    """
    对外统一入口：从 analyze_sequence 的结果中提取打分特征。

    返回字典包含：
        "joint_angle_summary": {关节: {mean,max,min,rom,std}}
        "speed_summary": {关键点: {mean,max,std}}
        "torso_inclination": {mean,max,min,std}
        "torso_rotation": {mean,max,min,std}
        "symmetry": {mean,min,std}
        "activity": 全身平均速率（归一化单位/秒）
        "motion_range": 关键关节的平均 ROM
    """
    angles = analysis["angles"]  # type: ignore[index]
    speeds = analysis["speeds"]  # type: ignore[index]
    torso_inc = analysis["torso_inclination"]  # type: ignore[index]
    torso_rot = analysis["torso_rotation"]  # type: ignore[index]
    sym = analysis["symmetry"]  # type: ignore[index]

    joint_summary = summarize_joint_angles(angles)
    speed_summary = summarize_speeds(speeds)

    roms = [v["rom"] for v in joint_summary.values() if np.isfinite(v["rom"])]
    mean_rom = float(np.mean(roms)) if roms else float("nan")

    speed_means = [v["mean"] for v in speed_summary.values() if np.isfinite(v["mean"])]
    activity = float(np.mean(speed_means)) if speed_means else float("nan")

    def stat_block(arr: np.ndarray) -> Dict[str, float]:
        valid = arr[~np.isnan(arr)] if arr is not None else np.array([])
        if valid.size == 0:
            return {"mean": float("nan"), "max": float("nan"), "min": float("nan"), "std": float("nan")}
        return {
            "mean": float(valid.mean()),
            "max": float(valid.max()),
            "min": float(valid.min()),
            "std": float(valid.std()),
        }

    return {
        "joint_angle_summary": joint_summary,
        "speed_summary": speed_summary,
        "torso_inclination": stat_block(torso_inc),
        "torso_rotation": stat_block(torso_rot),
        "symmetry": stat_block(sym),
        "activity": activity,
        "motion_range": mean_rom,
    }


def key_joint_rom(analysis: Dict[str, object], joints: Optional[list] = None) -> Dict[str, float]:
    """返回指定关节的 ROM，默认主要关节集合。"""
    if joints is None:
        joints = ["left_knee", "right_knee", "left_elbow", "right_elbow", "left_hip", "right_hip"]
    angles = analysis["angles"]  # type: ignore[index]
    return {j: joint_rom(angles[j]) for j in joints if j in angles}
