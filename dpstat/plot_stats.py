"""
基于 analysis 包的统计绘图：把 landmark 时序分析结果画成可展示的图表。

生成内容（默认输出到 dpstat/output/<名称>/）
----------------------------------------
1. landmark_positions_<部位>.png   关键点 x/y 坐标随时间变化（按身体部位分组）
2. joint_angles.png                关节角度随时间变化
3. joint_angular_velocity.png      关节角速度随时间变化
4. joint_angular_acceleration.png  关节角加速度随时间变化
5. landmark_speed_<部位>.png       关键点速率随时间变化
6. landmark_acceleration.png       关键点加速度(x/y)随时间变化
7. torso_posture.png               躯干倾角 + 肩线倾角 + 左右对称度
8. dashboard.png                   以上要点汇总的单图总览（对外展示首图）
9. joint_angle_table.png           关节角度统计表
10. index.html                     所有图的 HTML 索引页

用法
----
    # 合成数据（无需视频，快速看效果）
    python -m dpstat.plot_stats synth

    # 视频
    python -m dpstat.plot_stats video path/to/video.mp4 --name squat_subject01

    # 图像（单帧，只画位置/角度快照，时序曲线会被跳过）
    python -m dpstat.plot_stats image path/to/image.jpg

说明
----
包名用 dpstat 而非 stat，因为 stat 是 Python 标准库模块名，会产生导入冲突。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import matplotlib

matplotlib.use("Agg")  # 无界面环境也能出图
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import gridspec  # noqa: E402

# 允许以脚本方式直接运行
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis import landmarks as lm  # noqa: E402
from analysis.kinematics import (  # noqa: E402
    analyze_sequence,
    fill_missing,
    smooth,
    to_array,
    valid_mask,
)

# --------------------------------------------------------------------------
# 全局绘图风格
# --------------------------------------------------------------------------
_CN_FONT_CANDIDATES = [
    "Microsoft YaHei",
    "SimHei",
    "Noto Sans CJK SC",
    "Source Han Sans SC",
    "WenQuanYi Zen Hei",
    "Arial Unicode MS",
]


def setup_style() -> None:
    """设置中文字体与统一风格，保证中文标签正常显示。"""
    plt.rcParams["font.sans-serif"] = _CN_FONT_CANDIDATES + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 110
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.25
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    plt.rcParams["font.size"] = 10
    plt.rcParams["legend.fontsize"] = 8


# 左右配色：蓝=左，红=右
COLORS_LR = {"left": "#1f77b4", "right": "#d62728"}

# 身体部位分组
BODY_PARTS: Dict[str, List[int]] = {
    "上肢": [lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER, lm.LEFT_ELBOW, lm.RIGHT_ELBOW,
             lm.LEFT_WRIST, lm.RIGHT_WRIST],
    "下肢": [lm.LEFT_HIP, lm.RIGHT_HIP, lm.LEFT_KNEE, lm.RIGHT_KNEE,
             lm.LEFT_ANKLE, lm.RIGHT_ANKLE],
    "躯干与头": [lm.NOSE, lm.LEFT_SHOULDER, lm.RIGHT_SHOULDER,
                 lm.LEFT_HIP, lm.RIGHT_HIP],
}

# 主要关节
MAIN_JOINTS = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]


def _time_axis(num_frames: int, fps: float) -> np.ndarray:
    return np.arange(num_frames, dtype=float) / max(fps, 1e-6)


def _save(fig, path: str, dpi: int = 150) -> str:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def _mask_invalid(y: np.ndarray, valid: np.ndarray) -> np.ndarray:
    out = np.array(y, dtype=float, copy=True)
    if valid is not None:
        out[~valid] = np.nan
    return out


def _side_of(name: str) -> Optional[str]:
    if name.startswith("left"):
        return "left"
    if name.startswith("right"):
        return "right"
    return None


def _style_kw(name: str) -> Dict[str, object]:
    """根据左右返回统一线型/颜色。"""
    side = _side_of(name)
    return {
        "color": COLORS_LR.get(side, "#555555"),
        "ls": "--" if side == "right" else "-",
    }


# ==========================================================================
# 1. 关键点位置随时间变化
# ==========================================================================
def plot_landmark_positions(
    raw: np.ndarray,
    valid: np.ndarray,
    t: np.ndarray,
    out_dir: str,
    dpi: int = 150,
) -> List[str]:
    """
    分部位绘制关键点 x / y 坐标随时间变化。
    每部位一张图，上子图 x（水平），下子图 y（垂直，向下为正）。
    """
    paths = []
    for part, ids in BODY_PARTS.items():
        fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
        for i in ids:
            name = lm.LANDMARK_NAMES[i]
            cn = lm.LANDMARK_NAMES_CN.get(i, name)
            kw = _style_kw(name)
            axes[0].plot(t, _mask_invalid(raw[:, i, 0], valid), lw=1.4, label=cn, **kw)
            axes[1].plot(t, _mask_invalid(raw[:, i, 1], valid), lw=1.4, label=cn, **kw)

        axes[0].set_ylabel("x（归一化，向右为正）")
        axes[0].set_title(f"{part} · 关键点水平位置 x(t)")
        axes[0].legend(loc="best", ncol=3)

        axes[1].set_ylabel("y（归一化，向下为正）")
        axes[1].set_title(f"{part} · 关键点垂直位置 y(t)")
        axes[1].set_xlabel("时间 (s)")
        axes[1].legend(loc="best", ncol=3)

        fig.suptitle(f"关键点位置随时间变化 —— {part}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        paths.append(_save(fig, os.path.join(out_dir, f"landmark_positions_{part}.png"), dpi))
    return paths


# ==========================================================================
# 2. 关节角度
# ==========================================================================
def plot_joint_angles(angles: Dict[str, np.ndarray], t: np.ndarray,
                      out_dir: str, dpi: int = 150) -> str:
    """主要关节角度曲线（蓝=左，红=右）。"""
    fig, ax = plt.subplots(figsize=(12, 6))
    for joint in MAIN_JOINTS:
        if joint not in angles:
            continue
        ax.plot(t, angles[joint], lw=1.6,
                label=lm.JOINT_NAMES_CN.get(joint, joint), **_style_kw(joint))
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("关节角度 (°)")
    ax.set_title("关节角度随时间变化（蓝=左侧，红=右侧）", fontsize=13, fontweight="bold")
    ax.legend(loc="best", ncol=4)
    fig.tight_layout()
    return _save(fig, os.path.join(out_dir, "joint_angles.png"), dpi)


# ==========================================================================
# 3. 角速度 / 角加速度
# ==========================================================================
def plot_joint_angular_velocity(ang_vel: Dict[str, np.ndarray], t: np.ndarray,
                                out_dir: str, dpi: int = 150) -> str:
    fig, ax = plt.subplots(figsize=(12, 6))
    for joint in MAIN_JOINTS:
        if joint not in ang_vel:
            continue
        ax.plot(t, ang_vel[joint], lw=1.5,
                label=lm.JOINT_NAMES_CN.get(joint, joint), **_style_kw(joint))
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("角速度 (°/s)")
    ax.set_title("关节角速度随时间变化", fontsize=13, fontweight="bold")
    ax.legend(loc="best", ncol=4)
    fig.tight_layout()
    return _save(fig, os.path.join(out_dir, "joint_angular_velocity.png"), dpi)


def plot_joint_angular_acceleration(ang_acc: Dict[str, np.ndarray], t: np.ndarray,
                                    out_dir: str, dpi: int = 150) -> str:
    fig, ax = plt.subplots(figsize=(12, 6))
    for joint in MAIN_JOINTS:
        if joint not in ang_acc:
            continue
        ax.plot(t, ang_acc[joint], lw=1.3, alpha=0.9,
                label=lm.JOINT_NAMES_CN.get(joint, joint), **_style_kw(joint))
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("角加速度 (°/s²)")
    ax.set_title("关节角加速度随时间变化", fontsize=13, fontweight="bold")
    ax.legend(loc="best", ncol=4)
    fig.tight_layout()
    return _save(fig, os.path.join(out_dir, "joint_angular_acceleration.png"), dpi)


# ==========================================================================
# 4. 关键点速率
# ==========================================================================
def plot_landmark_speeds(speeds: Dict[str, np.ndarray], t: np.ndarray,
                         out_dir: str, dpi: int = 150) -> List[str]:
    """分部位绘制关键点速率（速度模长）曲线。"""
    paths = []
    for part, ids in BODY_PARTS.items():
        fig, ax = plt.subplots(figsize=(11, 4.8))
        for i in ids:
            name = lm.LANDMARK_NAMES[i]
            if name not in speeds:
                continue
            ax.plot(t, speeds[name], lw=1.4,
                    label=lm.LANDMARK_NAMES_CN.get(i, name), **_style_kw(name))
        ax.set_xlabel("时间 (s)")
        ax.set_ylabel("速率 (归一化单位/s)")
        ax.set_title(f"关键点速率随时间变化 —— {part}", fontsize=13, fontweight="bold")
        ax.legend(loc="best", ncol=3)
        fig.tight_layout()
        paths.append(_save(fig, os.path.join(out_dir, f"landmark_speed_{part}.png"), dpi))
    return paths


# ==========================================================================
# 5. 关键点加速度（x / y 分量）
# ==========================================================================
def plot_landmark_acceleration(
    velocity: Dict[str, np.ndarray],
    fps: float,
    valid: np.ndarray,
    t: np.ndarray,
    out_dir: str,
    key_landmarks: Optional[List[int]] = None,
    dpi: int = 150,
) -> str:
    """关键点加速度分量曲线（对 analyze_sequence 的速度向量再求导）。"""
    if key_landmarks is None:
        key_landmarks = [lm.LEFT_WRIST, lm.RIGHT_WRIST, lm.LEFT_KNEE,
                         lm.RIGHT_KNEE, lm.LEFT_ANKLE, lm.RIGHT_ANKLE]

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7), sharex=True)
    for i in key_landmarks:
        name = lm.LANDMARK_NAMES[i]
        vel = velocity.get(name)
        if vel is None:
            continue
        acc = np.gradient(vel, 1.0 / max(fps, 1e-6), axis=0)
        kw = _style_kw(name)
        label = lm.LANDMARK_NAMES_CN.get(i, name)
        axes[0].plot(t, _mask_invalid(acc[:, 0], valid), lw=1.3, label=label, **kw)
        axes[1].plot(t, _mask_invalid(acc[:, 1], valid), lw=1.3, label=label, **kw)

    axes[0].axhline(0, color="#999999", lw=0.8)
    axes[0].set_ylabel("a_x (归一化单位/s²)")
    axes[0].set_title("关键点水平加速度 a_x(t)")
    axes[0].legend(loc="best", ncol=3)

    axes[1].axhline(0, color="#999999", lw=0.8)
    axes[1].set_ylabel("a_y (归一化单位/s²)")
    axes[1].set_title("关键点垂直加速度 a_y(t)")
    axes[1].set_xlabel("时间 (s)")
    axes[1].legend(loc="best", ncol=3)

    fig.suptitle("关键点加速度随时间变化", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, os.path.join(out_dir, "landmark_acceleration.png"), dpi)


# ==========================================================================
# 6. 躯干姿态 + 对称性
# ==========================================================================
def plot_torso_posture(analysis: Dict[str, object], t: np.ndarray,
                       out_dir: str, dpi: int = 150) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    axes[0].plot(t, analysis["torso_inclination"], color="#2ca02c", lw=1.6)  # type: ignore[index]
    axes[0].set_ylabel("角度 (°)")
    axes[0].set_title("躯干倾角（肩中点-髋中点 与竖直方向夹角）")

    axes[1].plot(t, analysis["torso_rotation"], color="#ff7f0e", lw=1.6)  # type: ignore[index]
    axes[1].set_ylabel("角度 (°)")
    axes[1].set_title("肩线倾角（左右肩连线 与水平方向夹角）")

    axes[2].plot(t, analysis["symmetry"], color="#9467bd", lw=1.6)  # type: ignore[index]
    axes[2].set_ylim(0, 1.02)
    axes[2].set_ylabel("对称度 [0,1]")
    axes[2].set_title("左右对称度（1 = 完全对称）")
    axes[2].set_xlabel("时间 (s)")

    fig.suptitle("躯干姿态与对称性", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _save(fig, os.path.join(out_dir, "torso_posture.png"), dpi)


# ==========================================================================
# 7. Dashboard 总览（对外展示首图）
# ==========================================================================
def plot_dashboard(
    analysis: Dict[str, object],
    raw: np.ndarray,
    valid: np.ndarray,
    t: np.ndarray,
    fps: float,
    features: Optional[Dict[str, object]] = None,
    score_report=None,
    out_dir: str = ".",
    title: str = "动作分析总览",
    dpi: int = 150,
) -> str:
    """
    2x3 汇总大图：
        [主要关节角度] [主要关节角速度] [关键点速率]
        [躯干倾角]     [左右对称度]     [统计/评分卡片]
    """
    fig = plt.figure(figsize=(16, 9))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.28)

    angles = analysis["angles"]  # type: ignore[index]
    ang_vel = analysis["angular_velocity"]  # type: ignore[index]
    speeds = analysis["speeds"]  # type: ignore[index]

    focus_joints = ("left_knee", "right_knee", "left_elbow", "right_elbow")

    ax1 = fig.add_subplot(gs[0, 0])
    for joint in focus_joints:
        if joint in angles:
            ax1.plot(t, angles[joint], lw=1.5,
                     label=lm.JOINT_NAMES_CN.get(joint, joint), **_style_kw(joint))
    ax1.set_title("主要关节角度", fontsize=11, fontweight="bold")
    ax1.set_ylabel("角度 (°)")
    ax1.set_xlabel("时间 (s)")
    ax1.legend(loc="best", ncol=2)

    ax2 = fig.add_subplot(gs[0, 1])
    for joint in focus_joints:
        if joint in ang_vel:
            ax2.plot(t, ang_vel[joint], lw=1.4,
                     label=lm.JOINT_NAMES_CN.get(joint, joint), **_style_kw(joint))
    ax2.axhline(0, color="#999999", lw=0.8)
    ax2.set_title("主要关节角速度", fontsize=11, fontweight="bold")
    ax2.set_ylabel("角速度 (°/s)")
    ax2.set_xlabel("时间 (s)")
    ax2.legend(loc="best", ncol=2)

    ax3 = fig.add_subplot(gs[0, 2])
    for i in (lm.LEFT_WRIST, lm.RIGHT_WRIST, lm.LEFT_KNEE, lm.RIGHT_KNEE):
        name = lm.LANDMARK_NAMES[i]
        if name in speeds:
            ax3.plot(t, speeds[name], lw=1.4,
                     label=lm.LANDMARK_NAMES_CN.get(i, name), **_style_kw(name))
    ax3.set_title("关键点速率", fontsize=11, fontweight="bold")
    ax3.set_ylabel("速率 (归一化单位/s)")
    ax3.set_xlabel("时间 (s)")
    ax3.legend(loc="best", ncol=2)

    ax4 = fig.add_subplot(gs[1, 0])
    ax4.plot(t, analysis["torso_inclination"], color="#2ca02c", lw=1.6)  # type: ignore[index]
    ax4.set_title("躯干倾角", fontsize=11, fontweight="bold")
    ax4.set_ylabel("角度 (°)")
    ax4.set_xlabel("时间 (s)")

    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(t, analysis["symmetry"], color="#9467bd", lw=1.6)  # type: ignore[index]
    ax5.set_ylim(0, 1.02)
    ax5.set_title("左右对称度", fontsize=11, fontweight="bold")
    ax5.set_ylabel("对称度")
    ax5.set_xlabel("时间 (s)")

    ax6 = fig.add_subplot(gs[1, 2])
    ax6.axis("off")
    lines = [
        f"帧数: {analysis['num_frames']}",
        f"fps: {fps:g}",
        f"有效帧: {int(np.sum(valid))}/{len(valid)}",
    ]
    if features:
        mean_rom = features.get("motion_range")
        if mean_rom is not None and np.isfinite(mean_rom):
            lines.append(f"平均关节 ROM: {mean_rom:.1f}°")
        act = features.get("activity")
        if act is not None and np.isfinite(act):
            lines.append(f"整体活跃度: {act:.3f}")
        sym_block = features.get("symmetry")
        if isinstance(sym_block, dict):
            sym_mean = sym_block.get("mean")
            if sym_mean is not None and np.isfinite(sym_mean):
                lines.append(f"平均对称度: {sym_mean:.2f}")

    # 注意：不要指定 family="monospace"，否则会回退到无中文字形的矩阵字体
    ax6.text(0.02, 0.96, "\n".join(lines), va="top", ha="left", fontsize=9.5,
             bbox=dict(boxstyle="round,pad=0.6", fc="#f4f4f4", ec="#cccccc"))

    if score_report is not None:
        good = score_report.total_score >= 75
        ax6.text(0.62, 0.95, f"{score_report.total_score:.0f}", va="top", ha="center",
                 fontsize=44, fontweight="bold",
                 color="#2ca02c" if good else "#d62728")
        ax6.text(0.62, 0.60, f"等级: {score_report.level}", va="top", ha="center",
                 fontsize=13, fontweight="bold")
        y = 0.46
        for item in score_report.items:
            ax6.text(0.05, y, f"· {item.name}: {item.score:.0f}",
                     va="top", ha="left", fontsize=9)
            y -= 0.075

    fig.suptitle(title, fontsize=15, fontweight="bold", y=0.98)
    return _save(fig, os.path.join(out_dir, "dashboard.png"), dpi)


# ==========================================================================
# 8. 关节统计表
# ==========================================================================
def plot_joint_summary_table(features: Dict[str, object], out_dir: str,
                             dpi: int = 150) -> Optional[str]:
    """把关节角度统计画成表格图。"""
    summary = features.get("joint_angle_summary", {})
    rows = []
    for joint, s in summary.items():
        if not np.isfinite(s.get("mean", float("nan"))):
            continue
        rows.append([
            lm.JOINT_NAMES_CN.get(joint, joint),
            f"{s['mean']:.1f}", f"{s['max']:.1f}", f"{s['min']:.1f}",
            f"{s['rom']:.1f}", f"{s['std']:.1f}",
        ])
    if not rows:
        return None

    fig, ax = plt.subplots(figsize=(9, 0.42 * len(rows) + 1.6))
    ax.axis("off")
    col_labels = ["关节", "均值(°)", "最大(°)", "最小(°)", "ROM(°)", "标准差(°)"]
    table = ax.table(cellText=rows, colLabels=col_labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 1.5)
    for (r, _c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#eaeaea")
            cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#fafafa")
    ax.set_title("关节角度统计", fontsize=13, fontweight="bold", pad=14)
    return _save(fig, os.path.join(out_dir, "joint_angle_table.png"), dpi)


# ==========================================================================
# 9. HTML 索引页
# ==========================================================================
_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>分析结果 · {title}</title>
<style>
  body {{ font-family: "Microsoft YaHei", "Segoe UI", sans-serif; margin: 0; padding: 32px;
         background: #f7f8fa; color: #222; }}
  h1 {{ font-size: 22px; margin: 0 0 6px; }}
  .meta {{ color: #666; font-size: 13px; margin-bottom: 26px; }}
  h2 {{ font-size: 16px; margin: 34px 0 12px; padding-bottom: 6px;
        border-bottom: 2px solid #e0e0e0; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 20px; }}
  .card {{ background: #fff; border-radius: 10px; padding: 14px;
           box-shadow: 0 1px 4px rgba(0,0,0,.08); }}
  .card img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .card p {{ margin: 10px 0 0; font-size: 13px; color: #444; }}
  .wide {{ grid-column: 1 / -1; }}
</style>
</head>
<body>
<h1>动作分析结果 · {title}</h1>
<div class="meta">来源: {source} · 帧数: {num_frames} · fps: {fps} · 生成时间: {timestamp}</div>
{sections}
</body>
</html>
"""


def _html_section(title: str, items: List[Tuple[str, str]], wide: bool = False) -> str:
    cards = []
    for fname, desc in items:
        cls = "card wide" if wide else "card"
        cards.append(
            f'<div class="{cls}"><img src="{fname}" alt="{fname}"><p>{desc}</p></div>'
        )
    return f'<h2>{title}</h2>\n<div class="grid">\n' + "\n".join(cards) + "\n</div>"


def write_html_index(
    out_dir: str,
    title: str,
    source: str,
    num_frames: int,
    fps: float,
    generated: Dict[str, List[str]],
) -> str:
    """生成 index.html，按分类组织所有图片。"""
    import datetime

    spec = [
        ("核心总览", "dashboard", "汇总各主要指标，适合对外展示", True),
        ("关键点位置（x / y）", "positions", "各关键点归一化坐标随时间的变化", False),
        ("关节角度", "angles", "主要关节的内角随时间变化", False),
        ("角速度", "angvel", "关节角度对时间的导数 (°/s)", False),
        ("角加速度", "angacc", "角速度对时间的导数 (°/s²)", False),
        ("关键点速率", "speeds", "关键点速度模长（归一化单位/s）", False),
        ("关键点加速度", "accel", "关键点加速度分量（归一化单位/s²）", False),
        ("躯干与对称性", "torso", "躯干倾角、肩线倾角、左右对称度", False),
        ("统计表", "table", "关节角度统计汇总", False),
    ]

    sections = []
    for sec_title, key, desc, wide in spec:
        files = generated.get(key, [])
        if not files:
            continue
        items = [(os.path.basename(f), desc) for f in files]
        sections.append(_html_section(sec_title, items, wide=wide))

    html = _HTML_TEMPLATE.format(
        title=title,
        source=source,
        num_frames=num_frames,
        fps=f"{fps:g}",
        timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        sections="\n".join(sections),
    )
    path = os.path.join(out_dir, "index.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)
    return path


# ==========================================================================
# 主流程
# ==========================================================================
def generate_all(
    seq: Sequence[Optional[np.ndarray]],
    fps: float = 30.0,
    out_dir: str = "dpstat/output",
    name: str = "result",
    source: str = "unknown",
    smooth_window: int = 5,
    profile: str = "generic",
    dpi: int = 150,
) -> Dict[str, List[str]]:
    """
    对一段 landmark 序列生成全部统计图与 HTML 索引。

    返回 {类别: [文件路径, ...]}，另含 "index" 键指向 HTML。
    """
    setup_style()
    target_dir = os.path.join(out_dir, name)
    os.makedirs(target_dir, exist_ok=True)

    raw = to_array(seq)
    valid = valid_mask(raw)
    T = raw.shape[0]
    t = _time_axis(T, fps)

    if T < 3:
        print(f"[warn] 帧数过少 ({T})，无法生成时序曲线。")
        return {}

    # 插值 + 平滑后再画，曲线更连续易读
    filled = fill_missing(raw)
    smoothed = smooth(filled, window=smooth_window)

    analysis = analyze_sequence(seq, fps=fps, smooth_window=smooth_window)

    from analysis.features import extract_features
    from analysis.scoring import DEFAULT_PROFILES, score_features

    features = extract_features(analysis)
    score_report = None
    if profile in DEFAULT_PROFILES:
        try:
            score_report = score_features(features, profile=profile)
        except Exception as exc:  # 打分失败不影响出图
            print(f"[warn] 打分失败: {exc}")

    generated: Dict[str, List[str]] = {}

    print("[1/7] 关键点位置 ...")
    generated["positions"] = plot_landmark_positions(smoothed, valid, t, target_dir, dpi)

    print("[2/7] 关节角度 ...")
    generated["angles"] = [plot_joint_angles(analysis["angles"], t, target_dir, dpi)]

    print("[3/7] 角速度 / 角加速度 ...")
    generated["angvel"] = [plot_joint_angular_velocity(analysis["angular_velocity"], t, target_dir, dpi)]
    generated["angacc"] = [plot_joint_angular_acceleration(analysis["angular_acceleration"], t, target_dir, dpi)]

    print("[4/7] 关键点速率 ...")
    generated["speeds"] = plot_landmark_speeds(analysis["speeds"], t, target_dir, dpi)

    print("[5/7] 关键点加速度 ...")
    generated["accel"] = [plot_landmark_acceleration(analysis["velocity"], fps, valid, t, target_dir, dpi=dpi)]

    print("[6/7] 躯干与对称性 ...")
    generated["torso"] = [plot_torso_posture(analysis, t, target_dir, dpi)]

    print("[7/7] 总览与统计表 ...")
    generated["dashboard"] = [plot_dashboard(analysis, raw, valid, t, fps, features,
                                             score_report, target_dir,
                                             title=f"动作分析总览 · {name}", dpi=dpi)]
    table_path = plot_joint_summary_table(features, target_dir, dpi)
    generated["table"] = [table_path] if table_path else []

    index_path = write_html_index(target_dir, name, source, T, fps, generated)
    generated["index"] = [index_path]

    print(f"\n完成！输出目录: {os.path.abspath(target_dir)}")
    print(f"HTML 索引: {os.path.abspath(index_path)}")
    return generated


# ==========================================================================
# 数据加载 / CLI
# ==========================================================================
def _load_sequence(mode: str, path: Optional[str]) -> Tuple[List[Optional[np.ndarray]], float, str]:
    """按模式加载 landmark 序列，返回 (seq, fps, 来源描述)。"""
    if mode == "synth":
        from analysis.demo import make_synthetic_squat

        fps = 30.0
        seq = make_synthetic_squat(num_frames=180, fps=fps)
        return seq, fps, "合成深蹲数据（3 个周期）"

    if not path:
        raise ValueError(f"{mode} 模式需要提供路径")

    from landmarks.estimating import estimate_landmarks

    if mode == "image":
        import cv2

        img = cv2.imread(path)
        if img is None:
            raise FileNotFoundError(f"无法读取图像: {path}")
        seq = estimate_landmarks(img, draw=False)
        return seq, 1.0, path

    if mode == "video":
        import cv2

        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if not fps or fps <= 0:
            fps = 30.0
        seq = estimate_landmarks(path, draw=False)
        return seq, float(fps), path

    raise ValueError(f"未知模式: {mode}")


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="生成 landmark 分析的统计图表",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例:\n"
               "  python -m dpstat.plot_stats synth\n"
               "  python -m dpstat.plot_stats video a.mp4 --name squat01 --profile squat\n"
               "  python -m dpstat.plot_stats image test/000000017905.jpg\n",
    )
    parser.add_argument("mode", choices=["synth", "video", "image"], nargs="?", default="synth",
                        help="数据来源模式（默认 synth）")
    parser.add_argument("path", nargs="?", default=None, help="视频或图像路径")
    parser.add_argument("--out", default="dpstat/output", help="输出根目录（默认 dpstat/output）")
    parser.add_argument("--name", default=None, help="输出子目录名（默认按模式/文件名自动生成）")
    parser.add_argument("--fps", type=float, default=None, help="覆盖 fps（默认从视频读取）")
    parser.add_argument("--smooth", type=int, default=5, help="平滑窗口（奇数，默认 5）")
    parser.add_argument("--profile", default="generic",
                        help="评分模板：generic/squat/curl/lateral_raise（默认 generic）")
    parser.add_argument("--dpi", type=int, default=150, help="图片 DPI（默认 150）")
    args = parser.parse_args(argv)

    seq, fps, source = _load_sequence(args.mode, args.path)

    if args.fps:
        fps = args.fps

    name = args.name
    if name is None:
        if args.path:
            base = os.path.splitext(os.path.basename(args.path))[0]
            name = f"{args.mode}_{base}"
        else:
            name = args.mode

    if all(s is None for s in seq):
        print("[warn] 没有检测到任何人体关键点，无法生成统计图。")
        return

    valid_count = sum(1 for s in seq if s is not None)
    print(f"数据来源: {source}")
    print(f"总帧数: {len(seq)}, 有效帧: {valid_count}, fps: {fps:g}")

    generate_all(
        seq,
        fps=fps,
        out_dir=args.out,
        name=name,
        source=source,
        smooth_window=args.smooth,
        profile=args.profile,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
