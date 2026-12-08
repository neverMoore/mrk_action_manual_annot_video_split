"""
区域 3 · 统计显示区

在 3 个纵向坐标系中同时绘制多组曲线：

    模式一 「landmark」——每个关键点的 位置 / 速度 / 加速度
        子图1: 位置   (px 分量 x, y [, z])
        子图2: 速度   (px/s 分量)
        子图3: 加速度 (px/s^2 分量)
        注：位置用像素坐标（归一化 * 视频宽高）；速度/加速度由 kinematics
            在归一化坐标下求导后同样换算到像素尺度。

    模式二 「关节角度」——每个关节的 角度 / 角速度 / 角加速度
        子图1: 角度   (deg)
        子图2: 角速度 (deg/s)
        子图3: 角加速度 (deg/s^2)

支持同时选择多个 landmark / 关节：同一子图内多条曲线，用颜色区分并带图例。

横坐标统一为「帧序号」（0,1,2,...），便于与视频逐帧对应；三个子图 X 轴联动。
曲线值仍按秒为单位计算速度/角速度等（fps 参与求导），只是横轴以帧显示。

数据来源
--------
由外部传入「已检测的 landmarks 序列」(List[Optional[ndarray(33,3)]]) 与元信息
（fps、视频宽高）。运动学计算全部交给 analysis.kinematics，本模块只负责：
    选取数据 -> 计算 -> 归一化到像素 -> 绘制。
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from analysis import landmarks as LM
from analysis import kinematics as KIN


# 曲线配色（足够多，循环使用）
_COLORS = [
    (239, 83, 80),     # 红
    (66, 165, 245),    # 蓝
    (102, 187, 106),   # 绿
    (255, 167, 38),    # 橙
    (171, 71, 188),    # 紫
    (38, 166, 154),    # 青
    (255, 213, 79),    # 黄
    (141, 110, 99),    # 棕
]


class StatsView(QWidget):
    """区域 3：统计曲线显示。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        # 数据缓存
        self._seq: List[Optional[np.ndarray]] = []
        self._fps: float = 30.0
        self._width: int = 1
        self._height: int = 1
        self._analysis: Optional[dict] = None   # analyze_sequence 结果缓存
        self._analysis_key: Optional[tuple] = None

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        lay.addWidget(self._build_toolbar())
        lay.addWidget(self._build_plots(), 1)

    # ------------------------------------------------------------------
    # 顶部控件
    # ------------------------------------------------------------------
    def _build_toolbar(self) -> QWidget:
        bar = QFrame()
        bar.setStyleSheet("QFrame{background:transparent;border:none;}")
        row = QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        row.addWidget(QLabel("类型"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItems(["landmark 位置", "关节角度"])
        self.combo_mode.setFixedWidth(120)
        self.combo_mode.setToolTip(
            "landmark：绘制关键点的位置/速度/加速度\n"
            "关节角度：绘制关节的角度/角速度/角加速度"
        )
        self.combo_mode.currentIndexChanged.connect(self._on_mode_changed)
        row.addWidget(self.combo_mode)

        row.addWidget(QLabel("索引"))
        self.edit_indices = QLineEdit()
        self.edit_indices.setPlaceholderText("如 15,16 或 left_knee,right_knee")
        self.edit_indices.setToolTip(
            "多个用逗号分隔。\n"
            "landmark 模式填索引号(0-32)；关节模式填关节名。"
        )
        self.edit_indices.setMinimumWidth(220)
        row.addWidget(self.edit_indices, 1)

        self.btn_draw = QPushButton("绘制")
        self.btn_draw.setFixedHeight(24)
        self.btn_draw.clicked.connect(self.redraw)
        row.addWidget(self.btn_draw)

        self.btn_clear = QPushButton("清除")
        self.btn_clear.setFixedHeight(24)
        self.btn_clear.clicked.connect(self.clear_plots)
        row.addWidget(self.btn_clear)

        return bar

    def _build_plots(self) -> QWidget:
        container = QWidget()
        v = QVBoxLayout(container)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(2)

        pg.setConfigOptions(antialias=True)

        self.plot_pos = self._make_plot("位置 / 角度", "px / deg")
        self.plot_vel = self._make_plot("速度 / 角速度", "px/s / deg/s")
        self.plot_acc = self._make_plot("加速度 / 角加速度", "px/s² / deg/s²")

        for p in (self.plot_pos, self.plot_vel, self.plot_acc):
            v.addWidget(p, 1)

        # 三个图共用 X 轴：任意一个平移/缩放时同步其它两个
        self.plot_vel.setXLink(self.plot_pos)
        self.plot_acc.setXLink(self.plot_pos)
        # 底部图显示 X 轴标签（时间）
        self.plot_pos.getAxis("bottom").setStyle(showValues=False)
        self.plot_vel.getAxis("bottom").setStyle(showValues=False)
        self.plot_acc.setLabel("bottom", "帧序号")

        return container

    @staticmethod
    def _make_plot(title: str, ylabel: str) -> pg.PlotWidget:
        p = pg.PlotWidget()
        p.setBackground("#181a1e")
        p.showGrid(x=True, y=True, alpha=0.15)
        p.setTitle(title, color="#9aa0aa", size="9pt")
        p.setLabel("left", ylabel)
        p.getAxis("left").setPen(pg.mkPen("#3a3d44"))
        p.getAxis("bottom").setPen(pg.mkPen("#3a3d44"))
        p.getAxis("left").setTextPen(pg.mkPen("#9aa0aa"))
        p.getAxis("bottom").setTextPen(pg.mkPen("#9aa0aa"))
        p.addLegend(offset=(-8, 8), labelTextColor="#c8ccd4")
        return p

    # ------------------------------------------------------------------
    # 外部数据接口
    # ------------------------------------------------------------------
    def set_data(
        self,
        seq: Sequence[Optional[np.ndarray]],
        fps: float,
        width: int,
        height: int,
    ) -> None:
        """外部（主窗口）传入最新的 landmarks 序列与视频元信息。"""
        self._seq = list(seq) if seq else []
        self._fps = float(fps) if fps and fps > 0 else 30.0
        self._width = int(width) if width and width > 0 else 1
        self._height = int(height) if height and height > 0 else 1
        # 数据变了，失效缓存
        self._analysis = None
        self._analysis_key = None

    def has_data(self) -> bool:
        return bool(self._seq)

    # ------------------------------------------------------------------
    # 模式切换
    # ------------------------------------------------------------------
    def _on_mode_changed(self, index: int) -> None:
        if index == 0:
            self.edit_indices.setPlaceholderText("如 15,16 或 0,11,12")
            self._set_plot_titles("位置", "速度", "加速度")
            self.plot_pos.setLabel("left", "px")
            self.plot_vel.setLabel("left", "px/s")
            self.plot_acc.setLabel("left", "px/s²")
        else:
            self.edit_indices.setPlaceholderText("如 left_knee,right_knee")
            self._set_plot_titles("角度", "角速度", "角加速度")
            self.plot_pos.setLabel("left", "deg")
            self.plot_vel.setLabel("left", "deg/s")
            self.plot_acc.setLabel("left", "deg/s²")

    def _set_plot_titles(self, a: str, b: str, c: str) -> None:
        self.plot_pos.setTitle(a, color="#9aa0aa", size="9pt")
        self.plot_vel.setTitle(b, color="#9aa0aa", size="9pt")
        self.plot_acc.setTitle(c, color="#9aa0aa", size="9pt")

    # ------------------------------------------------------------------
    # 清除
    # ------------------------------------------------------------------
    def clear_plots(self) -> None:
        for p in (self.plot_pos, self.plot_vel, self.plot_acc):
            p.clear()
            p.addLegend(offset=(-8, 8), labelTextColor="#c8ccd4")

    # ------------------------------------------------------------------
    # 解析索引输入
    # ------------------------------------------------------------------
    def _parse_indices(self) -> Optional[list]:
        """解析输入框内容。

        landmark 模式：返回 [int, ...]；关节模式：返回 [str, ...]。
        解析失败返回 None（并在图标题提示）。
        """
        raw = self.edit_indices.text().strip()
        if not raw:
            return None
        items = [s.strip() for s in raw.replace("，", ",").split(",") if s.strip()]
        if not items:
            return None

        if self.combo_mode.currentIndex() == 0:
            # landmark：整数索引
            out = []
            for s in items:
                try:
                    idx = int(s)
                except ValueError:
                    return None
                if not (0 <= idx < LM.NUM_LANDMARKS):
                    return None
                out.append(idx)
            return out
        else:
            # 关节：名称
            out = []
            for s in items:
                if s not in LM.JOINTS:
                    return None
                out.append(s)
            return out

    # ------------------------------------------------------------------
    # 计算 & 绘制
    # ------------------------------------------------------------------
    def _get_analysis(self) -> Optional[dict]:
        """惰性计算并缓存 analyze_sequence 结果（数据不变时复用）。"""
        if not self._seq:
            return None
        key = (len(self._seq), self._fps)
        if self._analysis is not None and self._analysis_key == key:
            return self._analysis
        try:
            self._analysis = KIN.analyze_sequence(self._seq, fps=self._fps)
        except Exception:  # noqa: BLE001
            self._analysis = None
        self._analysis_key = key
        return self._analysis

    def redraw(self) -> None:
        """根据输入重新绘制曲线。"""
        self.clear_plots()

        if not self._seq:
            self._show_hint("尚无数据：请先加载视频并完成关键点检测")
            return

        indices = self._parse_indices()
        if indices is None:
            self._show_hint("索引格式有误，请检查输入")
            return
        if not indices:
            return

        analysis = self._get_analysis()
        if analysis is None:
            self._show_hint("运动学计算失败")
            return

        T = len(self._seq)
        frames = np.arange(T, dtype=np.float64)   # 横坐标 = 帧序号，便于与视频对齐

        if self.combo_mode.currentIndex() == 0:
            self._draw_landmarks(indices, analysis, frames)
        else:
            self._draw_joints(indices, analysis, frames)

        self.plot_pos.enableAutoRange()

    # -- landmark 模式：位置 / 速度 / 加速度（像素尺度） --
    def _draw_landmarks(self, indices: List[int], analysis: dict, x: np.ndarray) -> None:
        seq_arr = KIN.to_array(self._seq)
        smoothed = KIN.smooth(KIN.fill_missing(seq_arr), window=5)

        # 像素尺度换算：x * w, y * h, z * w（z 无绝对尺度，用 w 近似缩放）
        sx, sy, sz = float(self._width), float(self._height), float(self._width)

        for ci, idx in enumerate(indices):
            color = _COLORS[ci % len(_COLORS)]
            pen = pg.mkPen(color=color, width=1.6)
            name = LM.LANDMARK_NAMES.get(idx, str(idx))

            # 位置（像素）
            px = smoothed[:, idx, 0] * sx
            py = smoothed[:, idx, 1] * sy
            pz = smoothed[:, idx, 2] * sz
            self.plot_pos.plot(x, px, pen=pen, name=f"{name}.x")
            self.plot_pos.plot(x, py, pen=pg.mkPen(_shade(color), width=1.2,
                                                   style=Qt.PenStyle.DashLine),
                               name=f"{name}.y")
            self.plot_pos.plot(x, pz, pen=pg.mkPen(_shade(color, 0.6), width=1.0,
                                                   style=Qt.PenStyle.DotLine),
                               name=f"{name}.z")

            # 速度（像素/秒）
            vel = KIN.landmark_velocity(smoothed, idx, fps=self._fps, use_3d=True)
            self.plot_vel.plot(x, vel[:, 0] * sx, pen=pen, name=f"{name}.vx")
            self.plot_vel.plot(x, vel[:, 1] * sy,
                               pen=pg.mkPen(_shade(color), width=1.2,
                                            style=Qt.PenStyle.DashLine),
                               name=f"{name}.vy")

            # 加速度（像素/秒²）—— 用加速度模长更直观
            acc = KIN.landmark_acceleration(smoothed, idx, fps=self._fps, use_3d=True)
            acc_mag = np.linalg.norm(acc[:, :2], axis=1) * sx
            self.plot_acc.plot(x, acc_mag, pen=pen, name=f"{name}.|a|")

    # -- 关节模式：角度 / 角速度 / 角加速度 --
    def _draw_joints(self, joints: List[str], analysis: dict, x: np.ndarray) -> None:
        angles = analysis["angles"]
        ang_vel = analysis["angular_velocity"]
        ang_acc = analysis["angular_acceleration"]

        for ci, joint in enumerate(joints):
            color = _COLORS[ci % len(_COLORS)]
            pen = pg.mkPen(color=color, width=1.8)
            name = LM.JOINT_NAMES_CN.get(joint, joint)

            self.plot_pos.plot(x, angles[joint], pen=pen, name=name)
            self.plot_vel.plot(x, ang_vel[joint], pen=pen, name=name)
            self.plot_acc.plot(x, ang_acc[joint], pen=pen, name=name)

    # -- 无数据/错误提示（画到位置子图上） --
    def _show_hint(self, text: str) -> None:
        self.clear_plots()
        self.plot_pos.setTitle(f"⚠ {text}", color="#e57373", size="9pt")

    def _restore_titles(self) -> None:
        if self.combo_mode.currentIndex() == 0:
            self._set_plot_titles("位置", "速度", "加速度")
        else:
            self._set_plot_titles("角度", "角速度", "角加速度")


def _shade(rgb, factor: float = 0.7):
    """把颜色按 factor 变暗，用于同组曲线的 x/y/z 区分。"""
    return tuple(int(c * factor) for c in rgb)
