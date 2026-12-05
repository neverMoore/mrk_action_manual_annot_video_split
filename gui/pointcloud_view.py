"""
3D 点云显示视图（pyqtgraph.opengl）

把 MediaPipe 的 33 个关键点以 3D 点云 + 骨架连线的形式显示，
并在双脚所在高度绘制一个「水平参考面」网格，便于观察身体相对地面的姿态。

坐标约定
--------
MediaPipe 输出 (x, y, z)：
    x, y 归一化到 [0, 1]，屏幕坐标 y 轴向下
    z 为相对深度（腕部附近为原点，越小越靠近镜头）

转换到 3D 显示坐标（y 轴向上）：
    X = x - cx
    Y = -(y - cy)          # 翻转，使 y 向上
    Z = z                   # 深度方向
其中 (cx, cy) 取髋部中点，让模型大致居中。
为便于观察，坐标再放大到「米」量级（乘以一个经验系数）。

水平面
------
用双脚（heel / foot_index）的最低点作为地面高度，
在该高度放一个 GLGridItem 作为水平参考面。
"""

from __future__ import annotations

from typing import Optional

import numpy as np

import pyqtgraph.opengl as gl
from PyQt6.QtWidgets import QWidget, QVBoxLayout

from analysis import landmarks as LM


# 关键点索引快捷方式
_L_HIP = LM.LEFT_HIP
_R_HIP = LM.RIGHT_HIP
_GROUND_IDX = [
    LM.LEFT_HEEL, LM.RIGHT_HEEL,
    LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX,
]

# 归一化坐标 -> 显示单位的放大系数（经验值，让模型在视口中大小合适）
_SCALE = 2.0


class PointCloudView(QWidget):
    """3D 点云 + 骨架 + 地面水平面。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        # 3D 视口
        self.view = gl.GLViewWidget()
        self.view.setCameraPosition(distance=4.0, elevation=15, azimuth=45)
        self.view.setBackgroundColor((24, 26, 30, 255))
        lay.addWidget(self.view)

        # ---- 地面水平面（网格） ----
        # GLGridItem 默认在 y=0 平面；稍后按脚部高度平移
        self.grid = gl.GLGridItem()
        self.grid.setSize(x=4.0, y=4.0)
        self.grid.setSpacing(x=0.25, y=0.25)
        self.grid.setColor((70, 78, 92, 180))
        self.view.addItem(self.grid)

        # ---- 骨架连线 ----
        self.skeleton = gl.GLLinePlotItem(
            pos=np.zeros((len(LM.POSE_CONNECTIONS) * 2, 3), dtype=np.float32),
            color=(0.0, 0.9, 0.45, 0.9),
            width=2.0,
            antialias=True,
            mode="lines",
        )
        self.view.addItem(self.skeleton)

        # ---- 关键点点云 ----
        self.scatter = gl.GLScatterPlotItem(
            pos=np.zeros((LM.NUM_LANDMARKS, 3), dtype=np.float32),
            color=(0.95, 0.25, 0.25, 1.0),
            size=8.0,
            pxMode=True,
        )
        self.view.addItem(self.scatter)

        self.reset_to_empty()

    # ---------------- 数据更新 ----------------
    def reset_to_empty(self) -> None:
        """无数据时隐藏点和骨架，网格归位。"""
        self.scatter.setData(
            pos=np.zeros((LM.NUM_LANDMARKS, 3), dtype=np.float32),
            color=(0.95, 0.25, 0.25, 0.0),
        )
        self.skeleton.setData(
            pos=np.zeros((len(LM.POSE_CONNECTIONS) * 2, 3), dtype=np.float32),
            color=(0.0, 0.9, 0.45, 0.0),
        )
        self.grid.resetTransform()
        self._last_ground_y: Optional[float] = None

    def update_landmarks(self, landmarks: Optional[np.ndarray]) -> None:
        """用一帧的 (33, 3) 关键点刷新 3D 显示。"""
        if landmarks is None:
            self.reset_to_empty()
            return

        lm = np.asarray(landmarks, dtype=np.float32)
        if lm.ndim != 2 or lm.shape[0] < LM.NUM_LANDMARKS or lm.shape[1] < 3:
            self.reset_to_empty()
            return

        pts3d = self._to_display_coords(lm)

        # 点云
        self.scatter.setData(
            pos=pts3d,
            color=(0.95, 0.25, 0.25, 1.0),
            size=8.0,
        )

        # 骨架：每条连接展开成两个端点
        seg = np.empty((len(LM.POSE_CONNECTIONS) * 2, 3), dtype=np.float32)
        for i, (a, b) in enumerate(LM.POSE_CONNECTIONS):
            seg[2 * i] = pts3d[a]
            seg[2 * i + 1] = pts3d[b]
        self.skeleton.setData(
            pos=seg,
            color=(0.0, 0.9, 0.45, 0.9),
            width=2.0,
        )

        # 地面水平面：移到双脚最低处
        ground_y = float(np.min(pts3d[_GROUND_IDX, 1]))
        if self._last_ground_y is None or abs(ground_y - self._last_ground_y) > 1e-6:
            self.grid.resetTransform()
            self.grid.translate(0.0, ground_y, 0.0)
            self._last_ground_y = ground_y

    def _to_display_coords(self, lm: np.ndarray) -> np.ndarray:
        """
        归一化 (x, y, z) -> 3D 显示坐标。

        x, y 以髋部中点为原点；y 取反使屏幕「下」变为 3D 的「下」；
        z 保持（深度）。最后整体乘以 _SCALE。
        """
        x = lm[:, 0]
        y = lm[:, 1]
        z = lm[:, 2]

        # 居中：以髋部中点为中心
        cx = (x[_L_HIP] + x[_R_HIP]) * 0.5
        cy = (y[_L_HIP] + y[_R_HIP]) * 0.5

        out = np.empty((lm.shape[0], 3), dtype=np.float32)
        out[:, 0] = (x - cx) * _SCALE
        out[:, 1] = -(y - cy) * _SCALE      # 翻转：屏幕 y 向下 -> 3D y 向上
        out[:, 2] = z * _SCALE
        return out

    _last_ground_y: Optional[float] = None

    # ---------------- 视角控制 ----------------
    def reset_view(self) -> None:
        self.view.setCameraPosition(distance=4.0, elevation=15, azimuth=45)
