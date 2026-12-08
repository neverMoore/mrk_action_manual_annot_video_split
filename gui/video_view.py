"""
视频显示与播放模块

职责（全部与「视频」相关，不涉及主窗口布局）：
    - VideoSource  : OpenCV 视频源封装（打开 / 按帧号读取 / 元信息）
    - VideoView    : 按比例显示 BGR 帧的 QLabel 控件
    - VideoPanel   : 自包含的视频面板，内部管理
                       · 加载视频
                       · 逐帧显示（叠加骨架可选）
                       · 播放 / 暂停（QTimer 按 fps 推进）
                       · 后台线程关键点检测
                     并对外以信号广播状态，便于主窗口联动状态栏 / 点云等。

设计说明
--------
VideoPanel 不依赖 MainWindow；主窗口通过 public 方法与信号与之交互，
从而实现「主窗口布局」与「视频功能」解耦。
"""

from __future__ import annotations

import os
from typing import List, Optional

import cv2
import numpy as np

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from analysis import landmarks as LM
from gui.landmark_worker import LandmarkWorker


# --------------------------------------------------------------------------
# 视频源封装
# --------------------------------------------------------------------------
class VideoSource:
    """对 OpenCV 视频的轻量封装，提供按帧号读取。"""

    def __init__(self) -> None:
        self.cap: Optional[cv2.VideoCapture] = None
        self.path: Optional[str] = None
        self.fps: float = 30.0
        self.frame_count: int = 0
        self.width: int = 0
        self.height: int = 0

    def open(self, path: str) -> bool:
        self.release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            cap.release()
            return False
        self.cap = cap
        self.path = path
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and fps > 0 else 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return True

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def read_frame(self, index: int) -> Optional[np.ndarray]:
        """读取指定帧号（0-indexed）的 BGR 图像。"""
        if self.cap is None or self.frame_count <= 0:
            return None
        index = max(0, min(int(index), self.frame_count - 1))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        return frame if ok else None

    @property
    def is_open(self) -> bool:
        return self.cap is not None


# --------------------------------------------------------------------------
# 视频显示控件
# --------------------------------------------------------------------------
class VideoView(QLabel):
    """按比例显示 OpenCV BGR 帧的控件。"""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(320, 240)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setStyleSheet("background:#181a1e; color:#888; border:none;")
        self.setText("未加载视频")
        self._last_bgr: Optional[np.ndarray] = None

    def show_bgr(self, frame_bgr: Optional[np.ndarray]) -> None:
        if frame_bgr is None:
            return
        self._last_bgr = frame_bgr
        self._render()

    def clear_pixmap(self) -> None:
        self._last_bgr = None
        self.setPixmap(QPixmap())
        self.setText("未加载视频")

    def _render(self) -> None:
        if self._last_bgr is None:
            return
        rgb = cv2.cvtColor(self._last_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(qimg.copy())
        self.setPixmap(pix.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        ))

    def resizeEvent(self, event):  # noqa: N802 (Qt 命名)
        super().resizeEvent(event)
        self._render()


# --------------------------------------------------------------------------
# 视频面板：自包含的视频功能
# --------------------------------------------------------------------------
class VideoPanel(QFrame):
    """
    视频面板控件。内部封装视频源、显示、播放与关键点检测。

    对外信号
    --------
    loaded(dict)                 打开视频成功后广播元信息
    detectionProgress(int, int)  检测进度 (已处理, 总数)
    detectionFinished(list)      检测完成，广播每帧关键点
    detectionFailed(str)         检测失败
    frameChanged(int)            当前帧号变化
    landmarksUpdated(object)     当前帧关键点变化（(33,3) 或 None），供点云使用
    playStateChanged(bool)       播放状态变化（True=播放中, False=暂停/结束）
    """

    loaded = pyqtSignal(dict)
    detectionProgress = pyqtSignal(int, int)
    detectionFinished = pyqtSignal(list)
    detectionFailed = pyqtSignal(str)
    frameChanged = pyqtSignal(int)
    landmarksUpdated = pyqtSignal(object)
    playStateChanged = pyqtSignal(bool)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.video = VideoSource()
        self.landmarks: List[Optional[np.ndarray]] = []
        self.worker: Optional[LandmarkWorker] = None
        self.current_frame = 0
        self._draw_overlay = True

        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self._on_play_tick)

        self._build_ui()

    # ---------------- UI ----------------
    def _build_ui(self) -> None:
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            "QFrame{background:#1e1f22;border:1px solid #3a3d44;border-radius:6px;}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(4)
        title = QLabel("区域 2 · 视频显示")
        title.setStyleSheet("color:#9aa0aa; font-size:12px; border:none;"
                            "background:transparent;")
        head.addWidget(title)
        head.addStretch(1)
        lay.addLayout(head)

        self.view = VideoView()
        lay.addWidget(self.view, 1)

    # ---------------- 属性 ----------------
    @property
    def is_open(self) -> bool:
        return self.video.is_open

    @property
    def fps(self) -> float:
        return self.video.fps

    @property
    def frame_count(self) -> int:
        return self.video.frame_count

    @property
    def path(self) -> Optional[str]:
        return self.video.path

    def set_overlay_enabled(self, enabled: bool) -> None:
        """控制是否在视频上叠加关键点骨架。"""
        self._draw_overlay = bool(enabled)
        if self.is_open:
            self.refresh_frame()

    # ---------------- 加载视频 ----------------
    def load_video(self, path: str) -> bool:
        """加载视频并启动后台关键点检测。返回是否成功。"""
        if not self.video.open(path):
            return False

        self.landmarks = []
        self.current_frame = 0
        self.view.clear_pixmap()

        self.loaded.emit({
            "path": path,
            "name": os.path.basename(path),
            "fps": self.video.fps,
            "frame_count": self.video.frame_count,
            "width": self.video.width,
            "height": self.video.height,
        })

        self.refresh_frame()
        self.start_landmark_detection()
        return True

    # ---------------- 关键点检测 ----------------
    def start_landmark_detection(self) -> None:
        if not self.video.is_open or not self.video.path:
            return

        self.worker = LandmarkWorker(self.video.path)
        self.worker.progress.connect(self.detectionProgress.emit)
        self.worker.finished_ok.connect(self._on_detect_finished)
        self.worker.failed.connect(self.detectionFailed.emit)
        self.worker.start()

    def _on_detect_finished(self, landmarks: list) -> None:
        self.landmarks = list(landmarks)
        self.detectionFinished.emit(self.landmarks)
        self.refresh_frame()

    # ---------------- 帧显示 ----------------
    def show_frame(self, index: int) -> None:
        """跳到指定帧并刷新。"""
        if not self.video.is_open:
            return
        self.current_frame = max(0, min(int(index), self.video.frame_count - 1))
        self.refresh_frame()

    def refresh_frame(self) -> None:
        """按 current_frame 读帧、按需叠骨架、刷新显示并广播关键点。"""
        if not self.video.is_open:
            return
        frame = self.video.read_frame(self.current_frame)
        if frame is None:
            return

        frame_lm = None
        if self.landmarks and self.current_frame < len(self.landmarks):
            frame_lm = self.landmarks[self.current_frame]

        if self._draw_overlay and frame_lm is not None:
            frame = self.draw_landmarks(frame, frame_lm)

        self.view.show_bgr(frame)
        self.frameChanged.emit(self.current_frame)
        self.landmarksUpdated.emit(frame_lm)

    @staticmethod
    def draw_landmarks(frame: np.ndarray,
                       landmarks: Optional[np.ndarray]) -> np.ndarray:
        """在 BGR 帧上绘制骨架连线与关键点（x,y 归一化）。"""
        if landmarks is None:
            return frame
        lm = np.asarray(landmarks, dtype=np.float32)
        if lm.ndim != 2 or lm.shape[1] < 2 or lm.shape[0] < 33:
            return frame

        h, w = frame.shape[:2]
        pts = np.empty((lm.shape[0], 2), dtype=np.int32)
        pts[:, 0] = np.clip(lm[:, 0], 0.0, 1.0) * w
        pts[:, 1] = np.clip(lm[:, 1], 0.0, 1.0) * h

        for a, b in LM.POSE_CONNECTIONS:
            if a < len(pts) and b < len(pts):
                cv2.line(frame, tuple(pts[a]), tuple(pts[b]),
                         (0, 255, 0), 2, cv2.LINE_AA)
        for (x, y) in pts:
            cv2.circle(frame, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)
        return frame

    # ---------------- 播放 ----------------
    def set_playing(self, play: bool) -> None:
        """播放 / 暂停。"""
        if play:
            if not self.video.is_open:
                return
            interval = int(1000.0 / max(self.video.fps, 1.0))
            self.play_timer.start(max(15, interval))
            self.playStateChanged.emit(True)
        else:
            self.play_timer.stop()
            self.playStateChanged.emit(False)

    def is_playing(self) -> bool:
        return self.play_timer.isActive()

    def _stop_on_end(self) -> None:
        self.play_timer.stop()
        self.playStateChanged.emit(False)

    def _on_play_tick(self) -> None:
        if not self.video.is_open:
            self._stop_on_end()
            return
        next_frame = self.current_frame + 1
        if next_frame > self.video.frame_count - 1:
            self._stop_on_end()
            return
        self.current_frame = next_frame
        self.refresh_frame()

    # ---------------- 资源释放 ----------------
    def shutdown(self) -> None:
        """停止播放、终止检测线程、释放视频。"""
        self.play_timer.stop()
        if self.worker is not None and self.worker.isRunning():
            self.worker.requestInterruption()
            self.worker.wait(3000)
        self.video.release()
