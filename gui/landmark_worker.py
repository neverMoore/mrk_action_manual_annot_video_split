"""
后台线程：在子线程里跑 estimate_landmarks，避免阻塞 GUI。

estimate_landmarks 是同步阻塞的（整段视频跑完才返回），
因此必须放到 QThread 中执行，并用进度信号刷新 UI。
"""

from __future__ import annotations

import os
import sys
from typing import List, Optional

import numpy as np

from PyQt6.QtCore import QThread, pyqtSignal

# 确保能找到 landmarks/estimating.py
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _p in (_ROOT, os.path.join(_ROOT, "landmarks")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class LandmarkWorker(QThread):
    """在后台线程中逐帧检测关键点。"""

    progress = pyqtSignal(int, int)          # (已处理帧数, 总帧数)
    finished_ok = pyqtSignal(list)           # List[Optional[np.ndarray]]
    failed = pyqtSignal(str)

    def __init__(self, video_path: str, parent=None) -> None:
        super().__init__(parent)
        self.video_path = video_path

    def run(self) -> None:  # noqa: D401 (Qt 线程入口)
        try:
            import cv2

            from estimating import estimate_landmarks

            # 先取总帧数用于进度显示
            cap = cv2.VideoCapture(self.video_path)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
            cap.release()

            self.progress.emit(0, total)

            # estimate_landmarks 不支持逐帧回调，这里整段跑完后一次性推进度
            seq = estimate_landmarks(self.video_path, draw=False)

            if self.isInterruptionRequested():
                return

            self.progress.emit(len(seq), len(seq) or total)
            self.finished_ok.emit(list(seq))
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.failed.emit(f"{type(exc).__name__}: {exc}")
