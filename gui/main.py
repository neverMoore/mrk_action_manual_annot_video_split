"""
dpstat 本地 GUI 主窗口（PyQt6 + pyqtgraph）

本文件只负责「主窗口的布局与绘制」，以及区域间的信号接线，
具体功能实现拆到各自模块：

    gui/video_view.py      视频源 / 视频显示 / 播放 / 关键点检测（VideoPanel）
    gui/pointcloud_view.py 3D 点云显示
    gui/log_viewer.py      日志解析与展示
    gui/landmark_worker.py 关键点检测后台线程

窗口分为 4 个区域（参见 gui/layout.md）：
    1. 控件区（上方，单行）           —— 本文件构建
    2. 视频 / 3D 点云显示区（左下）   —— VideoPanel + PointCloudView
    3. 统计显示区（右上）             —— 占位，待实现
    4. 评估区（右下）                 —— 占位，待实现

运行
----
    python -m gui.main
    # 或
    python gui/main.py
"""

from __future__ import annotations

import json
import os
import sys
from typing import Optional

# 允许以脚本方式直接运行（python gui/main.py）
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from gui.log_viewer import build_log_payload, show_log_dialog
from gui.pointcloud_view import PointCloudView
from gui.stats_view import StatsView
from gui.video_view import VideoPanel


class MainWindow(QMainWindow):
    """主窗口：负责区域布局与区域间的信号接线。"""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("dpstat · 本地动作分析 GUI")
        self.resize(1320, 880)

        self._log_payload: Optional[dict] = None
        self._video_info: Optional[dict] = None   # 当前视频元信息（fps/宽高）

        self._build_ui()
        self._connect_signals()
        self._update_controls_enabled()

    # ==================================================================
    # UI 构建（只做布局与绘制）
    # ==================================================================
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        # ---- 区域 1：控件区（上方单行）----
        root.addWidget(self._build_control_bar())

        # 进度条（检测关键点时显示）
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        # ---- 区域 2/3/4：左右两列，列内均为上下布局 ----
        main_split = QSplitter(Qt.Orientation.Horizontal)

        # 左列：视频（上） + 3D 点云（下）
        self.left_col = QSplitter(Qt.Orientation.Vertical)
        self.left_col.setChildrenCollapsible(False)
        self.video_panel = VideoPanel()          # 区域 2 上半
        self.left_col.addWidget(self.video_panel)
        self.left_col.addWidget(self._build_pointcloud_area())  # 区域 2 下半
        self.left_col.setStretchFactor(0, 3)
        self.left_col.setStretchFactor(1, 2)
        self.left_col.setSizes([480, 320])
        main_split.addWidget(self.left_col)

        # 右列：区域 3（上） + 区域 4（下）
        self.right_col = QSplitter(Qt.Orientation.Vertical)
        self.right_col.setChildrenCollapsible(False)
        self.right_col.addWidget(self._build_stats_area())        # 区域 3
        self.right_col.addWidget(self._build_titled_area(
            "区域 4 · 评估", "评估区\n（待实现）"
        ))
        self.right_col.setStretchFactor(0, 3)
        self.right_col.setStretchFactor(1, 2)
        self.right_col.setSizes([480, 320])
        main_split.addWidget(self.right_col)

        # 左右列：宽度约 3 : 2
        main_split.setChildrenCollapsible(False)
        main_split.setStretchFactor(0, 3)
        main_split.setStretchFactor(1, 2)
        main_split.setSizes([780, 520])

        root.addWidget(main_split, 1)

        self.statusBar().showMessage("就绪")

    def _build_pointcloud_area(self) -> QFrame:
        """区域 2 下半：3D 点云区域（标题 + 重置视角按钮 + 点云视图）。"""
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet(
            "QFrame{background:#1e1f22;border:1px solid #3a3d44;border-radius:6px;}"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        head = QHBoxLayout()
        head.setSpacing(4)
        title = QLabel("区域 2 · 3D 点云显示")
        title.setStyleSheet("color:#9aa0aa; font-size:12px; border:none;"
                            "background:transparent;")
        head.addWidget(title)
        head.addStretch(1)

        self.btn_reset_view = QPushButton("重置视角")
        self.btn_reset_view.setFixedHeight(22)
        self.btn_reset_view.setStyleSheet("font-size:11px; padding:0 8px;")
        self.btn_reset_view.setToolTip("把 3D 视角恢复为默认斜视角度")
        self.btn_reset_view.clicked.connect(self.on_reset_3d_view)
        head.addWidget(self.btn_reset_view)
        lay.addLayout(head)

        self.pointcloud = PointCloudView()
        lay.addWidget(self.pointcloud, 1)
        return frame

    def _build_stats_area(self) -> QFrame:
        """区域 3：统计显示区（标题 + StatsView）。"""
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet(
            "QFrame{background:#1e1f22;border:1px solid #3a3d44;border-radius:6px;}"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        title = QLabel("区域 3 · 统计显示")
        title.setStyleSheet("color:#9aa0aa; font-size:12px; border:none;"
                            "background:transparent;")
        lay.addWidget(title)

        self.stats = StatsView()
        lay.addWidget(self.stats, 1)
        return frame

    def _build_titled_area(self, title: str, placeholder: str) -> QFrame:
        """带标题的占位区域（区域 3 / 区域 4 用）。"""
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet(
            "QFrame{background:#1e1f22;border:1px solid #3a3d44;border-radius:6px;}"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("color:#9aa0aa; font-size:12px; border:none;"
                                "background:transparent;")
        lay.addWidget(title_lbl)

        lay.addWidget(self._build_placeholder(placeholder), 1)
        return frame

    @staticmethod
    def _build_placeholder(text: str) -> QFrame:
        frame = QFrame()
        frame.setFrameShape(QFrame.Shape.StyledPanel)
        frame.setStyleSheet(
            "QFrame{background:#181a1e;border:1px dashed #4a4d55;"
            "border-radius:4px;}"
        )
        lay = QVBoxLayout(frame)
        lay.setContentsMargins(2, 2, 2, 2)
        lbl = QLabel(text)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("color:#9aa0aa; font-size:14px; border:none;"
                          "background:transparent;")
        lay.addWidget(lbl)
        return frame

    def _build_control_bar(self) -> QWidget:
        """控件区：窗口上方，全部控件横向排成单行。"""
        bar = QFrame()
        bar.setFrameShape(QFrame.Shape.StyledPanel)
        bar.setStyleSheet(
            "QFrame{background:#26282d;border:1px solid #3a3d44;border-radius:6px;}"
        )
        row = QHBoxLayout(bar)
        row.setContentsMargins(8, 6, 8, 6)
        row.setSpacing(6)

        # 视频加载
        self.btn_load = QPushButton("加载视频")
        self.btn_load.setToolTip("选择本地视频文件")
        self.btn_load.clicked.connect(self.on_load_video)
        row.addWidget(self.btn_load)

        # landmarks 复选框
        self.chk_landmarks = QCheckBox("landmarks")
        self.chk_landmarks.setToolTip("在视频上叠加关键点骨架")
        self.chk_landmarks.setChecked(True)
        self.chk_landmarks.stateChanged.connect(self.on_overlay_toggled)
        row.addWidget(self.chk_landmarks)

        # 播放
        self.btn_play = QPushButton("播放")
        self.btn_play.setCheckable(True)
        self.btn_play.setToolTip("播放 / 暂停")
        self.btn_play.toggled.connect(self.on_play_toggled)
        row.addWidget(self.btn_play)

        row.addWidget(self._sep())

        # 帧号 + 帧显示
        row.addWidget(QLabel("帧号"))
        self.spin_frame = QSpinBox()
        self.spin_frame.setRange(0, 0)
        self.spin_frame.setFixedWidth(84)
        self.spin_frame.setToolTip("输入帧号后点「帧显示」跳转")
        row.addWidget(self.spin_frame)

        self.btn_show_frame = QPushButton("帧显示")
        self.btn_show_frame.setToolTip("跳转到输入框中的帧并显示")
        self.btn_show_frame.clicked.connect(self.on_show_frame)
        row.addWidget(self.btn_show_frame)

        row.addWidget(self._sep())

        # 切分 + 范围
        row.addWidget(QLabel("切分"))
        self.combo_segment = QComboBox()
        self.combo_segment.addItems(["不切分", "自动计数", "手动区间"])
        self.combo_segment.setFixedWidth(104)
        self.combo_segment.setToolTip("动作切分方式")
        row.addWidget(self.combo_segment)

        row.addWidget(QLabel("范围"))
        self.spin_seg_start = QSpinBox()
        self.spin_seg_start.setRange(0, 0)
        self.spin_seg_start.setFixedWidth(76)
        self.spin_seg_start.setToolTip("切分起始帧")
        row.addWidget(self.spin_seg_start)

        row.addWidget(QLabel("~"))
        self.spin_seg_end = QSpinBox()
        self.spin_seg_end.setRange(0, 0)
        self.spin_seg_end.setFixedWidth(76)
        self.spin_seg_end.setToolTip("切分结束帧")
        row.addWidget(self.spin_seg_end)

        # 切分存储
        self.btn_save_segment = QPushButton("切分存储")
        self.btn_save_segment.setToolTip("把当前切分范围保存到 JSON")
        self.btn_save_segment.clicked.connect(self.on_save_segment)
        row.addWidget(self.btn_save_segment)

        row.addWidget(self._sep())

        # 加载日志 + 日志
        self.btn_load_log = QPushButton("加载日志")
        self.btn_load_log.setToolTip("选择 _summary_log.txt 或 .json 日志")
        self.btn_load_log.clicked.connect(self.on_load_log)
        row.addWidget(self.btn_load_log)

        self.btn_log = QPushButton("日志")
        self.btn_log.setToolTip("查看日志（JSON 视图，可滚动）")
        self.btn_log.clicked.connect(self.on_show_log)
        row.addWidget(self.btn_log)

        row.addStretch(1)
        return bar

    @staticmethod
    def _sep() -> QFrame:
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setStyleSheet("color:#3a3d44;")
        return line

    # ==================================================================
    # 信号接线（区域间联动）
    # ==================================================================
    def _connect_signals(self) -> None:
        # 视频面板 -> 主窗口
        self.video_panel.loaded.connect(self.on_video_loaded)
        self.video_panel.detectionProgress.connect(self.on_detect_progress)
        self.video_panel.detectionFinished.connect(self.on_detect_finished)
        self.video_panel.detectionFailed.connect(self.on_detect_failed)
        self.video_panel.frameChanged.connect(self.on_frame_changed)
        self.video_panel.landmarksUpdated.connect(self.on_landmarks_updated)
        self.video_panel.playStateChanged.connect(self.on_play_state_changed)

    # ==================================================================
    # 控件区动作
    # ==================================================================
    def on_load_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "",
            "视频文件 (*.mp4 *.MP4 *.mov *.MOV *.avi *.mkv);;所有文件 (*)",
        )
        if not path:
            return
        if not self.video_panel.load_video(path):
            QMessageBox.critical(self, "错误", f"无法打开视频：\n{path}")

    def on_overlay_toggled(self, _state: int) -> None:
        self.video_panel.set_overlay_enabled(self.chk_landmarks.isChecked())

    def on_play_toggled(self, checked: bool) -> None:
        if checked and not self.video_panel.is_open:
            self.btn_play.setChecked(False)
            return
        self.video_panel.set_playing(checked)

    def on_show_frame(self) -> None:
        if self.video_panel.is_open:
            self.video_panel.show_frame(self.spin_frame.value())

    def on_reset_3d_view(self) -> None:
        self.pointcloud.reset_view()

    # ==================================================================
    # 视频面板信号处理
    # ==================================================================
    def on_video_loaded(self, info: dict) -> None:
        self._video_info = info
        self.pointcloud.reset_to_empty()
        self.stats.set_data([], info["fps"], info["width"], info["height"])
        last = max(0, info["frame_count"] - 1)
        self.spin_frame.setRange(0, last)
        self.spin_frame.setValue(0)
        self.spin_seg_start.setRange(0, last)
        self.spin_seg_end.setRange(0, last)
        self.spin_seg_start.setValue(0)
        self.spin_seg_end.setValue(last)

        self.statusBar().showMessage(
            f"已加载：{info['name']} · "
            f"{info['width']}×{info['height']} · "
            f"{info['fps']:.1f}fps · {info['frame_count']} 帧"
        )
        # 检测开始
        self.progress.setVisible(True)
        self.progress.setRange(0, 0)
        self.progress.setValue(0)
        self.btn_load.setEnabled(False)
        self._update_controls_enabled()

    def on_detect_progress(self, done: int, total: int) -> None:
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(min(done, total))
        self.statusBar().showMessage(f"正在检测关键点 {done}/{total} …")

    def on_detect_finished(self, landmarks: list) -> None:
        self.progress.setVisible(False)
        self.btn_load.setEnabled(True)
        valid = sum(1 for x in landmarks if x is not None)
        self.statusBar().showMessage(
            f"关键点检测完成：{valid}/{len(landmarks)} 帧有效"
        )
        # 把检测结果交给统计区（供用户绘制曲线）
        if self._video_info is not None:
            self.stats.set_data(
                landmarks,
                self._video_info["fps"],
                self._video_info["width"],
                self._video_info["height"],
            )
        self._update_controls_enabled()

    def on_detect_failed(self, msg: str) -> None:
        self.progress.setVisible(False)
        self.btn_load.setEnabled(True)
        QMessageBox.critical(self, "关键点检测失败", msg)
        self.statusBar().showMessage("关键点检测失败")

    def on_frame_changed(self, index: int) -> None:
        self.spin_frame.setValue(index)

    def on_landmarks_updated(self, landmarks: object) -> None:
        # 3D 点云与视频同步（独立于视频骨架开关）
        self.pointcloud.update_landmarks(landmarks)

    def on_play_state_changed(self, playing: bool) -> None:
        # 播放/暂停或播放到末尾时，同步按钮文字与勾选状态
        self.btn_play.blockSignals(True)
        self.btn_play.setChecked(playing)
        self.btn_play.setText("暂停" if playing else "播放")
        self.btn_play.blockSignals(False)

    # ==================================================================
    # 控件启用状态
    # ==================================================================
    def _update_controls_enabled(self) -> None:
        has_video = self.video_panel.is_open
        self.btn_play.setEnabled(has_video)
        self.spin_frame.setEnabled(has_video)
        self.btn_show_frame.setEnabled(has_video)
        self.combo_segment.setEnabled(has_video)
        self.spin_seg_start.setEnabled(has_video)
        self.spin_seg_end.setEnabled(has_video)
        self.btn_save_segment.setEnabled(has_video)
        self.btn_log.setEnabled(self._log_payload is not None)
        if not has_video and self.btn_play.isChecked():
            self.btn_play.blockSignals(True)
            self.btn_play.setChecked(False)
            self.btn_play.setText("播放")
            self.btn_play.blockSignals(False)

    # ==================================================================
    # 切分存储
    # ==================================================================
    def on_save_segment(self) -> None:
        if not self.video_panel.is_open:
            return
        start = self.spin_seg_start.value()
        end = self.spin_seg_end.value()
        if end < start:
            QMessageBox.warning(self, "提示", "结束帧不能小于起始帧")
            return

        fps = self.video_panel.fps
        payload = {
            "video": os.path.basename(self.video_panel.path or ""),
            "video_path": self.video_panel.path,
            "fps": fps,
            "frame_count": self.video_panel.frame_count,
            "mode": self.combo_segment.currentText(),
            "segment": {
                "start_frame": start,
                "end_frame": end,
                "start_time": start / fps,
                "end_time": end / fps,
            },
        }
        default_name = os.path.splitext(
            os.path.basename(self.video_panel.path or "segment"))[0]
        path, _ = QFileDialog.getSaveFileName(
            self, "保存切分", f"{default_name}_segment.json", "JSON (*.json)",
        )
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            self.statusBar().showMessage(f"切分已保存：{path}")
        except OSError as exc:
            QMessageBox.critical(self, "保存失败", str(exc))

    # ==================================================================
    # 日志
    # ==================================================================
    def on_load_log(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "选择日志文件", "", "日志 (*.txt *.log *.json);;所有文件 (*)",
        )
        if not path:
            return
        try:
            self._log_payload = build_log_payload(path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "日志解析失败", f"{type(exc).__name__}: {exc}")
            return
        self.btn_log.setEnabled(True)
        self.statusBar().showMessage(f"日志已加载：{os.path.basename(path)}")

    def on_show_log(self) -> None:
        if self._log_payload is None:
            QMessageBox.information(self, "提示", "还没有加载日志文件")
            return
        show_log_dialog(self, self._log_payload)

    # ==================================================================
    # 关闭
    # ==================================================================
    def closeEvent(self, event):  # noqa: N802
        self.video_panel.shutdown()
        super().closeEvent(event)


def main() -> int:
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
