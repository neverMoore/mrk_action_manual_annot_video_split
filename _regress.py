# -*- coding: utf-8 -*-
"""GUI 整体回归：确认 3D 点云集成后，原有功能仍正常。"""
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt6.QtWidgets import QApplication, QHBoxLayout

from gui.main import MainWindow

VIDEO = os.path.join("dpstat", "web", "uploads", "_test_squat.mp4")
app = QApplication(sys.argv)
win = MainWindow()
win.show()

print("=" * 64)
print("GUI 整体回归（含 3D 点云）")
print("=" * 64)

# 1 控件区
print(f"[1] 控件区单行: {isinstance(win.btn_load.parent().layout(), QHBoxLayout)}")

# 2 3D 点云控件存在
print(f"[2] 3D 点云视图: {hasattr(win, 'pointcloud')}")
print(f"    重置视角按钮: {hasattr(win, 'btn_reset_view')}")

# 3 布局比例未变
print(f"[3] 左列上下: {win.left_col.sizes()}  右列上下: {win.right_col.sizes()}")

# 4 真实检测 + 帧切换时点云同步
win.video.open(VIDEO)
win.spin_frame.setRange(0, win.video.frame_count - 1)
win.refresh_frame()

from gui.landmark_worker import LandmarkWorker
state = {"done": False, "err": None, "lms": None}
w = LandmarkWorker(VIDEO)
w.finished_ok.connect(lambda l: state.update(done=True, lms=l))
w.failed.connect(lambda m: state.update(err=m))
w.start()
t0 = time.time()
while not state["done"] and state["err"] is None and time.time() - t0 < 120:
    app.processEvents()
    time.sleep(0.05)

if state["err"]:
    print(f"[4] 检测失败: {state['err']}")
else:
    win.landmarks = list(state["lms"])
    valid = sum(1 for x in win.landmarks if x is not None)
    print(f"[4] 检测: {len(win.landmarks)} 帧, {valid} 有效, {time.time()-t0:.1f}s")

    # 帧切换：视频 + 点云应同步
    print("[5] 帧切换同步（视频 + 3D 点云）")
    for fr in (0, 30, 60, 119):
        win.current_frame = fr
        win.refresh_frame()
        video_ok = win.video_view.pixmap() is not None
        pc_ground = win.pointcloud._last_ground_y
        pc_ok = pc_ground is not None
        print(f"    帧 {fr:3d}: 视频={'OK' if video_ok else 'FAIL'}  "
              f"点云={'OK' if pc_ok else 'FAIL'} 地面Y={pc_ground if pc_ground is None else f'{pc_ground:+.2f}'}")

    # landmarks 复选框关闭 -> 视频骨架消失，但点云仍在
    win.chk_landmarks.setChecked(False)
    win.current_frame = 30
    win.refresh_frame()
    print(f"[6] 关掉视频骨架后，点云仍显示: {win.pointcloud._last_ground_y is not None}")

    # 重置视角
    win.on_reset_3d_view()
    print(f"[7] 重置视角: OK")

win.close()
print("\n回归完成")
