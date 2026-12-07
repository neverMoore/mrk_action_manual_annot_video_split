# -*- coding: utf-8 -*-
"""
3D 点云验证：
  A. 坐标转换逻辑（纯数学，不依赖 OpenGL 渲染）
  B. 真实视频检测后喂入 PointCloudView
"""
import os
import sys
import time

# 允许无头环境创建 QApplication
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from analysis import landmarks as LM

print("=" * 64)
print("A. 坐标转换逻辑验证")
print("=" * 64)

# 构造一个"站立人形"关键点：x 居中，脚在 y=0.9，头在 y=0.1
lm = np.zeros((33, 3), dtype=np.float32)
lm[:, 0] = 0.5          # 全部 x 居中
lm[:, 1] = 0.5
lm[:, 2] = 0.0

# 髋部 y=0.5，脚 y=0.9（屏幕下方，数字更大）
lm[LM.LEFT_HIP, 1] = 0.5
lm[LM.RIGHT_HIP, 1] = 0.5
lm[LM.LEFT_HEEL, 1] = 0.9
lm[LM.RIGHT_HEEL, 1] = 0.9
lm[LM.LEFT_FOOT_INDEX, 1] = 0.92
lm[LM.RIGHT_FOOT_INDEX, 1] = 0.92
lm[LM.NOSE, 1] = 0.1

# 复刻 PointCloudView._to_display_coords 的逻辑
_SCALE = 2.0
cx = (lm[LM.LEFT_HIP, 0] + lm[LM.RIGHT_HIP, 0]) * 0.5
cy = (lm[LM.LEFT_HIP, 1] + lm[LM.RIGHT_HIP, 1]) * 0.5
X = (lm[:, 0] - cx) * _SCALE
Y = -(lm[:, 1] - cy) * _SCALE
Z = lm[:, 2] * _SCALE

print(f"髋部中心 (cx, cy) = ({cx:.2f}, {cy:.2f})")
print()
print("转换后 y 坐标（3D y 向上）：")
print(f"  鼻子  (y_screen=0.10) -> Y={Y[LM.NOSE]:+.3f}   [应为正: 头在上]")
print(f"  髋部  (y_screen=0.50) -> Y={Y[LM.LEFT_HIP]:+.3f}   [应为 0: 居中]")
print(f"  脚跟  (y_screen=0.90) -> Y={Y[LM.LEFT_HEEL]:+.3f}   [应为负: 脚在下]")
print(f"  脚尖  (y_screen=0.92) -> Y={Y[LM.LEFT_FOOT_INDEX]:+.3f}   [应最负]")

assert Y[LM.NOSE] > 0, "头部应该在上方（Y 为正）"
assert abs(Y[LM.LEFT_HIP]) < 1e-6, "髋部应为原点"
assert Y[LM.LEFT_HEEL] < 0, "脚跟应在下方（Y 为负）"
assert Y[LM.LEFT_FOOT_INDEX] < Y[LM.LEFT_HEEL], "脚尖应低于脚跟"
print("\n  => 坐标翻转正确（屏幕 y 向下 -> 3D y 向上）  [OK]")

# 地面高度 = 双脚四点最低处
ground_idx = [LM.LEFT_HEEL, LM.RIGHT_HEEL, LM.LEFT_FOOT_INDEX, LM.RIGHT_FOOT_INDEX]
ground_y = float(np.min(Y[ground_idx]))
print(f"\n  地面高度 ground_y = {ground_y:+.3f}（脚尖最低处）")
assert abs(ground_y - Y[LM.LEFT_FOOT_INDEX]) < 1e-6
print("  => 地面取四脚点最低值  [OK]")

# x 居中
print(f"\n  X 范围: {X.min():+.3f} ~ {X.max():+.3f}（全为 0，因 x 都居中）")


print("\n" + "=" * 64)
print("B. 真实视频 -> PointCloudView")
print("=" * 64)

from PyQt6.QtWidgets import QApplication

app = QApplication(sys.argv)

from gui.pointcloud_view import PointCloudView

try:
    view = PointCloudView()
    print("[B1] PointCloudView 构造: OK")
    print(f"     GLViewWidget: {view.view.__class__.__name__}")
    print(f"     grid/scatter/skeleton item 均创建: "
          f"{all(hasattr(view, a) for a in ('grid','scatter','skeleton'))}")
except Exception as e:
    print(f"[B1] 构造失败（无头环境 OpenGL 限制）: {type(e).__name__}: {e}")
    view = None

if view is not None:
    # 空数据
    view.reset_to_empty()
    print("[B2] reset_to_empty: OK")

    # 真实检测
    from gui.landmark_worker import LandmarkWorker
    VIDEO = os.path.join("dpstat", "web", "uploads", "_test_squat.mp4")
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
        print(f"[B3] 检测失败: {state['err']}")
    else:
        lms = state["lms"]
        valid = [i for i, x in enumerate(lms) if x is not None]
        print(f"[B3] 检测完成: {len(lms)} 帧, {len(valid)} 有效, {time.time()-t0:.1f}s")

        # 逐帧喂入
        for idx in valid[:3] + valid[-3:]:
            view.update_landmarks(lms[idx])
            pos = view.scatter.pos  # (33,3)
            ground = view._last_ground_y
            print(f"     帧 {idx:3d}: 散点 shape={pos.shape} "
                  f"Y范围=[{pos[:,1].min():+.2f},{pos[:,1].max():+.2f}] "
                  f"地面Y={ground:+.2f}")

        # None 帧应清空
        view.update_landmarks(None)
        print(f"[B4] None 输入后清空: {view._last_ground_y is None}")

        # 验证不同帧地面高度合理（站立/下蹲会有变化）
        grounds = []
        for idx in valid[::max(1, len(valid)//8)]:
            view.update_landmarks(lms[idx])
            grounds.append(view._last_ground_y)
        print(f"[B5] 采样地面高度: {[f'{g:+.2f}' for g in grounds]}")

print("\n验证完成")
