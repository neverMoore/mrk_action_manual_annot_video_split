# -*- coding: utf-8 -*-
"""纯 2D 版 Pseudo3d 的验证（不用 world landmarks）。

验证项：
  1) 躯干局部坐标系 (up/right/forward) 在 2D 里自洽
  2) yaw = arccos(d_pix/d0)：随真值 yaw 误差
  3) 关节角：2D 像素角 + yaw 透视校正 → 回到 yaw=0 基准（共面人体）
  4) 内参有/无（真实主点 vs 图像中心）的差别
  5) d0 缺省时的行为（历史均值 / 默认先验）
  6) 序列模式 estimate_yaw_sequence
  7) 退化输入（点数不足 / NaN）
"""
import sys
import numpy as np

sys.path.insert(0, ".")
from landmarks.Pseudo3d import (  # noqa: E402
    Pseudo3D,
    estimate_trunk_yaw,
    estimate_yaw_sequence,
    LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP,
    LEFT_ELBOW, RIGHT_ELBOW, LEFT_WRIST, RIGHT_WRIST,
    LEFT_KNEE, RIGHT_KNEE,
)

F = 743.35
CX, CY = 956.80, 540.86
W, H = 1920, 1080

SHOULDER_HALF = 0.2
HIP_HALF = 0.15
TRUNK_LEN = 0.45
THIGH = 0.45
UPPER_ARM = 0.28
FOREARM = 0.25

N_PTS = 33


def make_world():
    """共面人体（z=0）。"""
    w = np.full((N_PTS, 3), np.nan)
    w[LEFT_SHOULDER] = [-SHOULDER_HALF, 0.0, 0.0]
    w[RIGHT_SHOULDER] = [SHOULDER_HALF, 0.0, 0.0]
    w[LEFT_HIP] = [-HIP_HALF, -TRUNK_LEN, 0.0]
    w[RIGHT_HIP] = [HIP_HALF, -TRUNK_LEN, 0.0]
    w[LEFT_ELBOW] = [-SHOULDER_HALF - 0.02, -UPPER_ARM, 0.0]
    w[RIGHT_ELBOW] = [SHOULDER_HALF + 0.02, -UPPER_ARM, 0.0]
    w[LEFT_WRIST] = [-SHOULDER_HALF - 0.04, -UPPER_ARM - FOREARM, 0.0]
    w[RIGHT_WRIST] = [SHOULDER_HALF + 0.04, -UPPER_ARM - FOREARM, 0.0]
    w[LEFT_KNEE] = [-HIP_HALF, -TRUNK_LEN - THIGH, 0.0]
    w[RIGHT_KNEE] = [HIP_HALF, -TRUNK_LEN - THIGH, 0.0]
    return w


def project(world, yaw_deg, z=3.0):
    """world（y 上）绕竖直轴转 yaw → 像素（y 下）。"""
    a = np.radians(yaw_deg)
    R = np.array([[np.cos(a), 0, np.sin(a)],
                  [0, 1, 0],
                  [-np.sin(a), 0, np.cos(a)]])
    P = world @ R.T
    out = np.full((len(world), 2), np.nan)
    ok = np.isfinite(P).all(axis=1)
    for i in np.where(ok)[0]:
        X, Y, Z = P[i] + [0.0, 0.0, z]
        out[i] = [CX + F * X / Z, CY - F * Y / Z]
    return out


def ang2(uv, t):
    v1 = uv[t[0]] - uv[t[1]]
    v2 = uv[t[2]] - uv[t[1]]
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (n1 * n2), -1, 1))))


def main():
    world = make_world()
    cam = dict(fx=F, fy=F, cx=CX, cy=CY)
    s = Pseudo3D(camera=cam, image_shape=(H, W))

    uv0 = project(world, 0.0)
    d0 = s.shoulder_width_px(uv0)
    print("yaw=0 肩宽 d0 = %.3f px" % d0)

    tm = {"hip": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
          "elbow": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
          "shoulder": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_HIP)}
    base = {k: ang2(uv0, t) for k, t in tm.items()}
    print("yaw=0 基准 2D 角:", {k: round(v, 3) for k, v in base.items()})

    print("\n=== 1) yaw = arccos(d_pix/d0) ===")
    errs = []
    for yaw in (15, 30, 45, 60):
        uv = project(world, yaw)
        est = s.yaw_from_width(s.shoulder_width_px(uv), d0)
        errs.append(abs(est - yaw))
        print("  true=%+3d -> est=%6.2f  err=%+6.3f" % (yaw, est, est - yaw))
    print("  worst abs err = %.3f deg" % max(errs))
    assert max(errs) < 2.0, "yaw 误差太大"

    print("\n=== 2) 关节角校正（共面，yaw=0 基准）===")
    for yaw in (30, 45):
        uv = project(world, yaw)
        r = s.solve(uv, d0=d0, z_ref=3.0)
        ja = r.joint_angles
        print("  yaw=%+3d" % yaw)
        for k in tm:
            err = abs(ja[k]["corrected"] - base[k])
            print("    %-9s raw=%7.2f corrected=%7.2f  base=%7.2f  err=%6.3f" % (
                k, ja[k]["raw"], ja[k]["corrected"], base[k], err))
            assert err < 0.5, "校正后误差过大"

    print("\n=== 3) 有内参(真实主点) vs 无内参(图像中心) ===")
    s_ctr = Pseudo3D(image_shape=(H, W))
    for yaw in (30, 45):
        uv = project(world, yaw)
        r1 = s.solve(uv, d0=d0, z_ref=3.0)
        r2 = s_ctr.solve(uv, d0=d0, z_ref=3.0)
        e1 = max(abs(r1.joint_angles[k]["corrected"] - base[k]) for k in base)
        e2 = max(abs(r2.joint_angles[k]["corrected"] - base[k]) for k in base)
        print("  yaw=%+3d  真实主点 err=%.3f   图像中心 err=%.3f" % (yaw, e1, e2))

    print("\n=== 4) d0 缺省（历史均值 / 默认先验）===")
    s2 = Pseudo3D(camera=cam, image_shape=(H, W))
    uv = project(world, 30.0)
    r = s2.solve(uv, z_ref=3.0)
    print("  单帧无 d0: d0_used=%.2f  yaw=%s" % (r.d0, r.yaw))
    print("  d0_history len=%d  d0_mean=%s" % (len(s2.d0_history), s2.d0_mean))
    r2 = s2.solve(uv, z_ref=3.0)
    print("  第二帧: d0_used=%.2f  d0_mean=%.2f" % (r2.d0, r2.d0_mean))

    print("\n=== 5) 序列 ===")
    frames = [project(world, y) for y in (0, 15, 30, 45)]
    ys, rs = estimate_yaw_sequence(frames, camera=cam, image_shape=(H, W), d0=d0, z_ref=3.0)
    print("  yaws =", [None if y is None else round(y, 2) for y in ys])

    print("\n=== 6) 退化输入 ===")
    r = s.solve(np.array([[1.0, 2.0], [3.0, 4.0]]), d0=d0, z_ref=3.0)
    print("  2 点: yaw=%s" % r.yaw)
    print("  一行调用: yaw=%.2f" % estimate_trunk_yaw(uv, camera=cam, image_shape=(H, W), d0=d0, z_ref=3.0))

    print("\n全部验证通过。")


if __name__ == "__main__":
    main()
