"""
演示：从 estimating.estimate_landmarks 的 landmark 结果出发，做运动学分析并打分。

可运行场景：
    python -m analysis.demo video  path/to/video.mp4  squat
    python -m analysis.demo image  path/to/image.jpg
    python -m analysis.demo synth                          # 用合成数据自测（无需视频）

默认使用 synth 模式，方便没有视频时验证整条链路。
"""

from __future__ import annotations

import os
import sys

import numpy as np

# 允许以 `python analysis/demo.py` 直接运行（把项目根加入 sys.path）
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from analysis import landmarks as lm  # noqa: E402
from analysis.kinematics import analyze_sequence  # noqa: E402
from analysis.features import extract_features, rep_count_from_angle  # noqa: E402
from analysis.scoring import score_features, DEFAULT_PROFILES  # noqa: E402


# --------------------------------------------------------------------------
# 合成数据：模拟“深蹲”——膝盖角度随周期在 170°(站立) 与 80°(深蹲) 之间变化
# --------------------------------------------------------------------------
def make_synthetic_squat(num_frames: int = 120, fps: float = 30.0) -> list:
    """
    模拟“深蹲”：站立时腿部接近伸直（膝角 ~170°），深蹲时膝角 ~85°。
    通过“髋下降 + 膝盖前移”构造屈膝角（让 髋-膝-踝 三点不再共线）。
    """
    seq = []
    for t in range(num_frames):
        phase = (t % 60) / 60.0                       # 每 2 秒一个周期
        depth = (1 - np.cos(2 * np.pi * phase)) / 2.0  # 0(站直) .. 1(深蹲)

        hip_y = 0.55 + 0.18 * depth        # 髋部下降
        knee_x_off = 0.07 * depth          # 膝盖前移（x 方向偏移）
        knee_y = 0.72 + 0.06 * depth
        ankle_y = 0.95

        shoulder_y = 0.28 + 0.10 * depth   # 下蹲时躯干略前倾

        frame = np.zeros((lm.NUM_LANDMARKS, 3), dtype=np.float32)

        # 躯干
        frame[lm.LEFT_SHOULDER] = [0.42, shoulder_y, 0]
        frame[lm.RIGHT_SHOULDER] = [0.58, shoulder_y, 0]

        # 髋
        frame[lm.LEFT_HIP] = [0.45, hip_y, 0]
        frame[lm.RIGHT_HIP] = [0.55, hip_y, 0]

        # 膝（前移，制造屈膝角）
        frame[lm.LEFT_KNEE] = [0.45 + knee_x_off, knee_y, 0]
        frame[lm.RIGHT_KNEE] = [0.55 + knee_x_off, knee_y, 0]

        # 踝 / 脚（固定）
        frame[lm.LEFT_ANKLE] = [0.45, ankle_y, 0]
        frame[lm.RIGHT_ANKLE] = [0.55, ankle_y, 0]
        frame[lm.LEFT_FOOT_INDEX] = [0.45, 0.99, 0]
        frame[lm.RIGHT_FOOT_INDEX] = [0.55, 0.99, 0]

        # 手臂（自然下垂，随手一起小幅下移）
        arm_dy = 0.10 * depth
        frame[lm.LEFT_ELBOW] = [0.38, 0.45 + arm_dy, 0]
        frame[lm.RIGHT_ELBOW] = [0.62, 0.45 + arm_dy, 0]
        frame[lm.LEFT_WRIST] = [0.37, 0.60 + arm_dy, 0]
        frame[lm.RIGHT_WRIST] = [0.63, 0.60 + arm_dy, 0]
        frame[lm.LEFT_INDEX] = [0.37, 0.63 + arm_dy, 0]
        frame[lm.RIGHT_INDEX] = [0.63, 0.63 + arm_dy, 0]

        seq.append(frame)
    return seq


def run_analysis(seq, fps: float, profile: str = "generic") -> None:
    analysis = analyze_sequence(seq, fps=fps)
    features = extract_features(analysis)

    print(f"帧数: {analysis['num_frames']}, fps: {analysis['fps']}")
    print(f"有效帧: {int(np.sum(analysis['valid_mask']))}")

    print("\n== 关节角度摘要 (度) ==")
    for name, s in features["joint_angle_summary"].items():
        if np.isfinite(s["mean"]):
            print(f"  {lm.JOINT_NAMES_CN.get(name, name):<6}: "
                  f"mean={s['mean']:6.1f} max={s['max']:6.1f} min={s['min']:6.1f} rom={s['rom']:6.1f}")

    # 动作计数示例（左右膝取均值）
    # 注意：本包的关节角是“关节内角”，站直时接近 180°，蹲到底时变小（~100°）。
    # 因此深蹲计数用 低阈值=下蹲到位的角度、高阈值=站直的角度。
    knee_angle = (analysis["angles"]["left_knee"] + analysis["angles"]["right_knee"]) / 2.0
    reps = rep_count_from_angle(knee_angle, low_threshold=120, high_threshold=170)
    print(f"\n检测到深蹲次数 (膝角): {reps}")

    print(f"\n躯干倾角 mean={features['torso_inclination']['mean']:.1f}°, "
          f"对称度 mean={features['symmetry']['mean']:.2f}")

    try:
        report = score_features(features, profile=profile)
    except KeyError:
        print(f"未知评分模板 {profile}, 可选: {DEFAULT_PROFILES}")
        return

    print(f"\n== 评分 (模板: {profile}) ==")
    print(f"总分: {report.total_score:.1f} ({report.level})")
    for item in report.items:
        print(f"  [{item.name}] {item.score:5.1f}  (权重 {item.weight})")
        for r in item.rules:
            print(f"      - {r.name}: {r.value:.2f} -> {r.score:.0f}  理想 {r.ideal}")


def main(argv: list) -> None:
    mode = argv[1] if len(argv) > 1 else "synth"

    if mode == "synth":
        seq = make_synthetic_squat()
        run_analysis(seq, fps=30.0, profile="squat")
        return

    if mode in ("video", "image"):
        if len(argv) < 3:
            print(f"用法: python -m analysis.demo {mode} <path> [profile]")
            return
        path = argv[2]
        profile = argv[3] if len(argv) > 3 else ("squat" if mode == "video" else "generic")

        from landmarks.estimating import estimate_landmarks
        import cv2

        if mode == "image":
            img = cv2.imread(path)
            seq = estimate_landmarks(img, draw=False)
            fps = 1.0
        else:
            seq = estimate_landmarks(path, draw=False)
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.release()

        run_analysis(seq, fps=fps, profile=profile)
        return

    print(f"未知模式: {mode}\n可用: synth | video <path> [profile] | image <path>")


if __name__ == "__main__":
    main(sys.argv)
