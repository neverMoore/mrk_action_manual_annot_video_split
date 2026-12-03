"""
analysis —— 基于 MediaPipe Pose 关键点的健身动作分析包。

主要入口
--------
    from analysis.kinematics import analyze_sequence
    from analysis.features import extract_features
    from analysis.scoring import score_features, ExerciseScorer, get_profile

典型用法
--------
    from estimating import estimate_landmarks
    from analysis.kinematics import analyze_sequence
    from analysis.features import extract_features
    from analysis.scoring import score_features

    seq = estimate_landmarks("squat.mp4")          # List[Optional[np.ndarray]]
    analysis = analyze_sequence(seq, fps=30)
    features = extract_features(analysis)
    report = score_features(features, profile="squat")
    print(report.total_score, report.level)
"""

from . import landmarks
from .kinematics import (
    analyze_sequence,
    angle_between,
    joint_angle_series,
    all_joint_angles,
    landmark_velocity,
    landmark_speed,
    landmark_acceleration,
    joint_angular_velocity,
    joint_angular_acceleration,
    torso_inclination,
    torso_rotation,
    symmetry_score,
    to_array,
    valid_mask,
    fill_missing,
    smooth,
)
from .features import (
    extract_features,
    summarize_joint_angles,
    summarize_speeds,
    rep_count_from_angle,
    joint_rom,
)
from .scoring import (
    ExerciseScorer,
    ScoringProfile,
    ScoreItem,
    MetricRule,
    ScoreReport,
    get_profile,
    score_features,
    DEFAULT_PROFILES,
)

__all__ = [
    "landmarks",
    "analyze_sequence",
    "angle_between",
    "joint_angle_series",
    "all_joint_angles",
    "landmark_velocity",
    "landmark_speed",
    "landmark_acceleration",
    "joint_angular_velocity",
    "joint_angular_acceleration",
    "torso_inclination",
    "torso_rotation",
    "symmetry_score",
    "to_array",
    "valid_mask",
    "fill_missing",
    "smooth",
    "extract_features",
    "summarize_joint_angles",
    "summarize_speeds",
    "rep_count_from_angle",
    "joint_rom",
    "ExerciseScorer",
    "ScoringProfile",
    "ScoreItem",
    "MetricRule",
    "ScoreReport",
    "get_profile",
    "score_features",
    "DEFAULT_PROFILES",
]
