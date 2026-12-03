"""
健身打分器。

设计思路
--------
打分基于“规则 + 阈值”的可配置模板，输入是 kinematics.analyze_sequence()
的结果（或其提取的 features），输出结构化评分结果。

每个评分项 (ScoreItem) 有一条或多条“指标规则”：
    - 指标从 features / analysis 中取一个标量（如某关节 ROM、躯干倾角均值）
    - 设定理想区间 ideal_range=(low, high) 与容差 tolerance
    - 分数 = 100 * 落在理想区间内；超出后按容差线性衰减到 0

最终总分 = 各评分项分数按权重加权平均。

由于不同动作（深蹲 / 卧推 / 侧平举 ...）评价标准不同，这里提供：
    - ExerciseScorer: 通用打分器，接受自定义 ScoringProfile
    - DEFAULT_PROFILES: 内置若干动作模板（squat / curl / lateral_raise / generic）

注意：默认阈值是“经验先验”，实际应结合具体动作、机位、个体差异校准。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


# ==========================================================================
# 数据结构
# ==========================================================================
@dataclass
class MetricRule:
    """
    单项指标规则。

    metric_fn : Callable[[dict], float]
        从 features 字典中取出一个标量指标的函数。
    name : str
        指标名（用于报告展示）。
    ideal_range : Tuple[float, float]
        理想区间 [low, high]，落在其中得满分。
    tolerance : float
        超出理想区间的容差，超过 tolerance 后得 0 分；中间线性衰减。
    weight : float
        该指标在本评分项内的权重。
    higher_is_better / lower_is_better:
        可选的单边规则，当不关心区间而只关心方向时使用。
        若设置，优先级高于 ideal_range。
    """
    metric_fn: Callable[[dict], float]
    name: str
    ideal_range: Tuple[float, float] = (0.0, 0.0)
    tolerance: float = 1.0
    weight: float = 1.0
    higher_is_better: Optional[float] = None  # 设定为目标最低值
    lower_is_better: Optional[float] = None   # 设定为目标最高值


@dataclass
class ScoreItem:
    """一个评分项（由若干指标规则组成），如“动作幅度”“身体稳定性”。"""
    name: str
    rules: List[MetricRule] = field(default_factory=list)
    weight: float = 1.0
    description: str = ""


@dataclass
class ScoringProfile:
    """动作评分模板。"""
    name: str
    items: List[ScoreItem] = field(default_factory=list)
    description: str = ""


@dataclass
class RuleResult:
    name: str
    value: float
    score: float      # [0, 100]
    ideal: str        # 人类可读的理想说明


@dataclass
class ItemResult:
    name: str
    score: float
    weight: float
    rules: List[RuleResult] = field(default_factory=list)


@dataclass
class ScoreReport:
    total_score: float
    level: str
    items: List[ItemResult] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "total_score": self.total_score,
            "level": self.level,
            "items": [
                {
                    "name": it.name,
                    "score": it.score,
                    "weight": it.weight,
                    "rules": [
                        {"name": r.name, "value": r.value, "score": r.score, "ideal": r.ideal}
                        for r in it.rules
                    ],
                }
                for it in self.items
            ],
        }


# ==========================================================================
# 打分逻辑
# ==========================================================================
def _score_rule(rule: MetricRule, value: float) -> float:
    """把单个指标值映射到 [0, 100] 分。"""
    if value is None or not np.isfinite(value):
        return 0.0

    # 单边规则
    if rule.higher_is_better is not None:
        target = rule.higher_is_better
        if value >= target:
            return 100.0
        gap = target - value
        return float(np.clip(100.0 * (1.0 - gap / max(rule.tolerance, 1e-6)), 0.0, 100.0))

    if rule.lower_is_better is not None:
        target = rule.lower_is_better
        if value <= target:
            return 100.0
        gap = value - target
        return float(np.clip(100.0 * (1.0 - gap / max(rule.tolerance, 1e-6)), 0.0, 100.0))

    # 区间规则
    low, high = rule.ideal_range
    if low <= value <= high:
        return 100.0
    gap = (low - value) if value < low else (value - high)
    return float(np.clip(100.0 * (1.0 - gap / max(rule.tolerance, 1e-6)), 0.0, 100.0))


def _level(score: float) -> str:
    if score >= 90:
        return "优秀"
    if score >= 75:
        return "良好"
    if score >= 60:
        return "合格"
    return "待改进"


class ExerciseScorer:
    """按给定 ScoringProfile 对分析结果打分。"""

    def __init__(self, profile: ScoringProfile):
        self.profile = profile

    def score(self, features: Dict[str, object]) -> ScoreReport:
        item_results: List[ItemResult] = []
        for item in self.profile.items:
            rule_results: List[RuleResult] = []
            num, den = 0.0, 0.0
            for rule in item.rules:
                value = rule.metric_fn(features)
                s = _score_rule(rule, value)
                rule_results.append(
                    RuleResult(name=rule.name, value=float(value) if value is not None else float("nan"), score=s,
                               ideal=_ideal_text(rule))
                )
                num += s * rule.weight
                den += rule.weight
            item_score = num / den if den > 0 else 0.0
            item_results.append(ItemResult(name=item.name, score=float(item_score), weight=item.weight,
                                           rules=rule_results))

        total_num = sum(it.score * it.weight for it in item_results)
        total_den = sum(it.weight for it in item_results)
        total = total_num / total_den if total_den > 0 else 0.0
        return ScoreReport(total_score=float(total), level=_level(total), items=item_results)


def _ideal_text(rule: MetricRule) -> str:
    if rule.higher_is_better is not None:
        return f">= {rule.higher_is_better:.1f}"
    if rule.lower_is_better is not None:
        return f"<= {rule.lower_is_better:.1f}"
    low, high = rule.ideal_range
    return f"[{low:.1f}, {high:.1f}] ± {rule.tolerance:.1f}"


# ==========================================================================
# 指标取值辅助函数（从 features 字典取标量）
# ==========================================================================
def _joint_rom(joint: str) -> Callable[[dict], float]:
    def f(features: dict) -> float:
        return features.get("joint_angle_summary", {}).get(joint, {}).get("rom", float("nan"))
    return f


def _joint_mean(joint: str) -> Callable[[dict], float]:
    def f(features: dict) -> float:
        return features.get("joint_angle_summary", {}).get(joint, {}).get("mean", float("nan"))
    return f


def _torso(key: str) -> Callable[[dict], float]:
    def f(features: dict) -> float:
        return features.get("torso_inclination", {}).get(key, float("nan"))
    return f


def _symmetry(key: str) -> Callable[[dict], float]:
    def f(features: dict) -> float:
        return features.get("symmetry", {}).get(key, float("nan"))
    return f


def _activity(features: dict) -> float:
    return features.get("activity", float("nan"))


def _motion_range(features: dict) -> float:
    return features.get("motion_range", float("nan"))


# ==========================================================================
# 内置动作模板
# ==========================================================================
def _generic_profile() -> ScoringProfile:
    """通用模板：幅度 + 稳定性 + 对称性 + 活跃度。适用于未知动作。"""
    return ScoringProfile(
        name="generic",
        description="通用健身动作评估（幅度/稳定/对称/活跃）",
        items=[
            ScoreItem(
                name="动作幅度",
                weight=1.0,
                description="主要关节活动范围",
                rules=[
                    MetricRule(_joint_rom("left_knee"), "左膝活动范围", ideal_range=(60, 140), tolerance=40, weight=1),
                    MetricRule(_joint_rom("right_knee"), "右膝活动范围", ideal_range=(60, 140), tolerance=40, weight=1),
                    MetricRule(_joint_rom("left_elbow"), "左肘活动范围", ideal_range=(40, 150), tolerance=50, weight=1),
                    MetricRule(_joint_rom("right_elbow"), "右肘活动范围", ideal_range=(40, 150), tolerance=50, weight=1),
                ],
            ),
            ScoreItem(
                name="躯干稳定",
                weight=1.0,
                description="躯干是否保持稳定（倾角波动小）",
                rules=[
                    MetricRule(_torso("mean"), "躯干平均倾角", ideal_range=(0, 20), tolerance=30, weight=1),
                    MetricRule(_torso("std"), "躯干倾角波动", lower_is_better=5.0, tolerance=15, weight=1),
                ],
            ),
            ScoreItem(
                name="左右对称",
                weight=1.0,
                description="左右肢体对称性",
                rules=[
                    MetricRule(_symmetry("mean"), "平均对称度", ideal_range=(0.85, 1.0), tolerance=0.3, weight=1),
                ],
            ),
            ScoreItem(
                name="活跃度",
                weight=0.5,
                description="整体运动量",
                rules=[
                    MetricRule(_activity, "全身平均速率", ideal_range=(0.01, 0.5), tolerance=0.5, weight=1),
                ],
            ),
        ],
    )


def _squat_profile() -> ScoringProfile:
    """深蹲模板：膝盖屈伸幅度、下蹲深度、躯干前倾、对称性。"""
    return ScoringProfile(
        name="squat",
        description="深蹲动作评估",
        items=[
            ScoreItem(
                name="下蹲幅度",
                weight=1.5,
                description="膝关节屈曲范围（越大越深）",
                rules=[
                    MetricRule(_joint_rom("left_knee"), "左膝屈伸范围", ideal_range=(70, 150), tolerance=40, weight=1),
                    MetricRule(_joint_rom("right_knee"), "右膝屈伸范围", ideal_range=(70, 150), tolerance=40, weight=1),
                ],
            ),
            ScoreItem(
                name="躯干控制",
                weight=1.0,
                description="下蹲时躯干前倾控制",
                rules=[
                    MetricRule(_torso("max"), "最大躯干倾角", ideal_range=(10, 45), tolerance=30, weight=1),
                    MetricRule(_torso("std"), "躯干倾角波动", lower_is_better=8.0, tolerance=20, weight=1),
                ],
            ),
            ScoreItem(
                name="左右对称",
                weight=1.0,
                rules=[
                    MetricRule(_symmetry("mean"), "膝/髋对称度", ideal_range=(0.85, 1.0), tolerance=0.3, weight=1),
                ],
            ),
        ],
    )


def _curl_profile() -> ScoringProfile:
    """屈臂/二头弯举模板：肘关节屈伸幅度、上臂稳定性、对称性。"""
    return ScoringProfile(
        name="curl",
        description="屈臂/弯举类动作评估",
        items=[
            ScoreItem(
                name="屈臂幅度",
                weight=1.5,
                rules=[
                    MetricRule(_joint_rom("left_elbow"), "左肘屈伸范围", ideal_range=(60, 150), tolerance=40, weight=1),
                    MetricRule(_joint_rom("right_elbow"), "右肘屈伸范围", ideal_range=(60, 150), tolerance=40, weight=1),
                    MetricRule(_joint_mean("left_elbow"), "左肘最小屈曲", lower_is_better=700.0, tolerance=90, weight=0.5),
                ],
            ),
            ScoreItem(
                name="左右对称",
                weight=1.0,
                rules=[
                    MetricRule(_symmetry("mean"), "双肘对称度", ideal_range=(0.85, 1.0), tolerance=0.3, weight=1),
                ],
            ),
            ScoreItem(
                name="躯干稳定",
                weight=0.8,
                rules=[
                    MetricRule(_torso("std"), "躯干倾角波动", lower_is_better=5.0, tolerance=15, weight=1),
                ],
            ),
        ],
    )


def _lateral_raise_profile() -> ScoringProfile:
    """侧平举模板：肩关节外展幅度、躯干稳定、双肩对称、动作平滑。"""
    return ScoringProfile(
        name="lateral_raise",
        description="侧平举动作评估",
        items=[
            ScoreItem(
                name="抬臂幅度",
                weight=1.5,
                rules=[
                    MetricRule(_joint_rom("left_shoulder"), "左肩外展范围", ideal_range=(60, 130), tolerance=40, weight=1),
                    MetricRule(_joint_rom("right_shoulder"), "右肩外展范围", ideal_range=(60, 130), tolerance=40, weight=1),
                ],
            ),
            ScoreItem(
                name="左右对称",
                weight=1.2,
                rules=[
                    MetricRule(_symmetry("mean"), "双肩对称度", ideal_range=(0.85, 1.0), tolerance=0.3, weight=1),
                ],
            ),
            ScoreItem(
                name="躯干稳定",
                weight=1.0,
                rules=[
                    MetricRule(_torso("std"), "躯干倾角波动", lower_is_better=5.0, tolerance=15, weight=1),
                ],
            ),
        ],
    )


# 名字 -> 生成模板的函数
_PROFILE_BUILDERS: Dict[str, Callable[[], ScoringProfile]] = {
    "generic": _generic_profile,
    "squat": _squat_profile,
    "curl": _curl_profile,
    "lateral_raise": _lateral_raise_profile,
}

DEFAULT_PROFILES = list(_PROFILE_BUILDERS.keys())


def get_profile(name: str = "generic") -> ScoringProfile:
    """按名称获取内置评分模板。"""
    if name not in _PROFILE_BUILDERS:
        raise KeyError(f"未知模板: {name}, 可选: {DEFAULT_PROFILES}")
    return _PROFILE_BUILDERS[name]()


def score_features(features: Dict[str, object], profile: str = "generic") -> ScoreReport:
    """便捷函数：直接用模板名对 features 打分。"""
    return ExerciseScorer(get_profile(profile)).score(features)
