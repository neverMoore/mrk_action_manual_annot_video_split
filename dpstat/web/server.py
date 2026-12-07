"""
dpstat 可视化 Web 服务（仅依赖 Python 标准库 + 项目已有依赖）。

功能
----
- 静态文件服务：提供 index.html / app.js / style.css
- POST /api/analyze  上传视频 -> 用 estimating.estimate_landmarks 分析 ->
                     返回完整运动学 JSON（供前端实时画曲线）
- GET  /api/health   健康检查

启动
----
    python -m dpstat.web.server
    python -m dpstat.web.server --port 8000 --host 127.0.0.1

然后浏览器打开 http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional
from urllib.parse import unquote, urlparse

import numpy as np

# 允许以脚本方式直接运行
_WEB_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_WEB_DIR))          # 项目根
_LANDMARKS_DIR = os.path.join(_ROOT, "landmarks")           # estimating.py 所在目录

for _p in (_ROOT, _LANDMARKS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}

_UPLOAD_DIR = os.path.join(_WEB_DIR, "uploads")
_MAX_UPLOAD_BYTES = 512 * 1024 * 1024  # 512MB

# 分析任务表：task_id -> {"status", "progress", "result", "error"}
_TASKS: Dict[str, dict] = {}
_TASKS_LOCK = threading.Lock()


# --------------------------------------------------------------------------
# 分析核心：把 landmark 序列转成前端可用的 JSON
# --------------------------------------------------------------------------
def _to_python_number(x) -> Optional[float]:
    """numpy 标量 -> 原生 float；NaN/Inf 转 None（JSON 不支持 NaN）。"""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(v):
        return None
    return v


def _series(values: np.ndarray) -> List[Optional[float]]:
    """1D 序列 -> Python list，NaN 变 None。"""
    return [_to_python_number(v) for v in np.asarray(values, dtype=float).ravel()]


# --------------------------------------------------------------------------
# 动作规范性反馈：把打分报告翻译成「是否标准 + 原因 + 建议」
# --------------------------------------------------------------------------
# 每条规则名 -> 问题描述 / 改进建议。未命中的规则走通用话术。
_RULE_TIPS: Dict[str, Dict[str, str]] = {
    # ---- 膝盖：generic 模板叫「活动范围」，squat 模板叫「屈伸范围」 ----
    "左膝屈伸范围": {
        "low": "左膝屈伸幅度不足，下蹲可能偏浅",
        "high": "左膝屈伸幅度超出常见范围，注意控制动作幅度与关节安全",
        "tip_low": "尝试让膝盖充分屈曲，下蹲到最低点时大腿接近与地面平行",
        "tip_high": "控制下蹲深度与站起幅度，避免过度伸展；若为动作识别误差请确认机位",
    },
    "左膝活动范围": {
        "low": "左膝活动范围明显偏小，动作幅度不足",
        "high": "左膝活动范围异常偏大，注意控制幅度",
        "tip_low": "加大膝关节屈伸幅度，完整完成动作行程",
        "tip_high": "控制膝关节幅度，避免过度伸展；若为识别误差请确认机位",
    },
    "右膝屈伸范围": {
        "low": "右膝屈伸幅度不足，下蹲可能偏浅",
        "high": "右膝屈伸幅度超出常见范围，注意控制动作幅度与关节安全",
        "tip_low": "尝试让膝盖充分屈曲，下蹲到最低点时大腿接近与地面平行",
        "tip_high": "控制下蹲深度与站起幅度，避免过度伸展；若为动作识别误差请确认机位",
    },
    "右膝活动范围": {
        "low": "右膝活动范围明显偏小，动作幅度不足",
        "high": "右膝活动范围异常偏大，注意控制幅度",
        "tip_low": "加大膝关节屈伸幅度，完整完成动作行程",
        "tip_high": "控制膝关节幅度，避免过度伸展；若为识别误差请确认机位",
    },
    # ---- 肘部 ----
    "左肘屈伸范围": {
        "low": "左臂动作幅度不足，可能未充分伸展或收缩",
        "high": "左肘活动幅度超出常见范围，注意控制幅度",
        "tip_low": "完整完成伸臂与屈臂的全过程，不要省略行程",
        "tip_high": "控制伸臂终点，避免肘关节过度伸展锁死",
    },
    "左肘活动范围": {
        "low": "左臂活动范围明显偏小，动作幅度不足",
        "high": "左肘活动范围异常偏大，注意控制幅度",
        "tip_low": "加大肘关节屈伸幅度，完整完成伸臂与屈臂行程",
        "tip_high": "控制伸臂终点，避免肘关节过度伸展锁死",
    },
    "右肘屈伸范围": {
        "low": "右臂动作幅度不足，可能未充分伸展或收缩",
        "high": "右肘活动幅度超出常见范围，注意控制幅度",
        "tip_low": "完整完成伸臂与屈臂的全过程，不要省略行程",
        "tip_high": "控制伸臂终点，避免肘关节过度伸展锁死",
    },
    "右肘活动范围": {
        "low": "右臂活动范围明显偏小，动作幅度不足",
        "high": "右肘活动范围异常偏大，注意控制幅度",
        "tip_low": "加大肘关节屈伸幅度，完整完成伸臂与屈臂行程",
        "tip_high": "控制伸臂终点，避免肘关节过度伸展锁死",
    },
    "左肩外展范围": {
        "low": "左肩抬臂幅度不足，可能未抬到位",
        "high": "左肩抬臂幅度超出常见范围，注意不要耸肩",
        "tip_low": "抬臂至大致与地面平行的高度，避免前后甩动借力",
        "tip_high": "控制抬臂高度，超过肩线过多易耸肩代偿，若为识别误差请确认机位",
    },
    "右肩外展范围": {
        "low": "右肩抬臂幅度不足，可能未抬到位",
        "high": "右肩抬臂幅度超出常见范围，注意不要耸肩",
        "tip_low": "抬臂至大致与地面平行的高度，避免前后甩动借力",
        "tip_high": "控制抬臂高度，超过肩线过多易耸肩代偿，若为识别误差请确认机位",
    },
    "左肘最小屈曲": {
        "low": "左臂收缩不充分，前臂未抬到位",
        "high": "左肘收缩角度异常，注意动作轨迹",
        "tip_low": "顶点时前臂尽量靠近上臂，充分收缩二头肌",
        "tip_high": "控制动作轨迹，避免肘部过度内收或角度异常",
    },
    "最大躯干倾角": {
        "low": "躯干几乎未前倾，动作可能过于僵硬或识别有误",
        "high": "躯干前倾过大，可能存在弯腰代偿",
        "tip_low": "允许髋部适度后坐，保持自然的前倾角度，避免全程僵直",
        "tip_high": "下蹲时保持核心收紧、背部中立，躯干适度前倾但不过度弓背",
    },
    "躯干平均倾角": {
        "low": "躯干基本直立，注意保持自然的动作姿态",
        "high": "整体躯干前倾偏多，建议加强核心控制",
        "tip_low": "保持自然站姿，动作中允许髋部适度参与",
        "tip_high": "保持躯干与地面接近垂直，避免全程含胸前倾",
    },
    "躯干倾角波动": {
        "low": "躯干稳定性尚可",
        "high": "躯干前后晃动明显，核心稳定性不足",
        "tip_high": "收紧腹部与臀部，减少身体前后摆动，必要时降低动作速度",
    },
    "平均对称度": {
        "low": "左右两侧动作不对称，可能存在重心偏移或单侧代偿",
        "high": "左右对称性尚可",
        "tip_low": "面对镜子练习，注意两侧肢体同步发力，可先降低负荷或单侧补强",
    },
    "膝/髋对称度": {
        "low": "两膝/两髋动作不对称，常见于重心偏向一侧",
        "high": "膝髋对称性尚可",
        "tip_low": "保持双脚对称站位，重心居中，蹲起时两膝同步",
    },
    "双肘对称度": {
        "low": "两臂动作不对称，一侧发力或幅度明显不同",
        "high": "双臂对称性尚可",
        "tip_low": "使用相同负重与幅度，慢速控制动作，观察较弱一侧",
    },
    "双肩对称度": {
        "low": "双肩抬举不对称，可能出现高低肩",
        "high": "双肩对称性尚可",
        "tip_low": "两侧同步抬臂，避免一侧先起或耸肩代偿",
    },
    "全身平均速率": {
        "low": "整体动作幅度/速度偏小，可能未充分活动",
        "high": "整体动作速度偏快，容易借力",
        "tip_low": "加大动作幅度，保证有效的活动量",
        "tip_high": "控制节奏，避免快速甩动借力，离心阶段放慢",
    },
}

# 评分项未达标的兜底描述
_ITEM_TIPS: Dict[str, Dict[str, str]] = {
    "动作幅度": {"low": "动作幅度偏小", "tip": "加大主要关节的活动范围，完整完成动作行程"},
    "下蹲幅度": {"low": "下蹲深度不足", "tip": "适当增加下蹲深度，注意膝盖与脚趾方向一致"},
    "屈臂幅度": {"low": "屈臂幅度不足", "tip": "扩大肘关节屈伸行程，顶点充分收缩"},
    "抬臂幅度": {"low": "抬臂幅度不足", "tip": "抬臂至与地面接近平行，控制离心过程"},
    "躯干稳定": {"low": "躯干稳定性不足", "tip": "加强核心收紧，减少身体晃动"},
    "躯干控制": {"low": "躯干控制不佳", "tip": "保持背部中立，控制前倾角度"},
    "左右对称": {"low": "左右动作不对称", "tip": "注意两侧同步发力，可先降低负荷或单侧补强"},
    "活跃度": {"low": "整体活跃度偏低", "tip": "加大动作幅度与节奏，保证有效运动量"},
}


def _rule_tip(name: str, value: float, ideal_text: str, score: float) -> Dict[str, str]:
    """
    根据规则名与偏离方向返回 {problem, tip}。

    方向判定：
        ideal 形如 ">= x" -> 只可能偏低 (low)
        ideal 形如 "<= x" -> 只可能偏高 (high)
        ideal 形如 "[low, high] ± tol" -> 比较 value 与区间端点判断方向

    tip 也按方向区分（tip 键：tip_low / tip_high），未细分时回退到 tip。
    """
    spec = _RULE_TIPS.get(name)
    if spec is None:
        # 按关键词推断类别，给出更贴切的兜底文案
        if any(k in name for k in ("范围", "幅度", "ROM")):
            return {
                "problem": f"{name}未达理想区间",
                "tip": "加大该关节的活动幅度，完整完成动作行程，不要省略起止位置",
            }
        if any(k in name for k in ("波动", "稳定")):
            return {
                "problem": f"{name}未达理想区间，动作不够稳定",
                "tip": "收紧核心、放慢动作速度，减少身体晃动",
            }
        if "对称" in name:
            return {
                "problem": f"{name}未达理想区间，左右用力不均",
                "tip": "注意两侧同步发力，可降低负荷或单侧补强",
            }
        if any(k in name for k in ("倾角", "倾")):
            return {
                "problem": f"{name}未达理想区间",
                "tip": "保持背部中立、核心收紧，控制躯干角度",
            }
        if any(k in name for k in ("速率", "速度")):
            return {
                "problem": f"{name}未达理想区间，动作节奏不合适",
                "tip": "调整动作节奏，幅度到位并控制离心速度",
            }
        return {
            "problem": f"{name}未达理想区间",
            "tip": "关注该指标，结合上方曲线调整动作",
        }

        direction = "high"
    if ideal_text.startswith(">="):
        direction = "low"           # 要求 >= x，达不到就是偏低
    elif ideal_text.startswith("<="):
        direction = "high"          # 要求 <= x，超出就是偏高
    elif ideal_text.startswith("[") and np.isfinite(value):
        try:
            low = float(ideal_text[1:].split(",")[0])
            direction = "low" if value < low else "high"
        except (ValueError, IndexError):
            direction = "high"

    problem = spec.get(direction) or spec.get("low") or f"{name}未达标"
    tip = spec.get(f"tip_{direction}") or spec.get("tip", "")
    return {"problem": problem, "tip": tip}


_LEVEL_STANDARD = {
    "优秀": (True, "动作标准"),
    "良好": (True, "动作基本标准"),
    "合格": (True, "动作基本标准，仍有提升空间"),
    "待改进": (False, "动作不够标准"),
}


def build_feedback(score_report, features: Optional[Dict[str, object]] = None) -> dict:
    """
    把 ScoreReport 翻译成给用户看的结构化反馈。

    返回结构
    --------
    {
      "is_standard": bool,            整体是否标准（总分 >= 60）
      "verdict": str,                 "动作标准" / "动作不够标准" ...
      "total_score": float,
      "level": str,
      "summary": str,                 一句话总结
      "issues": [                    问题列表（得分 < 75 的规则）
        {"area": 评分项, "rule": 规则名, "problem": ..., "tip": ...,
         "score": float, "value": float, "ideal": str, "severity": "high"|"medium"}
      ],
      "passed": [                    达标项（得分 >= 85）
        {"area": 评分项, "rule": 规则名, "score": float, "value": float}
      ],
      "items": [                     每个评分项的汇总
        {"name": ..., "score": ..., "level": ...}
      ]
    }
    """
    if score_report is None:
        return {
            "is_standard": False,
            "verdict": "无法评估",
            "total_score": 0.0,
            "level": "无法评估",
            "summary": "未检测到有效的人体动作，无法给出规范性评估。",
            "issues": [],
            "passed": [],
            "items": [],
        }

    total = float(score_report.total_score)
    is_std, verdict = _LEVEL_STANDARD.get(score_report.level, (total >= 60, "动作评估完成"))

    issues: List[dict] = []
    passed: List[dict] = []
    items_payload: List[dict] = []

    for item in score_report.items:
        items_payload.append({
            "name": item.name,
            "score": round(float(item.score), 1),
            "level": _level_of(item.score),
        })

        item_tip = _ITEM_TIPS.get(item.name, {})

        for rule in item.rules:
            v = float(rule.value) if rule.value is not None else float("nan")
            s = float(rule.score)

            if s < 75:
                info = _rule_tip(rule.name, v, rule.ideal, s)
                issues.append({
                    "area": item.name,
                    "rule": rule.name,
                    "problem": info["problem"],
                    "tip": info["tip"] or item_tip.get("tip", ""),
                    "score": round(s, 1),
                    "value": _to_python_number(v),
                    "ideal": rule.ideal,
                    "severity": "high" if s < 50 else "medium",
                })
            elif s >= 85:
                passed.append({
                    "area": item.name,
                    "rule": rule.name,
                    "score": round(s, 1),
                    "value": _to_python_number(v),
                })

    # 按严重程度排序：先 high，再按分数升序
    issues.sort(key=lambda x: (0 if x["severity"] == "high" else 1, x["score"]))

    # 一句话总结
    if not issues:
        summary = "各评分项均表现良好，动作规范，请保持。"
    else:
        worst = issues[0]
        more = f"（另有 {len(issues) - 1} 处需注意）" if len(issues) > 1 else ""
        summary = f"主要问题：{worst['problem']}{more}。"

    return {
        "is_standard": bool(is_std),
        "verdict": verdict,
        "total_score": round(total, 1),
        "level": score_report.level,
        "summary": summary,
        "issues": issues,
        "passed": passed,
        "items": items_payload,
    }


def _level_of(score: float) -> str:
    if score >= 90:
        return "优秀"
    if score >= 75:
        return "良好"
    if score >= 60:
        return "合格"
    return "待改进"


def analyze_video_to_json(video_path: str, profile: str = "generic",
                          smooth_window: int = 5,
                          progress_cb=None) -> dict:
    """
    分析视频并返回完整结果字典。

    返回结构
    --------
    {
      "fps": float,
      "num_frames": int,
      "duration": float,
      "valid_frames": int,
      "t": [float, ...],                         时间轴（秒）
      "landmarks": {name: {"x": [...], "y": [...]}}   每个关键点的归一化坐标
      "angles": {joint: [...]},
      "angular_velocity": {joint: [...]},
      "angular_acceleration": {joint: [...]},
      "torso_inclination": [...],
      "torso_rotation": [...],
      "symmetry": [...],
      "landmark_names": [str, ...],
      "joint_names": [str, ...],
      "joint_names_cn": {joint: str},
      "landmark_names_cn": {name: str},
      "score": {...} 或 None
    }
    """
    import cv2

    from analysis import landmarks as lm
    from analysis.kinematics import analyze_sequence
    from analysis.features import extract_features
    from analysis.scoring import DEFAULT_PROFILES, score_features
    from estimating import estimate_landmarks

    if progress_cb:
        progress_cb(5, "读取视频信息")

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if not fps or fps <= 0:
        fps = 30.0

    if progress_cb:
        progress_cb(10, "检测关键点（耗时较长，请稍候）")

    seq = estimate_landmarks(video_path, draw=False)

    if progress_cb:
        progress_cb(75, "计算运动学指标")

    analysis = analyze_sequence(seq, fps=fps, smooth_window=smooth_window)

    T = int(analysis["num_frames"])
    t = (np.arange(T, dtype=float) / max(fps, 1e-6)).tolist()

    if progress_cb:
        progress_cb(85, "整理数据")

    # 关键点坐标：用插值后的数据，让前端曲线连续
    from analysis.kinematics import fill_missing, to_array, valid_mask

    raw = to_array(seq)
    valid = valid_mask(raw)
    filled = fill_missing(raw)

    landmarks_payload: Dict[str, dict] = {}
    for i in range(lm.NUM_LANDMARKS):
        name = lm.LANDMARK_NAMES[i]
        landmarks_payload[name] = {
            "x": [_to_python_number(v) for v in filled[:, i, 0]],
            "y": [_to_python_number(v) for v in filled[:, i, 1]],
        }

    angles_payload = {k: _series(v) for k, v in analysis["angles"].items()}
    angvel_payload = {k: _series(v) for k, v in analysis["angular_velocity"].items()}
    angacc_payload = {k: _series(v) for k, v in analysis["angular_acceleration"].items()}

    # 打分 + 规范性反馈（失败不影响主流程）
    score_payload = None
    feedback_payload = build_feedback(None)
    try:
        features = extract_features(analysis)
        if profile in DEFAULT_PROFILES:
            report = score_features(features, profile=profile)
            score_payload = {
                "total_score": round(float(report.total_score), 1),
                "level": report.level,
                "items": [
                    {"name": it.name, "score": round(float(it.score), 1),
                     "weight": getattr(it, "weight", None)}
                    for it in report.items
                ],
            }
            feedback_payload = build_feedback(report, features)
        else:
            feedback_payload = build_feedback(None)
    except Exception:
        traceback.print_exc()
        feedback_payload = build_feedback(None)

    if progress_cb:
        progress_cb(95, "生成结果")

    return {
        "fps": float(fps),
        "num_frames": T,
        "duration": float(T / max(fps, 1e-6)),
        "valid_frames": int(np.sum(valid)),
        "video_frame_count": frame_count,
        "t": t,
        "landmarks": landmarks_payload,
        "angles": angles_payload,
        "angular_velocity": angvel_payload,
        "angular_acceleration": angacc_payload,
        "torso_inclination": _series(analysis["torso_inclination"]),
        "torso_rotation": _series(analysis["torso_rotation"]),
        "symmetry": _series(analysis["symmetry"]),
        "landmark_names": [lm.LANDMARK_NAMES[i] for i in range(lm.NUM_LANDMARKS)],
        "joint_names": [j for j in analysis["angles"].keys()],
        "joint_names_cn": {j: lm.JOINT_NAMES_CN.get(j, j) for j in analysis["angles"]},
        "landmark_names_cn": {lm.LANDMARK_NAMES[i]: lm.LANDMARK_NAMES_CN.get(i, lm.LANDMARK_NAMES[i])
                              for i in range(lm.NUM_LANDMARKS)},
        "score": score_payload,
        "feedback": feedback_payload,
    }


def _run_task(task_id: str, video_path: str, profile: str, smooth_window: int) -> None:
    """后台线程执行分析，并更新任务状态。"""
    def cb(pct: int, msg: str) -> None:
        with _TASKS_LOCK:
            if task_id in _TASKS:
                _TASKS[task_id]["progress"] = pct
                _TASKS[task_id]["message"] = msg

    try:
        result = analyze_video_to_json(video_path, profile=profile,
                                       smooth_window=smooth_window, progress_cb=cb)
        with _TASKS_LOCK:
            _TASKS[task_id].update(status="done", progress=100,
                                   message="完成", result=result)
    except Exception as exc:
        traceback.print_exc()
        with _TASKS_LOCK:
            _TASKS[task_id].update(status="error", message="分析失败",
                                   error=f"{type(exc).__name__}: {exc}")
    finally:
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
        except OSError:
            pass


# --------------------------------------------------------------------------
# HTTP 处理器
# --------------------------------------------------------------------------
class DpstatHandler(BaseHTTPRequestHandler):
    server_version = "dpstat/1.0"

    def log_message(self, fmt, *args):  # 降低日志噪音
        sys.stderr.write("[%s] %s\n" % (time.strftime("%H:%M:%S"), fmt % args))

    # ---------------- 工具 ----------------
    def _send_json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, message: str, status: int = 400) -> None:
        self._send_json({"ok": False, "error": message}, status)

    # ---------------- GET ----------------
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        path = unquote(path)

        if path == "/api/health":
            self._send_json({"ok": True, "service": "dpstat-web"})
            return

        if path.startswith("/api/progress/"):
            task_id = path.rsplit("/", 1)[-1]
            with _TASKS_LOCK:
                task = _TASKS.get(task_id)
                if task is None:
                    self._send_error_json("任务不存在", 404)
                    return
                snapshot = {
                    "ok": True,
                    "status": task["status"],
                    "progress": task["progress"],
                    "message": task["message"],
                    "error": task.get("error"),
                }
                # 完成时把完整结果一并返回
                if task["status"] == "done":
                    snapshot["result"] = task["result"]
            self._send_json(snapshot)
            return

        if path in _STATIC_FILES:
            fname, ctype = _STATIC_FILES[path]
            fpath = os.path.join(_WEB_DIR, fname)
            if not os.path.exists(fpath):
                self._send_error_json(f"静态文件缺失: {fname}", 404)
                return
            with open(fpath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
            return

        self._send_error_json("未找到", 404)

    # ---------------- POST ----------------
    def do_POST(self) -> None:
        path = urlparse(self.path).path

        if path != "/api/analyze":
            self._send_error_json("未找到", 404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_error_json("Content-Length 无效", 400)
            return

        if length <= 0:
            self._send_error_json("请求体为空", 400)
            return
        if length > _MAX_UPLOAD_BYTES:
            self._send_error_json("文件过大（上限 512MB）", 413)
            return

        # 允许通过查询参数指定模板/平滑窗口
        from urllib.parse import parse_qs

        qs = parse_qs(urlparse(self.path).query)
        profile = (qs.get("profile", ["generic"])[0] or "generic")
        try:
            smooth_window = int(qs.get("smooth", ["5"])[0])
        except ValueError:
            smooth_window = 5

        os.makedirs(_UPLOAD_DIR, exist_ok=True)
        task_id = uuid.uuid4().hex
        video_path = os.path.join(_UPLOAD_DIR, f"{task_id}.mp4")

        # 流式写入，避免大文件占内存
        remaining = length
        try:
            with open(video_path, "wb") as f:
                while remaining > 0:
                    chunk = self.rfile.read(min(1024 * 1024, remaining))
                    if not chunk:
                        break
                    f.write(chunk)
                    remaining -= len(chunk)
        except OSError as exc:
            self._send_error_json(f"保存上传文件失败: {exc}", 500)
            return

        if remaining > 0:
            self._send_error_json("上传中断", 400)
            return

        with _TASKS_LOCK:
            _TASKS[task_id] = {
                "status": "running",
                "progress": 0,
                "message": "已接收文件，等待分析",
                "result": None,
                "error": None,
                "created": time.time(),
            }

        threading.Thread(target=_run_task,
                         args=(task_id, video_path, profile, smooth_window),
                         daemon=True).start()

        self._send_json({"ok": True, "task_id": task_id})


def _cleanup_old_tasks(max_age_seconds: float = 3600) -> None:
    """定期清理过期任务，避免内存无限增长。"""
    now = time.time()
    with _TASKS_LOCK:
        stale = [k for k, v in _TASKS.items()
                 if now - v.get("created", now) > max_age_seconds]
        for k in stale:
            _TASKS.pop(k, None)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="dpstat 可视化 Web 服务")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="监听端口（默认 8000）")
    args = parser.parse_args(argv)

    os.makedirs(_UPLOAD_DIR, exist_ok=True)

    # 简单清理线程
    def cleaner() -> None:
        while True:
            time.sleep(300)
            try:
                _cleanup_old_tasks()
            except Exception:
                pass

    threading.Thread(target=cleaner, daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), DpstatHandler)
    url = f"http://{args.host}:{args.port}"
    print("=" * 60)
    print("dpstat 可视化服务已启动")
    print(f"  地址: {url}")
    print("  Ctrl+C 停止")
    print("=" * 60)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n正在停止 ...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
