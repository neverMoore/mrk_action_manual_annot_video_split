"""
dpstat —— landmark 分析结果的统计绘图与展示。

用法
----
    # 命令行（推荐）
    python -m dpstat.plot_stats synth
    python -m dpstat.plot_stats video path/to/video.mp4 --name squat01 --profile squat
    python -m dpstat.plot_stats image path/to/image.jpg

    # 代码调用
    from dpstat.plot_stats import generate_all
    generate_all(seq, fps=30, out_dir="dpstat/output", name="squat01", profile="squat")

说明
----
包名用 dpstat 而非 stat，因为 stat 是 Python 标准库模块名，会产生导入冲突。

为避免与 `python -m dpstat.plot_stats` 产生“模块重复执行”的 RuntimeWarning，
这里不在包初始化时就导入 plot_stats，而是通过 __getattr__ 惰性加载。
"""

from typing import List

__all__: List[str] = [
    "plot_stats",
    "generate_all",
    "plot_dashboard",
    "plot_joint_angles",
    "plot_joint_angular_acceleration",
    "plot_joint_angular_velocity",
    "plot_landmark_acceleration",
    "plot_landmark_positions",
    "plot_landmark_speeds",
    "plot_torso_posture",
    "setup_style",
    "write_html_index",
]


def __getattr__(name: str):
    """惰性导入：仅在真正访问时才加载 plot_stats 子模块。"""
    if name == "plot_stats":
        from importlib import import_module

        return import_module(".plot_stats", __name__)
    if name in __all__:
        from importlib import import_module

        mod = import_module(".plot_stats", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
