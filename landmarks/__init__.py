"""landmarks —— 人体姿态关键点检测包。

对外暴露主要类型，便于使用：

    from landmarks import PoseLandMarker, PoseConfig
    from landmarks.PoseEstimate import PoseLandMarker
"""

from .PoseEstimate import PoseLandMarker

__all__ = ["PoseLandMarker"]
