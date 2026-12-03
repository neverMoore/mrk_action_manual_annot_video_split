"""
MediaPipe Pose (BlazePose) 33 个关键点的索引定义与常用映射。

estimating.estimate_landmarks() 返回的关键点数组 shape 为 (33, 3)：
    - 第 0 列: x, 归一化到 [0, 1]，向右为正（图像坐标系）
    - 第 1 列: y, 归一化到 [0, 1]，向下为正（图像坐标系）
    - 第 2 列: z, 相对深度，越靠近相机值越小（无绝对尺度）

注意：x / y 是图像归一化坐标，并非真实米制长度。因此本模块计算出的
速度 / 长度类指标的“单位”是 归一化单位(unit)/秒，角度则与真实角度一致。
如果需要真实尺度，需要提供参考长度（如身高）做换算，见 kinematics.py。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# --------------------------------------------------------------------------
# 关键点索引（与 MediaPipe Pose 官方定义一致）
# --------------------------------------------------------------------------
NOSE = 0
LEFT_EYE_INNER = 1
LEFT_EYE = 2
LEFT_EYE_OUTER = 3
RIGHT_EYE_INNER = 4
RIGHT_EYE = 5
RIGHT_EYE_OUTER = 6
LEFT_EAR = 7
RIGHT_EAR = 8
MOUTH_LEFT = 9
MOUTH_RIGHT = 10

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16

LEFT_PINKY = 17
RIGHT_PINKY = 18
LEFT_INDEX = 19
RIGHT_INDEX = 20
LEFT_THUMB = 21
RIGHT_THUMB = 22

LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

LEFT_HEEL = 29
RIGHT_HEEL = 30
LEFT_FOOT_INDEX = 31
RIGHT_FOOT_INDEX = 32

NUM_LANDMARKS = 33

# --------------------------------------------------------------------------
# 关键点名称
# --------------------------------------------------------------------------
LANDMARK_NAMES: Dict[int, str] = {
    NOSE: "nose",
    LEFT_EYE_INNER: "left_eye_inner",
    LEFT_EYE: "left_eye",
    LEFT_EYE_OUTER: "left_eye_outer",
    RIGHT_EYE_INNER: "right_eye_inner",
    RIGHT_EYE: "right_eye",
    RIGHT_EYE_OUTER: "right_eye_outer",
    LEFT_EAR: "left_ear",
    RIGHT_EAR: "right_ear",
    MOUTH_LEFT: "mouth_left",
    MOUTH_RIGHT: "mouth_right",
    LEFT_SHOULDER: "left_shoulder",
    RIGHT_SHOULDER: "right_shoulder",
    LEFT_ELBOW: "left_elbow",
    RIGHT_ELBOW: "right_elbow",
    LEFT_WRIST: "left_wrist",
    RIGHT_WRIST: "right_wrist",
    LEFT_PINKY: "left_pinky",
    RIGHT_PINKY: "right_pinky",
    LEFT_INDEX: "left_index",
    RIGHT_INDEX: "right_index",
    LEFT_THUMB: "left_thumb",
    RIGHT_THUMB: "right_thumb",
    LEFT_HIP: "left_hip",
    RIGHT_HIP: "right_hip",
    LEFT_KNEE: "left_knee",
    RIGHT_KNEE: "right_knee",
    LEFT_ANKLE: "left_ankle",
    RIGHT_ANKLE: "right_ankle",
    LEFT_HEEL: "left_heel",
    RIGHT_HEEL: "right_heel",
    LEFT_FOOT_INDEX: "left_foot_index",
    RIGHT_FOOT_INDEX: "right_foot_index",
}

LANDMARK_NAMES_CN: Dict[int, str] = {
    NOSE: "鼻子",
    LEFT_EYE_INNER: "左眼内角",
    LEFT_EYE: "左眼",
    LEFT_EYE_OUTER: "左眼外角",
    RIGHT_EYE_INNER: "右眼内角",
    RIGHT_EYE: "右眼",
    RIGHT_EYE_OUTER: "右眼外角",
    LEFT_EAR: "左耳",
    RIGHT_EAR: "右耳",
    MOUTH_LEFT: "左嘴角",
    MOUTH_RIGHT: "右嘴角",
    LEFT_SHOULDER: "左肩",
    RIGHT_SHOULDER: "右肩",
    LEFT_ELBOW: "左肘",
    RIGHT_ELBOW: "右肘",
    LEFT_WRIST: "左腕",
    RIGHT_WRIST: "右腕",
    LEFT_PINKY: "左小指",
    RIGHT_PINKY: "右小指",
    LEFT_INDEX: "左食指",
    RIGHT_INDEX: "右食指",
    LEFT_THUMB: "左拇指",
    RIGHT_THUMB: "右拇指",
    LEFT_HIP: "左髋",
    RIGHT_HIP: "右髋",
    LEFT_KNEE: "左膝",
    RIGHT_KNEE: "右膝",
    LEFT_ANKLE: "左踝",
    RIGHT_ANKLE: "右踝",
    LEFT_HEEL: "左脚跟",
    RIGHT_HEEL: "右脚跟",
    LEFT_FOOT_INDEX: "左脚尖",
    RIGHT_FOOT_INDEX: "右脚尖",
}

# --------------------------------------------------------------------------
# 骨骼连接（用于绘图 / 计算肢体段长度与描迹）
# (start_index, end_index)
# --------------------------------------------------------------------------
POSE_CONNECTIONS: List[Tuple[int, int]] = [
    # 面部
    (LEFT_EAR, LEFT_EYE_OUTER),
    (LEFT_EYE_OUTER, LEFT_EYE),
    (LEFT_EYE, LEFT_EYE_INNER),
    (LEFT_EYE_INNER, NOSE),
    (NOSE, RIGHT_EYE_INNER),
    (RIGHT_EYE_INNER, RIGHT_EYE),
    (RIGHT_EYE, RIGHT_EYE_OUTER),
    (RIGHT_EYE_OUTER, RIGHT_EAR),
    (MOUTH_LEFT, MOUTH_RIGHT),
    # 躯干
    (LEFT_SHOULDER, RIGHT_SHOULDER),
    (LEFT_SHOULDER, LEFT_HIP),
    (RIGHT_SHOULDER, RIGHT_HIP),
    (LEFT_HIP, RIGHT_HIP),
    # 左臂
    (LEFT_SHOULDER, LEFT_ELBOW),
    (LEFT_ELBOW, LEFT_WRIST),
    (LEFT_WRIST, LEFT_PINKY),
    (LEFT_WRIST, LEFT_INDEX),
    (LEFT_WRIST, LEFT_THUMB),
    # 右臂
    (RIGHT_SHOULDER, RIGHT_ELBOW),
    (RIGHT_ELBOW, RIGHT_WRIST),
    (RIGHT_WRIST, RIGHT_PINKY),
    (RIGHT_WRIST, RIGHT_INDEX),
    (RIGHT_WRIST, RIGHT_THUMB),
    # 左腿
    (LEFT_HIP, LEFT_KNEE),
    (LEFT_KNEE, LEFT_ANKLE),
    (LEFT_ANKLE, LEFT_HEEL),
    (LEFT_HEEL, LEFT_FOOT_INDEX),
    (LEFT_ANKLE, LEFT_FOOT_INDEX),
    # 右腿
    (RIGHT_HIP, RIGHT_KNEE),
    (RIGHT_KNEE, RIGHT_ANKLE),
    (RIGHT_ANKLE, RIGHT_HEEL),
    (RIGHT_HEEL, RIGHT_FOOT_INDEX),
    (RIGHT_ANKLE, RIGHT_FOOT_INDEX),
]

# --------------------------------------------------------------------------
# 关节定义：一个关节由三关键点组成 (上游, 关节顶点, 下游)
# 关节角度 = 向量(顶点->上游) 与 向量(顶点->下游) 的夹角，范围 [0, 180]
# --------------------------------------------------------------------------
# key: 关节名称; value: (a, b, c) 其中 b 为关节顶点
JOINTS: Dict[str, Tuple[int, int, int]] = {
    # 上肢
    "left_elbow": (LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
    "right_elbow": (RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    "left_shoulder": (LEFT_HIP, LEFT_SHOULDER, LEFT_ELBOW),
    "right_shoulder": (RIGHT_HIP, RIGHT_SHOULDER, RIGHT_ELBOW),
    "left_wrist": (LEFT_ELBOW, LEFT_WRIST, LEFT_INDEX),
    "right_wrist": (RIGHT_ELBOW, RIGHT_WRIST, RIGHT_INDEX),
    # 下肢
    "left_hip": (LEFT_SHOULDER, LEFT_HIP, LEFT_KNEE),
    "right_hip": (RIGHT_SHOULDER, RIGHT_HIP, RIGHT_KNEE),
    "left_knee": (LEFT_HIP, LEFT_KNEE, LEFT_ANKLE),
    "right_knee": (RIGHT_HIP, RIGHT_KNEE, RIGHT_ANKLE),
    "left_ankle": (LEFT_KNEE, LEFT_ANKLE, LEFT_FOOT_INDEX),
    "right_ankle": (RIGHT_KNEE, RIGHT_ANKLE, RIGHT_FOOT_INDEX),
    # 脊柱 / 颈部
    "neck": (LEFT_SHOULDER, NOSE, RIGHT_SHOULDER),
}

JOINT_NAMES_CN: Dict[str, str] = {
    "left_elbow": "左肘",
    "right_elbow": "右肘",
    "left_shoulder": "左肩",
    "right_shoulder": "右肩",
    "left_wrist": "左腕",
    "right_wrist": "右腕",
    "left_hip": "左髋",
    "right_hip": "右髋",
    "left_knee": "左膝",
    "right_knee": "右膝",
    "left_ankle": "左踝",
    "right_ankle": "右踝",
    "neck": "颈",
}

# 身体左右对称的关节对，用于对称性/平衡分析
LEFT_RIGHT_PAIRS: List[Tuple[str, str]] = [
    ("left_elbow", "right_elbow"),
    ("left_shoulder", "right_shoulder"),
    ("left_hip", "right_hip"),
    ("left_knee", "right_knee"),
    ("left_ankle", "right_ankle"),
]


def build_landmark_dict(frame: "np.ndarray") -> Dict[str, "np.ndarray"]:
    """把 (33, 3) 的关键点数组转换为 {名称: [x, y, z]} 字典，便于按名取值。"""
    return {LANDMARK_NAMES[i]: frame[i].copy() for i in range(min(len(frame), NUM_LANDMARKS))}
