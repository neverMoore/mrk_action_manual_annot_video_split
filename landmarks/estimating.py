"""
"""

import numpy as np
import cv2
import mediapipe as mp
from typing import Union, List, Optional

from pathlib import Path

# Tasks API 顶点/连接/绘图工具
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
VisionRunningMode = mp.tasks.vision.RunningMode

# 不同模型复杂度对应的 .task 模型文件
_MODEL_BY_COMPLEXITY = {
    0: "pose_landmarker_lite.task",
    1: "pose_landmarker_full.task",
    2: "pose_landmarker_heavy.task",
}


def estimate_landmarks(
    source: Union[str, int, np.ndarray],
    model_complexity: int = 1,
    model_asset_path: Optional[str] = None,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    draw: bool = False,
) -> List[Optional[np.ndarray]]:
    """
    从视频文件、视频流或图像中检测人体 2D 姿态关键点。

    参数
    ----
    source : Union[str, int, np.ndarray]
        - str: 视频文件路径（如 "input.mp4"）
        - int: 摄像头索引（如 0 表示默认摄像头）
        - np.ndarray: 单张图像 (BGR)
    model_complexity : int
        模型复杂度: 0 (Lite), 1 (Full), 2 (Heavy)，用于选择默认 .task 模型文件
    model_asset_path : Optional[str]
        显式指定 .task 模型文件路径；为空时按 model_complexity 用默认文件名
    min_detection_confidence : float
        检测置信度阈值
    min_tracking_confidence : float
        跟踪置信度阈值
    draw : bool
        是否实时显示检测结果（仅视频/摄像头）

    返回
    ----
    List[Optional[np.ndarray]]
        每帧的关键点序列。对于有检测结果的帧，返回 shape 为 (33, 3) 的
        numpy 数组，每行为 (x, y, z)。无检测结果的帧返回 None。
        坐标 x、y 为归一化到 [0, 1] 的值，z 为相对深度。
    """
    # 解析模型文件路径
    model_asset_path = '../test/pose_landmarker_full.task'
    if model_asset_path is None:
        model_asset_path = _MODEL_BY_COMPLEXITY[model_complexity]

    is_image = isinstance(source, np.ndarray)
    running_mode = VisionRunningMode.IMAGE if is_image else VisionRunningMode.VIDEO
    # 配置模型运行等属性
    p = Path(model_asset_path).resolve()
    if not p.exists():
        p = Path('.').resolve().parent / 'test/pose_landmarker_full.tast'
    model_asset_path = str(p)
    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_asset_path),
        running_mode=running_mode,
        num_poses=1,
        min_pose_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    def _extract(result) -> Optional[np.ndarray]:
        # result.pose_landmarks 为 list[list[NormalizedLandmark]]，每个元素对应一个姿态
        if not result.pose_landmarks:
            return None
        landmarks = np.array(
            [[lm.x, lm.y, lm.z] for lm in result.pose_landmarks[0]],
            dtype=np.float32,
        )
        return landmarks

    def _to_mp_image(image_bgr: np.ndarray) -> mp.Image:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    all_landmarks: List[Optional[np.ndarray]] = []

    landmarker = PoseLandmarker.create_from_options(options)
    try:
        # 情况 1: 单张图像
        if is_image:
            result = landmarker.detect(_to_mp_image(source))
            all_landmarks.append(_extract(result))

            if draw:
                image_bgr = source
                if result.pose_landmarks:
                    mp.tasks.vision.drawing_utils.draw_landmarks(
                        image_bgr,
                        result.pose_landmarks[0],
                        PoseLandmarksConnections.POSE_LANDMARKS,
                    )
                cv2.imshow("Pose Landmarks", image_bgr)
                cv2.imwrite(r"..t\test\detected_result_image.jpg", image_bgr)
                if cv2.waitKey(-1) & 0xFF == 'q':  # ESC 退出
                    cv2.imwrite(r"..\test\detected_result_image.jpg", image_bgr)
                    cv2.destroyAllWindows()

            return all_landmarks

        # 情况 2: 视频文件 或 摄像头
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频源: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # 视频模式要求时间戳（毫秒），且必须单调递增
            timestamp_ms = int(frame_idx * 1000 / fps)
            result = landmarker.detect_for_video(_to_mp_image(frame), timestamp_ms)
            frame_idx += 1

            all_landmarks.append(_extract(result))

            if draw:
                image_bgr = frame
                if result.pose_landmarks:
                    mp.tasks.vision.drawing_utils.draw_landmarks(
                        image_bgr,
                        result.pose_landmarks[0],
                        PoseLandmarksConnections.POSE_LANDMARKS,
                    )
                cv2.imshow("Pose Landmarks", image_bgr)
                if cv2.waitKey(0) & 0xFF == 27:  # ESC 退出
                    break
        

    finally:
        if not is_image:
            cap.release()
        if draw:
            cv2.destroyAllWindows()
        landmarker.close()

    return all_landmarks

# We need to apply suggested edit to original code. Original only given one line: `def draw_image_manual(image:np.ndarray, seq:list):`. Suggested edit is full function. Need output complete modified file. Likely just function definition with body. Need include imports? Original code snippet didn't show imports, but suggested uses np, cv2, PoseLandmarksConnections. The instruction: "Apply suggested edit to ORIGINAL CODE. Output complete modified file." Original code only one line. We output the edited function as given. Should we include imports? The original code lacked imports; suggested doesn't include imports. So output exactly suggested edit. No extra. Ensure code only.
# Wait: The suggested edit starts with `def draw_image_manual(image: np.ndarray, seq: list):` and full body. We output that.
# Need not include markdown? It says output only code. So plain text code block? In final answer, just code, no backticks? Usually okay to output code block. But "Output ONLY code" means no markdown fences maybe. I'll output raw code.

# Need ensure indentation and all.
# Check if any missing imports? As per suggested edit, no imports. So just copy.
# Final.
def draw_image_manual(image: np.ndarray, seq: list):
    """
    将 seq 中存放的关键点绘制到图像数据 image 上（原地修改并返回）。

    参数
    ----
    image : np.ndarray
        BGR 图像，形状 (H, W, 3)。
    seq : list
        estimate_landmarks 返回的关键点序列，元素为 (33, 3) 的归一化
        (x, y, z) 数组或 None（该帧未检测到人体）。此处只绘制一个：
        取第一帧有效的关键点。

    返回
    ----
    np.ndarray
        绘制后的图像（同一对象）。
    """
    # 取第一个有效的关键点数组；seq 也可能直接是 (33,3) 的数组
    landmarks = None
    if isinstance(seq, np.ndarray):
        landmarks = seq
    elif seq:
        for item in seq:
            if item is not None:
                landmarks = item
                break

    if landmarks is None:
        return image

    landmarks = np.asarray(landmarks, dtype=np.float32)
    if landmarks.ndim != 2 or landmarks.shape[1] < 2:
        return image

    h, w = image.shape[:2]

    # 归一化坐标 -> 像素坐标
    pts = np.empty((landmarks.shape[0], 2), dtype=np.int32)
    pts[:, 0] = np.clip(landmarks[:, 0], 0.0, 1.0) * w
    pts[:, 1] = np.clip(landmarks[:, 1], 0.0, 1.0) * h

    # 1) 画骨骼连线
    for connection in PoseLandmarksConnections.POSE_LANDMARKS:
        a, b = connection.start, connection.end
        if a < len(pts) and b < len(pts):
            cv2.line(
                image,
                tuple(pts[a]),
                tuple(pts[b]),
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

    # 2) 画关键点
    for (x, y) in pts:
        cv2.circle(image, (int(x), int(y)), 3, (0, 0, 255), -1, cv2.LINE_AA)

    return image

if __name__ == "__main__":
    # 使用示例 1: 视频文件
    # seq = estimate_landmarks("input.mp4", draw=True)

    # 使用示例 2: 摄像头
    # seq = estimate_landmarks(0, draw=True)

    # 使用示例 3: 单张图像
    image_file = r"..\test\000000025057.jpg"
    # img = cv2.imread("test.jpg")
    img = cv2.imread(image_file)
    seq = estimate_landmarks(img, draw=True)
    print("检测到关键点:", seq[0].shape if seq[0] is not None else None)

    image = draw_image_manual(img, seq)
    cv2.imwrite("./test/draw_self_test.png", image)
