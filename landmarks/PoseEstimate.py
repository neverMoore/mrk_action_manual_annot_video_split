"""
PoseEstimate —— 基于 MediaPipe Tasks API 的人体姿态关键点检测（类封装）

author: mabei
e-mail: maieb2011@sina.com, mabei@merarh.com

本文件是 landmarks/estimating.py 的面向对象重构版本，对外提供：

    PoseConfig       检测配置（模型路径 / 置信度 / num_poses 等）
    PoseLandMarker   主类，封装 PoseLandmarker 生命周期与检测流程

设计要点
--------
1. 由类持有 PoseLandmarker 实例，可复用，可用 with 语句自动释放：
       with PoseLandMarker(PoseConfig()) as est:
           seq = est.estimate_landmarks("video.mp4")
2. 自动区分输入类型（图像 ndarray / 视频文件 / 摄像头）并选择 IMAGE/VIDEO 模式。
3. 模型路径解析顺序：显式路径 > 按复杂度映射的默认名，在 cwd / 模块目录 /
   项目根等目录中依次查找，尽量对运行目录不敏感。

坐标约定（与 MediaPipe Pose 一致）
--------------------------------
每帧返回 shape (33, 3) 的 numpy 数组，每行为 (x, y, z)：
    x, y 归一化到 [0, 1]（y 向下为正），z 为相对深度。
未检测到人体时该帧为 None。

每帧返回结果的 json 结构体
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union
import yaml
import numpy as np
import cv2
import mediapipe as mp

# Tasks API 常用对象（从 mediapipe 顶层别名获取，保持与旧实现一致）
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
VisionRunningMode = mp.tasks.vision.RunningMode

NUM_LANDMARKS = 33

# 不同模型复杂度对应的 .task 模型文件名
_MODEL_BY_COMPLEXITY = {
    0: "pose_landmarker_lite.task",
    1: "pose_landmarker_full.task",
    2: "pose_landmarker_heavy.task",
}


# --------------------------------------------------------------------------
# 配置
# --------------------------------------------------------------------------
@dataclass
class PoseConfig:
    """姿态检测配置。"""

    model_complexity: int = 1                      # 0=Lite, 1=Full, 2=Heavy
    model_asset_path: Optional[str] = None         # 显式指定 .task 路径（优先）
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    num_poses: int = 1
    # 额外的模型搜索目录（相对路径会按 cwd / 模块目录 / 项目根依次尝试）
    search_dirs: List[str] = field(default_factory=list)


BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path="pose_landmarker_lite.task"),
    running_mode=VisionRunningMode.IMAGE,
    num_poses=1,
)

# --------------------------------------------------------------------------
# 主类
# --------------------------------------------------------------------------
class PoseLandMarker:
    """
    人体姿态关键点检测器（类封装）。

    典型用法
    --------
        # 一次性使用（推荐，自动释放）
        with PoseLandMarker() as est:
            seq = est.estimate_landmarks("input.mp4")

        # 复用实例
        est = PoseLandMarker(PoseConfig(model_complexity=2))
        seq_video = est.estimate_landmarks("input.mp4")
        seq_img = est.estimate_landmarks(cv2.imread("a.jpg"))
        est.close()

    同一个实例既可用于视频也可用于图像：内部会按需为不同 RunningMode 创建
    landmarker(MediaPipe 的 landmarker 在创建时即绑定 running_mode)。
    """

    def __init__(self, cfg: Optional[PoseConfig] = None) -> None:
        self.cfg = cfg or PoseConfig()
        # 每个 running_mode 缓存一个 landmarker 实例
        self._landmarkers: dict = {}
        self.model_asset = str()
        self.factory = mp.tasks.vision.PoseLandmarker
        self.base_options = mp.tasks.BaseOptions
        self.estimator_options = mp.tasks.vision.PoseLandmarkerOptions
        self.running_mode = mp.tasks.vision.RunningMode

        options = self.estimator_options(
            base_options = self.base_options(self.model_asset),
            running_mode = self.running_mode.IMAGE,
            num_poses = 1,
        )

        self.estimator = self.factory.create_from_options(options)

    # ---------------- 上下文管理 ----------------
    def __enter__(self) -> "PoseLandMarker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ---------------- 模型路径解析 ----------------
    def _resolve_model_path(self) -> str:
        """按优先级解析存在的模型文件路径；找不到则抛错并给出提示。"""
        cfg = self.cfg
        candidates: List[Path] = []
        if cfg.model_asset_path:
            candidates.append(Path(cfg.model_asset_path))

        default_name = _MODEL_BY_COMPLEXITY.get(cfg.model_complexity,
                                                _MODEL_BY_COMPLEXITY[1])
        candidates.append(Path(default_name))

        # 在若干搜索目录中查找
        module_dir = Path(__file__).resolve().parent      # landmarks/
        project_root = module_dir.parent                  # 项目根
        search_dirs = [Path.cwd(), module_dir, project_root]
        search_dirs += [Path(d) for d in cfg.search_dirs]

        expanded: List[Path] = []
        for c in candidates:
            if c.is_absolute():
                expanded.append(c)
            else:
                for d in search_dirs:
                    expanded.append(d / c)

        for p in expanded:
            try:
                if p.exists() and p.is_file():
                    return str(p.resolve())
            except OSError:
                continue

        raise FileNotFoundError(
            f"未找到姿态模型文件 {default_name}。请将 .task 文件放到项目根目录，"
            f"或通过 PoseConfig(model_asset_path=...) 显式指定。"
            f"已尝试：{[str(p) for p in expanded]}"
        )

    # ---------------- landmarker 管理 ----------------
    def _get_landmarker(self, running_mode):
        """获取（或按 running_mode 创建）对应的 PoseLandmarker。"""
        if running_mode in self._landmarkers:
            return self._landmarkers[running_mode]
        
        if running_mode != self.running_mode: # running mode changed, so need to create the estimator agant.
            options = self.estimator_options(
                base_options = self.base_options(self.model_asset),
                running_mode = running_mode,
                num_poses = 1,
            )
            self.estimator = self.factory.create_from_options(options)
        


        model_path = self._resolve_model_path()
        options = PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=running_mode,
            num_poses=self.cfg.num_poses,
            min_pose_detection_confidence=self.cfg.min_detection_confidence,
            min_tracking_confidence=self.cfg.min_tracking_confidence,
        )
        landmarker = PoseLandmarker.create_from_options(options)
        self._landmarkers[running_mode] = landmarker
        return landmarker

    # ---------------- 辅助 ----------------
    @staticmethod
    def _to_mp_image(image_bgr: np.ndarray):
        """BGR ndarray -> MediaPipe SRGB Image。"""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    @staticmethod
    def _extract(result) -> Optional[np.ndarray]:
        """从检测结果中取首个姿态的 (33,3) 关键点，无则 None。"""
        if not getattr(result, "pose_landmarks", None):
            return None
        return np.array(
            [[lm.x, lm.y, lm.z] for lm in result.pose_landmarks[0]],
            dtype=np.float32,
        )

    def __draw(self, image_bgr: np.ndarray, result) -> np.ndarray:
        """把检测结果绘制到图像上（原地修改并返回）。"""
        if getattr(result, "pose_landmarks", None):
            mp.tasks.vision.drawing_utils.draw_landmarks(
                image_bgr,
                result.pose_landmarks[0],
                PoseLandmarksConnections.POSE_LANDMARKS,
            )
        return image_bgr

    # ---------------- 检测：单张图像 ----------------
    def estimate_image(
        self,
        image_bgr: np.ndarray,
        draw: bool = False,
    ) -> List[Optional[np.ndarray]]:
        """对单张 BGR 图像做检测，返回 [ None | (33,3) ] 的单元素列表。"""
        landmarker = self._get_landmarker(VisionRunningMode.IMAGE)
        result = landmarker.detect(self._to_mp_image(image_bgr))

        if draw:
            self.__draw(image_bgr, result)
            cv2.imshow("Pose Landmarks", image_bgr)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return [self._extract(result)]

    # ---------------- 检测：视频 / 摄像头 ----------------
    def estimate_video(
        self,
        source: Union[str, int],
        draw: bool = False,
        progress_cb=None,
    ) -> List[Optional[np.ndarray]]:
        """
        对视频文件或摄像头逐帧检测。

        progress_cb(done, total) 可选：每帧回调，total 未知时为 0。
        """
        landmarker = self._get_landmarker(VisionRunningMode.VIDEO)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"无法打开视频源: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        all_landmarks: List[Optional[np.ndarray]] = []
        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # 视频模式要求单调递增的毫秒时间戳
                timestamp_ms = int(frame_idx * 1000 / fps)
                result = landmarker.detect_for_video(
                    self._to_mp_image(frame), timestamp_ms)
                frame_idx += 1

                all_landmarks.append(self._extract(result))

                if progress_cb is not None:
                    progress_cb(frame_idx, total)

                if draw:
                    self.__draw(frame, result)
                    cv2.imshow("Pose Landmarks", frame)
                    if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
                        break
        finally:
            cap.release()
            if draw:
                cv2.destroyAllWindows()

        return all_landmarks

    # ---------------- 统一入口 ----------------
    def estimate_landmarks(
        self,
        source: Union[str, int, np.ndarray],
        draw: bool = False,
        progress_cb=None,
    ) -> List[Optional[np.ndarray]]:
        """
        统一检测入口，自动区分图像 / 视频 / 摄像头。

        参数
        ----
        source : str | int | np.ndarray
            - str : 视频文件路径
            - int : 摄像头索引
            - np.ndarray : 单张 BGR 图像
        draw : bool   是否实时显示
        progress_cb : callable(done, total)  仅视频模式有效

        返回
        ----
        List[Optional[np.ndarray]]
            每帧 (33, 3) 归一化关键点或 None。
        """
        if isinstance(source, np.ndarray):
            return self.estimate_image(source, draw=draw)
        return self.estimate_video(source, draw=draw, progress_cb=progress_cb)

    # ---------------- 便捷调用 ----------------
    def __call__(self, source, draw: bool = False, progress_cb=None) -> List[Optional[np.ndarray]]:
        return self.estimate_landmarks(source, draw=draw, progress_cb=progress_cb)


if __name__ == "__main__":
    from pathlib import Path
    
    img_file = Path('.').resolve() / "test/000000051314.jpg"

    # 示例 1: 视频
    # with PoseLandMarker() as est:
    #     seq = est.estimate_landmarks("input.mp4", draw=True)

    # 示例 2: 摄像头
    # with PoseLandMarker() as est:
    #     seq = est.estimate_landmarks(0, draw=True)

    # 示例 3: 单张图像（命令行传图片路径
    if img_file.exists():
        img_arr = cv2.imread(str(img_file), cv2.IMREAD_UNCHANGED)
        with PoseLandMarker() as est:
            result = est.estimate_image(img_arr, draw=True)
            print("检测到关键点:", result[0].shape if result[0] is not None else None)
    else:
        print("No image Input!")
    print("~~~~~~~~~~ Running over! ~~~~~~~~~~")
