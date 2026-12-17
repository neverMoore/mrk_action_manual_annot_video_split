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

import numpy as np
import cv2
import mediapipe as mp

import sys
from pathlib import Path
upath = Path(__file__).resolve().parent.parent / 'utils'
sys.path.insert(0, str(upath))
from parse_cfg import parse_yaml_file

class PoseLandMarker:
    """
    """
    def __init__(self, cfg:str) -> None:
        self.cfg = cfg        
        self.cfg = self._parse_cfg(cfg)

        self.camera = dict({'fx': 1.0, 'fy':1.0, 'cx':1.0, 'cy': 1.0, 's': 1.0}) # default camera
        self.camera = self._estimate_camera()

        self.landmarks = dict( )
        self.landmarks = self._landmarks_index()
        self.model_asset = self._resolve_model_path()
        self.estimator = self._get_landmarker(self.cfg)

    def _parse_cfg(self, cfg):
        self.cfg = parse_yaml_file(cfg)
        return self.cfg


    # ---------------- 上下文管理 ----------------
    def __enter__(self) -> "PoseLandMarker":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _estimate_camera(self, im_shape=None):
        if self.cfg.get('camera_usable', False):
            self.camera = self.cfg.get('camera', None)
        elif self.cfg.get('image_shape', False):
            im_shape = [float(d) for d in self.cfg.get('image_shape').split(' ')] # not given the camera parameters.
            height = im_shape[0]
            width = im_shape[1]
            self.camera['fx'] = width
            self.camera['fy'] = height
            self.camera['cx'] = width / 2.0
            self.camera['cy'] = height / 2.0

        return self.camera
    
    @staticmethod
    def _convert_digit(str_space):
        return [int(d) for d in str_space.split(' ')]
    
    def _landmarks_index(self):
        self.landmarks = self.cfg.get('landmarks', None)
        self.landmarks['head']['nose'] = int(self.landmarks['head']['nose'])

        index = self.landmarks['head']['eye']
        index = [int(d) for d in index.split(' ')]
        self.landmarks['head']['eye'] = index

        index = self.landmarks['head']['mouth']
        index = [int(d) for d in index.split(' ')]
        self.landmarks['head']['mouth'] = index

        index = self.landmarks['body']['hand']
        index = [int(d) for d in index.split(' ')]
        self.landmarks['body']['hand'] = index

        self.landmarks['body']['arm'] = self._convert_digit(self.landmarks['body']['arm'])
        self.landmarks['body']['trunk']['shoulder'] = self._convert_digit(self.landmarks['body']['trunk']['shoulder'])
        self.landmarks['body']['trunk']['hip'] = self._convert_digit(self.landmarks['body']['trunk']['hip'])
        self.landmarks['body']['leg'] = self._convert_digit(self.landmarks['body']['leg'])
        self.landmarks['body']['foot'] = self._convert_digit(self.landmarks['body']['foot'])

        self.landmarks['trunk'] = []
        self.landmarks['trunk'].extend(self.landmarks['body']['trunk']['shoulder'])
        self.landmarks['trunk'].extend(self.landmarks['body']['trunk']['hip'])
        
        return self.landmarks

    # ---------------- 模型路径解析 ----------------
    def _resolve_model_path(self) -> str:
        search_dir = Path().cwd().resolve() / "test"
        model_asset_path = Path(self.cfg.get('model_asset')) if self.cfg.get('model_asset', None) else None
        
        if not model_asset_path or not model_asset_path.exists():
            model_asset = 'pose_landmarker_%s.task' % self.cfg.get('model_complexity', 'full')
            model_asset_path = search_dir / model_asset
        
        if model_asset_path.exists():
            return model_asset_path
        
        raise FileNotFoundError(
            f"Can not find pose model asset: {self.cfg.get('model_asset')}。please set it right,"
            f"or place the default model asset file to project_dir / test。"
            f"Currently can not find the model asset file"
        )

    # ---------------- landmarker 管理 ----------------
    def _get_landmarker(self, cfg):
               
        #  stay consistent with the legacy implementation
        BaseOptions = mp.tasks.BaseOptions
        PoseLandmarker = mp.tasks.vision.PoseLandmarker
        PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
        PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
        VisionRunningMode = mp.tasks.vision.RunningMode
        
        model_options = cfg.get('model_options', None)
        running_mode = cfg.get('running_mode', 'image')
        if running_mode.lower() == 'image':
            running_mode = VisionRunningMode.IMAGE
        elif running_mode.lower() == 'video':
            running_mode = VisionRunningMode.VIDEO
        elif running_mode.isdigit():
            running_mode = int(running_mode) # camera index
        else:
            running_mode = VisionRunningMode.IMAGE
                
        num_pose = cfg.get('num_pose', 1)
        num_pose = int(num_pose)

        options = PoseLandmarkerOptions(
            base_options = BaseOptions(model_asset_path=str(self.model_asset)),
            running_mode = running_mode,
            num_poses = num_pose,
        )
        estimator = PoseLandmarker.create_from_options(options)
        return estimator

    # ---------------- 辅助 ----------------
    @staticmethod
    def _to_mp_image(image_bgr: np.ndarray):
        """BGR ndarray -> MediaPipe SRGB Image。"""
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

    @staticmethod
    def _extract(result):
        """extract the pose_landmarks and pose_world_landmarks"""
        if not getattr(result, "pose_landmarks", None):
            return None
        
        pose_landmarks = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in result.pose_landmarks[0]]
        )
        world_pose_landmarks = np.array(
            [[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in result.pose_world_landmarks[0]]
        )

        return {"pose_landmarks": pose_landmarks, "world_landmarks": world_pose_landmarks, "raws":result}

    def _draw(self, image_bgr: np.ndarray, result) -> np.ndarray:
        """把检测结果绘制到图像上（原地修改并返回）。"""
        PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
        if getattr(result, "pose_landmarks", None):
            mp.tasks.vision.drawing_utils.draw_landmarks(
                image_bgr,
                result.pose_landmarks[0],
                PoseLandmarksConnections.POSE_LANDMARKS,
            )
        return image_bgr

    # ---------------- 检测：单张图像 ----------------
    def estimate_image(self, image_bgr: np.ndarray, draw: bool = False):
        """对单张 BGR 图像做检测，返回 [ None | (33,3) ] 的单元素列表。"""
        result = self.estimator.detect(self._to_mp_image(image_bgr))

        if draw:
            self._draw(image_bgr, result)
            cv2.imshow("Pose Landmarks", image_bgr)
            ch = cv2.waitKey(0) & 0xFF
            if ch == ord('q'):
                cv2.destroyAllWindows()

        return self._extract(result)

    # ---------------- 检测：视频 / 摄像头 ----------------
    def estimate_video(self, source, draw: bool = False, progress_cb=None):
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
        if not cap.isOpened():
            cap.release()
            raise ValueError(f"Can not open: {source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

        all_landmarks = []
        frame_idx = 0
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                timestamp_ms = int(frame_idx * 1000 / fps)
                frame2 = self._to_mp_image(frame)
                result = self.estimator.detect_for_video(self._to_mp_image(frame), timestamp_ms)
                frame_idx += 1

                all_landmarks.append(self._extract(result))

                if draw:
                    self._draw(frame, result)
                    cv2.namedWindow("Pose Landmarks", cv2.WINDOW_AUTOSIZE)
                    cv2.imshow("Pose Landmarks", frame)
                    if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
                        break
        finally:
            cap.release()
            if draw:
                cv2.destroyAllWindows()

        return all_landmarks

    # ---------------- 统一入口 ----------------
    def estimate_landmarks(self, source, draw: bool = False, progress_cb=None):
        if isinstance(source, np.ndarray): # image
            return self.estimate_image(source, draw=draw)
        return self.estimate_video(source, draw=draw)
    
    def estimate_for_video(self, source, timestamp):
        result = self.estimator.detect_for_video(source, timestamp)
        return self._extract(result)
    # ---------------- 便捷调用 ----------------
    def __call__(self, source, draw: bool = False, progress_cb=None, timestamp=None):
        if timestamp is None:
            return self.estimate_landmarks(source, draw=draw, progress_cb=progress_cb)
        else:
            return self.estimate_for_video(source, timestamp)

if __name__ == "__main__":
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    img_file = project_root / "test/000000051314.jpg"

    cfg_file = Path().cwd().resolve() / 'landmarks/cfg_model.yaml'
    estimator = PoseLandMarker(cfg_file)
    # img_arr = cv2.imread(img_file, cv2.IMREAD_UNCHANGED)
    # result = estimator(img_arr, draw=True)
    # print("~~~~~~~~~~ exstimate from Running over! ~~~~~~~~~~")

    video_file = r"f:/01Work/IMG_9904.mp4"
    video_file = r"F:\test_data\20261204\ces_viewpoints\IMG_3098.MOV"
    v_result = estimator(video_file, draw=True)
    print("~~~~~~~~~~ exstimate from Running over! ~~~~~~~~~~")

