"""
验证trunk透视处理后的效果等
"""

import sys
from pathlib import Path
upath = Path(__file__).resolve().parent.parent / 'utils'
sys.path.insert(0, str(upath))
import argparse
import json

import copy
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks.python.vision import PoseLandmarksConnections
from mediapipe.tasks.python.vision import drawing_utils

from mediapipe.tasks.python.vision import PoseLandmark

from PoseEstimate import PoseLandMarker
from CameraPose import HumanPose

def ndarray_to_pose_landmark(ndarray:np.array, landmarks:list, im_shape):
    new_landmarks = copy.deepcopy(landmarks)
    for lidx, _ in enumerate(landmarks):
        new_landmarks[lidx].x = float(ndarray[lidx][0] / im_shape[1])
        new_landmarks[lidx].y = float(ndarray[lidx][1] / im_shape[0])
    return new_landmarks

def to_mp_image(image_bgr: np.ndarray):
    """BGR ndarray -> MediaPipe SRGB Image。"""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)

def extract(landmarks):
    """extract the pose_landmarks and pose_world_landmarks"""
    if not getattr(result, "pose_landmarks", None):
        return None
        
    pose_landmarks = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in result.pose_landmarks[0]]
    )
    world_pose_landmarks = np.array(
        [[lm.x, lm.y, lm.z, lm.visibility, lm.presence] for lm in result.pose_world_landmarks[0]]
    )

    return {"pose_landmarks": pose_landmarks, "world_landmarks": world_pose_landmarks}

def draw(image_bgr: np.ndarray, landmarks, color=None) -> np.ndarray:
    """把检测结果绘制到图像上（原地修改并返回）。"""
    PoseLandmarksConnections = mp.tasks.vision.PoseLandmarksConnections
    connection_style = drawing_utils.DrawingSpec()
    if color is not None and isinstance(color, tuple):
        connection_style = drawing_utils.DrawingSpec(
            color=(0, 255, 0),
            thickness=2,
        )

    # from google 
    # mp.tasks.vision.drawing_utils.draw_landmarks(
    #     image: np.ndarray,
    #     landmark_list: list[mp.tasks.components.containers.NormalizedLandmark],
    #     connections: Optional[list[mp.tasks.vision.FaceLandmarksConnections.Connection]] = None,
    #     landmark_drawing_spec: Optional[Union[mp.tasks.vision.drawing_utils.DrawingSpec, Mapping[int, mp.tasks.vision.drawing_utils.DrawingSpec]]] = DrawingSpec(color=RED_COLOR),
    #     connection_drawing_spec: Union[mp.tasks.vision.drawing_utils.DrawingSpec, Mapping[tuple[int, int], mp.tasks.vision.drawing_utils.DrawingSpec]] = DrawingSpec(),
    #     is_drawing_landmarks: bool = True
    # )
    drawing_utils.draw_landmarks(
        image=image_bgr,
        landmark_list=landmarks,
        connections=PoseLandmarksConnections.POSE_LANDMARKS,
        landmark_drawing_spec=drawing_utils.DrawingSpec(),
        connection_drawing_spec=connection_style,
    )

    return image_bgr

def serial_to_json(save_path, data:list):
    json_data = copy.deepcopy(data)
    for idx, frame_landmarks in enumerate(json_data):
        for key, value in data[idx].items():
            if key == 'raws':
                frame_landmarks.pop(key)
            else:
                frame_landmarks[key] = value.tolist() if isinstance(value, np.ndarray) else value
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, ensure_ascii=False, indent=4)
    return json_data
    
    

def test(input_video, save_video, cfg_file):
    cap = cv2.VideoCapture(input_video)
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Can not open: {input_video}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    
    im_shape = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
    
    #
    estimator = PoseLandMarker(cfg_file)
    human_pose = HumanPose(estimator.camera, im_shape)
    
    # save_persp
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    raw_convert = save_video.parent / ("draw_raw_" + Path(input_video).stem + ".mp4")
    out = cv2.VideoWriter(save_video, fourcc, fps, (im_shape[1], im_shape[0]))
    out_draw = cv2.VideoWriter(raw_convert, fourcc, fps, (im_shape[1], im_shape[0]))
    
    all_landmarks = []
    frame_idx = 0
    draw_flag = True
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            timestamp_ms = int(frame_idx * 1000 / fps)
            
            if frame_idx == 7497:
                print(f"frame_idx = {frame_idx}, num of landmarks: {len(all_landmarks)}")
            result = estimator(to_mp_image(frame), timestamp=timestamp_ms)
            
            frame_landmarks = {
                "frameidx": frame_idx
                }
            
            # base landmarks frames
            if not result: # no one in frame or almost landmarks with low visibility.
                frame_idx += 1
                # frame_landmarks["frameidx"] = frame_idx
                frame_landmarks.update({'project_landmarks': None})
                frame_landmarks.update({'angles': (None, None, None)})
                all_landmarks.append(frame_landmarks)
                out_draw.write(frame)
                out.write(frame)
                continue
            for key, values in result.items():
                if key in frame_landmarks.keys():
                    frame_landmarks[key] = copy.deepcopy(values)
                else:
                    frame_landmarks.update({key: values})
            
            projected_frame = copy.deepcopy(frame)
            
            if draw_flag and result:
                draw(frame, result['raws'].pose_landmarks[0])
                cv2.namedWindow("Pose Landmarks", cv2.WINDOW_AUTOSIZE)
                cv2.imshow("Pose Landmarks", frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
                    cap.release()
                    out.release()
                    out_draw.release()
                    break
            out_draw.write(frame)
            frame_landmarks.update({"frameidx": frame_idx})
            
            # //////////////////////////////////////////////////////////////////////////////////////////////
            human_pose.solve_pose(result, [11, 12, 23, 24])
            projected_points = human_pose.ortho_project(result) # normalized
            frame_landmarks.update({'project_landmarks': projected_points})
            frame_landmarks.update({'angles': (human_pose.roll, human_pose.yaw, human_pose.pitch)})
            all_landmarks.append(frame_landmarks)
            frame_idx += 1

            
            if draw_flag and result:
                land_marks = ndarray_to_pose_landmark(frame_landmarks['project_landmarks'], frame_landmarks['raws'].pose_landmarks[0], im_shape)
                draw(projected_frame, land_marks, color=(0,0,255))
                cv2.namedWindow("Re-projected Landmarks", cv2.WINDOW_AUTOSIZE)
                cv2.imshow("Re-projected Landmarks", projected_frame)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC 退出
                    cap.release()
                    out.release()
                    out_draw.release()
                    break
            out.write(projected_frame)
            
            if frame_idx == total: # all frames are detected.
                break
    finally:
        cap.release()
        out.release()
        out_draw.release()
        if draw:
            cv2.destroyAllWindows()
    
    return all_landmarks

if __name__ == '__main__':    
    cfg_file = Path().cwd().resolve() / 'landmarks/cfg_model.yaml'
    video_file = r"F:\test_data\20261204\ces_viewpoints\IMG_3101.MOV"
    store_dir = Path(video_file).parent / ("saved_" + Path(video_file).stem + ".mp4")
    result = test(video_file, store_dir, cfg_file)
    store_data = store_dir.with_suffix(".json")
    serial_to_json(store_data, result)
    
    
