"""
"""

import re
import numpy as np
import cv2
import imageio
from pathlib import Path
import argparse
import tqdm
import tempfile
import shutil

from parse_annot import parse_annotation
from open_video import open_video, release_video, get_video_base_info

def glob_data(file_dir:str)->list:
    file_dir = Path(file_dir)
    if not file_dir.exists():
        raise RuntimeWarning("Input directory: {} does not exists".format(file_dir))
        return None
    files = list(file_dir.glob("*"))
    mov_files, annot_files = [],[]
    for file in files:
        if file.suffix in ['.MOV', '.mov']:
            mov_files.append(file)
        elif file.suffix in ['.TXT', '.txt']:
            annot_files.append(file)
    file_matchs = dict()
    for annot in annot_files:
        annot_name_parts = annot.name.split('_')
        mov_f = annot.parent / (annot_name_parts[0] + '.MOV')
        if mov_f.exists():
            file_matchs.update({mov_f: annot})
        else:
            mov_f = annot.parent / (annot_name_parts[0] + '.mov')
            file_matchs.update({mov_f: annot})
    return file_matchs



def split_actions(video, annot, store_dir):
    if not Path(video).exists():
        raise RuntimeWarning("video file do not exists: {}".format(video))
    if not Path(annot).exists():
        raise RuntimeWarning("annotation file do not exists: {}".format(annot))
    
    video = Path(video)
    annot_data = parse_annotation(annot)
    actions = annot_data.get("actions", [])
    if not actions:
        print("annotation has no actions: {}".format(annot))
        return

    # 头部裁切帧数：标注帧号已按裁切起点归零映射为 1 ~ N
    # 即 标注帧号 f (1-indexed) 对应原视频第 (head_cut + f) 帧 (1-indexed)
    head_cut = annot_data.get("head_cut_frames") or 0

    cap = open_video(video)
    if cap is None:
        raise RuntimeWarning("cannot open video: {}".format(video))

    video_info = get_video_base_info(cap)
    fps = video_info["fps"] if video_info["fps"] and video_info["fps"] > 0 else 25.0
    width = video_info["width"]
    height = video_info["height"]
    total_frames = video_info["frames"]
    
    store_dir = Path(store_dir) / video.stem
    store_dir.mkdir(parents=True, exist_ok=True)
    
    in_tag = cv2.VideoWriter_fourcc(*"mp4v")
        
    try:
        for idx, action in enumerate(actions):
            start_frame = action["start_frame"]
            end_frame = action["end_frame"]
            label = str(action.get("label", "")).strip() or "action"
    
            # 标注帧号 -> 原视频 0-indexed 帧索引
            start_idx = head_cut + start_frame - 1
            end_idx = head_cut + end_frame - 1

            if end_idx < 0 or start_idx >= total_frames:
                print("[skip] {} 帧范围越界: [{}, {}]".format(label, start_frame, end_frame))
                continue
            start_idx = max(start_idx, 0)
            end_idx = min(end_idx, total_frames - 1)

            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

            safe_label = re.sub(r'[\\/:*?"<>|]', "_", label)
            out_path = store_dir / "{:03d}_{}_{}_{}.mp4".format(
                idx + 1, safe_label, start_frame, end_frame
            )
            writer = cv2.VideoWriter(
                str(out_path), in_tag, fps, (width, height)
            )
            if not writer.isOpened():
                print("[error] cannot open writer: {}".format(out_path))
                continue

            cur = start_idx
            while cur <= end_idx:
                ret, frame = cap.read()
                if not ret:
                    break
                # 尺寸兜底，保证与 writer 配置一致
                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))
                writer.write(frame)
                cur += 1

            writer.release()
            print("[done] {} -> {} ({} 帧)".format(
                label, out_path.name, end_idx - start_idx + 1
            ))
    finally:
        release_video(cap)




if __name__ == '__main__':
    file_dir = r'E:\00projects\mediapip\CES动作示例&标注log'
    glob_data(file_dir)

    video = r"E:\00projects\mediapip\CES动作示例&标注log\侧平举错误.MOV"
    cap = open_video(video)
    release_video(cap)


    # test split_actions
    file_matchs = glob_data(file_dir)
    print("匹配到的视频-标注对:")
    for v, a in file_matchs.items():
        print("  ", v.name, "<->", a.name)

    # 输出目录
    store_dir = r"E:\00projects\mediapip\action_seq"
    # store_dir = Path(tempfile.mkdtemp(prefix="split_actions_"))
    print("输出目录:", store_dir)
    if isinstance(store_dir, str):
        store_dir = Path(store_dir)

    # 逐个进行动作切分
    for mov_f, annot_f in file_matchs.items():
        print("\n==== 处理: {} ====".format(mov_f.name))
        split_actions(video=mov_f, annot=annot_f, store_dir=store_dir)

    # 展示结果
    print("\n切分结果:")
    for sub in sorted(store_dir.glob("*")):
        if sub.is_dir():
            print("[{}]".format(sub.name))
            for mp4 in sorted(sub.glob("*.mp4")):
                print("   ", mp4.name, "size={} bytes".format(mp4.stat().st_size))
