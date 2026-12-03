"""
"""
from pathlib import Path
import shutil
import tempfile
import cv2


def open_video(video_path:str | Path):
    p = Path(video_path)
    if not p.exists():
        print("文件不存在:", video_path)
        return None

    # 先直接尝试打开
    cap = cv2.VideoCapture(str(p))
    if cap.isOpened():
        return cap

    # 失败后复制到临时英文路径再打开
    tmp_dir = tempfile.mkdtemp()
    tmp_path = Path(tmp_dir) / p.name.encode("utf-8").hex() + p.suffix
    shutil.copy2(p, tmp_path)

    cap = cv2.VideoCapture(str(tmp_path))
    if not cap.isOpened():
        print("视频仍无法打开:", video_path)
        return None
    # 记录临时文件，后面可以删除
    cap._tmp_path = tmp_path
    return cap

def release_video(cap: cv2.VideoCapture | None) -> None:
    if cap is None:
        return

    tmp = getattr(cap, "_tmp_path", None)
    cap.release()

    if tmp and Path(tmp).exists():
        Path(tmp).unlink()

def get_video_base_info(cap)->dict:
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    return {"frames":total, "fps":fps, "height":h, "width":w}
if __name__ == '__main__':
        
    video = r"E:\00projects\mediapip\CES动作示例&标注log\侧平举错误.MOV"
    cap = open_video(video)
    print(get_video_base_info(cap))
    release_video(cap)