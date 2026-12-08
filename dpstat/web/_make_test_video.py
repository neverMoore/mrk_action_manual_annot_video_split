"""
生成用于测试 Web 界面的视频（用 test/ 下的真实人像图片循环合成）。

    python dpstat/web/_make_test_video.py
    -> dpstat/web/uploads/_test_squat.mp4

注意
----
1. 必须用**真实人像图片**：程序画的简笔骨架 MediaPipe 检测不到，结果全为 null。
2. 必须输出 **H.264** 编码：浏览器 <video> 不支持 OpenCV 默认的 mp4v(FMP4)，
   那会导致「能加载但无法播放」。这里先用 OpenCV 写临时文件，再用 ffmpeg 转 H.264。
"""

import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np

_WEB = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(os.path.dirname(_WEB))
sys.path.insert(0, _ROOT)

W, H = 640, 480
FPS = 30
NUM_FRAMES = 120
OUT = os.path.join(_WEB, "uploads", "_test_squat.mp4")

SRC_IMAGES = [
    os.path.join(_ROOT, "test", "000000017905.jpg"),
    os.path.join(_ROOT, "test", "000000025057.jpg"),
    os.path.join(_ROOT, "test", "000000051314.jpg"),
]


def find_ffmpeg() -> str:
    """优先用 PATH 中的 ffmpeg，其次尝试常见安装位置。"""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in (
        r"D:\Program Files\ffmpeg-8.0.1-full_build\bin\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
    ):
        if os.path.exists(cand):
            return cand
    raise FileNotFoundError("未找到 ffmpeg，请安装后加入 PATH 或修改 find_ffmpeg()")


def collect_images() -> list:
    imgs = []
    for p in SRC_IMAGES:
        if os.path.exists(p):
            img = cv2.imread(p)
            if img is not None:
                imgs.append(cv2.resize(img, (W, H)))
    return imgs


def write_raw(imgs, path: str) -> None:
    """用 OpenCV 写出原始帧（编码无所谓，后面会转）。"""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, FPS, (W, H))
    if not writer.isOpened():
        raise RuntimeError("无法创建视频写入器")
    for i in range(NUM_FRAMES):
        base = imgs[(i // 20) % len(imgs)].copy()
        # 轻微上下平移，制造一点"运动"
        shift = int(18 * np.sin(2 * np.pi * i / NUM_FRAMES))
        M = np.float32([[1, 0, 0], [0, 1, shift]])
        writer.write(cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REPLICATE))
    writer.release()


def transcode_h264(src: str, dst: str) -> None:
    """转 H.264 + yuv420p + faststart，保证浏览器可播放。"""
    ffmpeg = find_ffmpeg()
    cmd = [
        ffmpeg, "-y", "-i", src,
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        dst,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg 转码失败：\n{proc.stderr[-800:]}")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)

    imgs = collect_images()
    if not imgs:
        print("未找到可用人像图片（test/ 目录），无法生成测试视频")
        return

    tmp_fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(tmp_fd)
    try:
        write_raw(imgs, tmp_path)
        transcode_h264(tmp_path, OUT)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

    # 校验编码
    cap = cv2.VideoCapture(OUT)
    fourcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    code = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
    cap.release()

    size_kb = os.path.getsize(OUT) // 1024
    print(f"已生成: {OUT}")
    print(f"编码 {code} | 帧数 {NUM_FRAMES} | fps {FPS} | 尺寸 {W}x{H} | {size_kb}KB")
    if code.lower() not in ("h264", "avc1"):
        print("警告：编码不是 H.264，浏览器可能无法播放！")


if __name__ == "__main__":
    main()
