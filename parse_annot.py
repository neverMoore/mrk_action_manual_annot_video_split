import re
from pathlib import Path


def detect_encoding(path: str | Path) -> str:
    """尝试 UTF-8，失败则回退 GBK。"""
    p = Path(path)
    for enc in ("utf-8", "gbk"):
        try:
            p.read_text(encoding=enc)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"无法识别编码: {path}")


def parse_annotation(path: str | Path) -> dict:
    p = Path(path)
    encoding = detect_encoding(p)
    text = p.read_text(encoding=encoding)

    result: dict = {
        "video_file": None,
        "total_frames": None,
        "head_cut_frames": None,
        "tail_cut_frames": None,
        "valid_frames": None,
        "actions": [],
        "events": [],
    }

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        # 视频文件
        if line.startswith("# 视频文件:"):
            result["video_file"] = line.split(":", 1)[1].strip()
            continue

        # 裁切信息
        if line.startswith("# 裁切信息:"):
            m_total = re.search(r"总帧数\s*(\d+)", line)
            m_head = re.search(r"头部裁切:\s*(\d+)", line)
            m_tail = re.search(r"尾部裁切:\s*(\d+)", line)
            m_valid = re.search(r"有效总帧数:\s*(\d+)", line)

            if m_total:
                result["total_frames"] = int(m_total.group(1))
            if m_head:
                result["head_cut_frames"] = int(m_head.group(1))
            if m_tail:
                result["tail_cut_frames"] = int(m_tail.group(1))
            if m_valid:
                result["valid_frames"] = int(m_valid.group(1))
            continue

        # 动作标注段
        m_action = re.match(
            r"\[(\d+)\s*-\s*(\d+)\]\s*(.*)", line
        )
        if m_action:
            start_frame = int(m_action.group(1))
            end_frame = int(m_action.group(2))
            label = m_action.group(3).strip()
            result["actions"].append(
                {
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "label": label,
                }
            )
            continue

        # 事件标注段
        m_event = re.match(r"\[(\d+(?:\s*-\s*\d+)?)\]\s*(.*)", line)
        if m_event:
            frame_range = m_event.group(1).strip()
            desc = m_event.group(2).strip().rstrip("；").rstrip(";")

            if "-" in frame_range:
                parts = frame_range.split("-", 1)
                start_frame = int(parts[0].strip())
                end_frame = int(parts[1].strip())
            else:
                start_frame = int(frame_range)
                end_frame = start_frame

            result["events"].append(
                {
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "description": desc,
                }
            )
            continue

    return result


if __name__ == "__main__":
    data = parse_annotation(r"E:\00projects\mediapip\CES动作示例&标注log\侧平举错误_summary_log.txt")

    print("视频文件:", data["video_file"])
    print("总帧数:", data["total_frames"])
    print("头部裁切:", data["head_cut_frames"])
    print("尾部裁切:", data["tail_cut_frames"])
    print("有效帧数:", data["valid_frames"])
    print("动作数量:", len(data["actions"]))
    print("事件数量:", len(data["events"]))

    for a in data["actions"][:3]:
        print(a)

    for e in data["events"][:3]:
        print(e)