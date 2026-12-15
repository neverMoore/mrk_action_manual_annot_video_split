"""
fitness video annotations parse.
"""

import re
import chardet
import json
from datetime import date
from pathlib import Path
import warnings
import copy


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


def extract_data(json_file)->dict:
    p = Path(json_file)
    with open(p, "rb") as fp:
        raw = fp.read()
    result = chardet.detect(raw)
    encoding = result['encoding'] or "utf-8"
    data = json.loads(raw.decode(encoding))
    return data

def index_in_range(inner_start, inner_end, out_start, out_end):
    if inner_start >= out_start and inner_end <= out_end:
        return True
    else:
        return False
    
class ParseAnnotation:
    def __init__(self, annot_file, video_file=None):
        # self.kwargs = kwargs
        p = Path(annot_file)
        self._json_file = Path(annot_file)
        if video_file is None:
            names = p.stem.split('_')
            self._video_file = p.parent / (names[1]+'_'+names[2]+".mp4")
        else:
            self._video_file = video_file
            
        self.data = {}
        self.video_infos = {}
        self.annot_infos = {}
        self.fitness = {}
    @property
    def video_file(self):
        return self._video_file
    @video_file.setter
    def video_file(self, video_file):
        self._video_file = video_file
    @property
    def annot_file(self):
        return self._json_file
    @annot_file.setter
    def annot_file(self, json_file):
        self._json_file = json_file
        
    def parse(self, file=None):
        if file is None:
            file = self._json_file
        p = Path(file)
        if p.exists():
            data = extract_data(p)
            self.data = data
        print(f"number of actions: {len(self.data["actions"])}")
        print(f"number of actions: {len(self.data["events"])}")
        
        self.annot_infos["format"] = self.data.get("format", None)
        self.annot_infos['version'] = self.data.get('version', 1.0)
        self.annot_infos['date'] = self.data.get('exported_at', date.today())
        self.annot_infos['mode'] = self.data.get("mode", "")
        self.video_infos["video"] = self.data.get("video", None)
        self.video_infos['trim'] = self.data.get('trim', None)
        self.video_infos['dual_view'] = self.data.get('dual_view', False)
        
        actions =  self.data.get('actions', [])
        events = self.data.get('events', [])
        summary = self.data.get('summary', {})
        if len(actions) != summary.get("valid_action_count", 0):
            warning = RuntimeWarning("actions does not equal valid_actions_count: %d vs. %d" % 
                                     (len(actions), summary.get('valid_action_count', 0)))
            warnings.warn(warning)
        if len(events) != summary.get('event_count', 0):
            warning = RuntimeWarning("evnets does not equal evnet_count: %d vs. %d" % 
                                     (len(events), summary.get('event_count', 0)))
            warnings.warn(warning)
        
        self.fitness = []
        fitness_type = set()
        abnormal = set()

        for act in actions:
            rep = {
                "name":None,
                "range":tuple(),
                "action":"",
                "label":None,
                "event":0
            }
            
            rep["name"] = act["name"]
            rep["range"] = act["frame_range"]
            start_frame_index, end_frame_index = act["frame_range"]
            for evt in events:
                act_name = evt["label"]
                start_evt_index = evt["start_frame"]
                end_evt_index = evt["end_frame"]

                if start_evt_index > end_frame_index:
                    break
                if not index_in_range(start_evt_index, end_evt_index, start_frame_index, end_frame_index):
                    continue
                
                rep['event'] = start_evt_index
                if '-' in act_name:
                    parts = act_name.split('-')
                    abnormal.update(parts)
                    rep['label'] = [parts]
                else:
                    rep['action'] = act_name
                    fitness_type.add(act_name)
                    rep['label'] = None
                self.fitness.append(copy.deepcopy(rep))

        return self.fitness
    
    


if __name__ == "__main__":
    # data = parse_annotation(r"E:\00projects\mediapip\CES动作示例&标注log\侧平举错误_summary_log.txt")
    # print("视频文件:", data["video_file"])
    # print("总帧数:", data["total_frames"])
    # print("头部裁切:", data["head_cut_frames"])
    # print("尾部裁切:", data["tail_cut_frames"])
    # print("有效帧数:", data["valid_frames"])
    # print("动作数量:", len(data["actions"]))
    # print("事件数量:", len(data["events"]))

    # for a in data["actions"][:3]:
    #     print(a)

    # for e in data["events"][:3]:
    #     print(e)
    
    ##
    ## new annotated file
    annot_file = "tools/visual_coach_20261211154145_summary_log.json"
    # video_file = r"E:\00projects\mediapip\coach_20261211154145.MP4"
    # store_dir = r"E:\00projects\mediapip\coach"
    parser = ParseAnnotation(annot_file)
    parser.parse()
    
    print("Running over!")
    