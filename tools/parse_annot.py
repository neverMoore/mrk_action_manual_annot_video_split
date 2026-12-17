"""
fitness video annotations parse.
dirty for various annotated format changing every-time.
"""

import re
import json
import warnings
import copy
from datetime import date
from pathlib import Path
import chardet

def detect_encoding(path: str | Path) -> str:
    """尝试 UTF-8，失败则回退 GBK。"""
    p = Path(path)
    for enc in ("utf-8", "utf-8-sig", "gbk"):
        try:
            p.read_text(encoding=enc)
            return enc
        except (UnicodeDecodeError, UnicodeError):
            continue
    raise ValueError(f"无法识别编码: {path}")

def parse_annotation(path: str | Path) -> dict:
    """
    path: annotation file path, type of str or Path
    return:
        return the parsed result and format is using dict
    """
    
    p = Path(path)
    encoding = detect_encoding(p)
    text = p.read_text(encoding=encoding)

    result: dict = {
        "name": None,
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
        if line.startswith("\ufeff"):
            line = line[1:]
        if line.startswith("# 视频文件:"):
            result["name"] = line.split(":", 1)[1].strip()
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
            if label.startswith("Rep"):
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
    return result

def extract_data(json_file)->dict:
    p = Path(json_file)
    with open(p, "rb") as fp:
        raw = fp.read()
    result = chardet.detect(raw)
    encoding = result['encoding'] or "utf-8"
    data = json.loads(raw.decode(encoding))
    return data
def extract_data_from_vanno(vanno_file)->dict:
    data = {}
    p = Path(vanno_file)
    if not p.exists():
        warning = RuntimeWarning("check: %s exist?" %p )
        warnings.warn(warning)
        return data
    with open(p, 'rb') as fp:
        raw = fp.read()
    result = chardet.detect(raw)
    encoding = result['encoding'] or "utf-8"
    data = json.loads(raw.decode(encoding))
    return data
    
class ParseAnnotation:
    def __init__(self, annot_file):
        # self.kwargs = kwargs
        p = Path(annot_file)
        self._json_file = Path(annot_file)
            
        self.data = {} # store raw parsed data.
        self.annot = {
            "meta":{
                "format":[],
                "version": [],
                "date":[],
                "mode": [],
                "author": [],
                "e-mail": []
                },
            "video":{
                "name": "",
                "date": "",
                "width": "",
                "height": "",
                "rotation": "",
                "fps": 30,
                "total_frames": 0,
                "dual_view": False,
                "matched_dual": "",
                "valid_frames": 0,
                "valid_start_frame": 0,
                "valid_end_frame": 0
                },
            "fitness":{}
            }
    @property
    def annot_file(self):
        return self._json_file
    @annot_file.setter
    def annot_file(self, json_file):
        self._json_file = json_file
    
    def _process_annotations(self, file_ext=".json"):
        if file_ext == ".json":
            return self._json_type_file()
        elif file_ext == ".txt": # txt first issue
            return self._txt_type_file()
        elif file_ext == ".vanno":
            return self._vanno_type_file()
    
    def _txt_type_file(self):
        self.annot["meta"].update({"format": self.data.get("format", None)})
        self.annot["meta"].update({"version": self.data.get("version", None)})
        self.annot["meta"].update({"date": self.data.get("date", str(date.today()))})
        self.annot["meta"].update({"mode": self.data.get("mode", None)})
        self.annot["meta"].update({"author": self.data.get("author", "Ding Guan Hong")})
        self.annot["meta"].update({"e-mail": self.data.get("e-mail", "")})
        #

        self.annot["video"].update({"name": self.data.get("name", "")})
        if not self.data.get("name", False):
            name = self._json_file.with_suffix(".MOV").name
            self.annot["video"]["name"] = name
        # almost default.
        self.annot["video"].update({"date": self.data.get("exported_at", str(date.today()))})
        self.annot["video"].update({"width": self.data.get("width", 1280)})
        self.annot["video"].update({"height": self.data.get("height", 720)})
        self.annot["video"].update({"rotation": self.data.get("rotation", 0)})
        self.annot["video"].update({"fps": self.data.get("fps", 30)})
        # 
        self.annot["video"].update({"total_frames": self.data.get("total_frames", -1)})
        self.annot["video"].update({"dual_view": self.data.get("dual_view", False)})
        self.annot["video"].update({"matched_dual": self.data.get("mathed_video", "")})

        self.annot["video"].update({"valid_frames": self.data.get("valid_frames", self.annot["video"]["total_frames"])})
        self.annot["video"].update({"valid_start_frame": self.data.get("head_cut_frames", 0)})
        self.annot["video"].update({"valid_end_frame": self.data.get("tail_cut_frames", self.annot["video"]["total_frames"])})
        
        fitness = []
        abnormal = set()

        for act in self.data["actions"]:
            rep = {
                    "name":None,
                    "range":tuple(),
                    "action":"",
                    "label":None,
                    "event":0
                }
            start_frame = act["start_frame"]
            end_frame = act["end_frame"]
            rep["action"] = act.get('name', "")
            rep["name"] = act["label"]
            rep["range"] = [start_frame, end_frame]
           
            aids_set = range(start_frame, end_frame)
            for evt in self.data["events"]:
                evt_start_frame = evt["start_frame"]
                evt_end_frame = evt["end_frame"]
                label = evt["description"].split()
                abnormal.update(label)
                eids_set = range(evt_start_frame, evt_end_frame)
                interset= set(eids_set) & set(aids_set)
                if len(interset) > 0:
                    rep["label"] = label
                    rep["event"] = [evt_start_frame, evt_end_frame]
            fitness.append(rep)           
            
        self.annot["fitness"] = fitness
        return fitness
  
    def _json_type_file(self):
        self.annot["meta"].update({"format": self.data.get("format", None)})
        self.annot["meta"].update({"version": self.data.get("version", None)})
        self.annot["meta"].update({"date": self.data.get("date", str(date.today()))})
        self.annot["meta"].update({"mode": self.data.get("mode", None)})
        self.annot["meta"].update({"author": self.data.get("author", "Ding Guan Hong")})
        self.annot["meta"].update({"e-mail": self.data.get("e-mail", "")})
        #
        video = self.data.get("video",{})
        self.annot["video"].update({"name": video.get("name", "")})
        self.annot["video"].update({"date": video.get("exported_at", str(date.today()))})
        self.annot["video"].update({"width": video.get("width", 1280)})
        self.annot["video"].update({"height": video.get("height", 720)})
        self.annot["video"].update({"rotation": video.get("rotation", 0)})
        self.annot["video"].update({"fps": video.get("fps", 30)})
        self.annot["video"].update({"total_frames": video.get("original_total_frames", -1)})
        self.annot["video"].update({"dual_view": self.data.get("dual_view", False)})
        self.annot["video"].update({"matched_dual": self.data.get("mathed_video", "")})
        #
        trim = self.data.get("trim", {})        
        self.annot["video"].update({"valid_frames": trim.get("valid_total_frames", self.annot["video"]["total_frames"])})
        self.annot["video"].update({"valid_start_frame": trim.get("head_trimmed_frames", 0)})
        self.annot["video"].update({"valid_end_frame": trim.get("trim_out", self.annot["video"]["total_frames"])})
                
        actions =  self.data.get('actions', [])
        events = self.data.get('events', [])
        summary = self.data.get('summary', {})
        if len(actions) != summary.get("valid_action_count", 0):
            warning = RuntimeWarning("actions does not equal valid_actions_count: %d vs. %d" % 
                                        (len(actions), summary.get('valid_action_count', 0))
                                    )
            warnings.warn(warning)
        if len(events) != summary.get('event_count', 0):
            warning = RuntimeWarning("evnets does not equal evnet_count: %d vs. %d" % 
                                        (len(events), summary.get('event_count', 0))
                                    )
            warnings.warn(warning)
                
        fitness = []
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
            aids_set = set(range(start_frame_index, end_frame_index))
            for evt in events:
                act_name = evt["label"]
                start_evt_index = evt["start_frame"]
                end_evt_index = evt["end_frame"]

                eids_set = set(range(start_evt_index, end_evt_index))
                if len(eids_set)==0:
                    eids_set.add(start_evt_index)
                interset = eids_set & aids_set
                if len(interset) == 0:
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
            fitness.append(copy.deepcopy(rep))
        self.annot["fitness"] = fitness
        return fitness

    def _vanno_type_file(self):
        self.annot["meta"].update({"format": self.data.get("format", "")})
        self.annot["meta"].update({"version": self.data.get("version", None)})
        self.annot["meta"].update({"date": self.data.get("save_at", str(date.today()))})
        self.annot["meta"].update({"mode": self.data.get("view_mode", None)})
        self.annot["meta"].update({"author": self.data.get("author", "Ding Guan Hong")})
        self.annot["meta"].update({"e-mail": self.data.get("e-mail", "")})
        # 
        video = self.data.get("video",{})
        self.annot["video"].update({"name": video.get("file_name", "")})
        self.annot["video"].update({"date": video.get("exported_at", str(date.today()))})
        self.annot["video"].update({"width": video["meta"].get("width", 1280)})
        self.annot["video"].update({"height": video["meta"].get("height", 720)})
        self.annot["video"].update({"rotation": video["meta"].get("rotation", 0)})
        self.annot["video"].update({"fps": video["meta"].get("fps", 30)})
        self.annot["video"].update({"total_frames": video["meta"].get("total_frames", -1)})
        self.annot["video"].update({"dual_view": self.data.get("dual_view", False)})
        self.annot["video"].update({"matched_dual": self.data.get("mathed_video", "")})
        #
        annotations = self.data.get("annotations", {})        
        self.annot["video"].update({"valid_frames": annotations.get("valid_total_frames", self.annot["video"]["total_frames"])})
        self.annot["video"].update({"valid_start_frame": annotations.get("trim_in", 0)})
        self.annot["video"].update({"valid_end_frame": annotations.get("trim_out", self.annot["video"]["total_frames"])})
        
        actions = annotations["actions"]
        events = annotations["events"]
        events_presets = annotations["event_presets"]
        action_names = annotations["action_names"]

        fitness = []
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
            start_ind = act["start_frame"]
            end_ind = act["end_frame"]
            rep["range"] = [start_ind, end_ind]
            act_range = set(range(start_ind, end_ind+1))
            for evt in events:
                ev_start_ind = evt["start_frame"]
                ev_end_ind = ev_start_ind+1 if not evt["end_frame"] else evt["end_frame"]
                ev_range = set(range(ev_start_ind, ev_end_ind))
                interset = ev_range & act_range
                if len(interset) > 0:
                    rep["action"] = evt["action_name"]
                    rep["label"] = evt["label"]
                    rep["event"] = evt["start_frame"]
            fitness.append(rep)
        self.annot["fitness"] = copy.deepcopy(fitness)
        return fitness
        



    def parse(self, file=None):
        if file is None:
            file = self._json_file
        p = Path(file)
        if p.exists() and p.suffix in [".json",".JSON"]: # json type
            data = extract_data(p)
        elif p.exists() and p.suffix in ['.txt', '.TXT']: # txt type
            data = parse_annotation(p)
        elif p.exists() and p.suffix in ['.vanno', '.VANNO']:
            data = extract_data_from_vanno(p)
        self.data = data
        
        fitness = self._process_annotations(p.suffix)
        self.annot.update({"fitness": fitness})
        return self.annot
    


if __name__ == "__main__":
    file_txt = "tools/飞鸟_summary_log.txt"
    ## new annotated file
    annot_file = "tools/visual_coach_20261211154145_summary_log.json"
    vanno_file = "tools/IMG_3354.vanno"
    # parser = ParseAnnotation(file_txt)
    # parser = ParseAnnotation(annot_file)
    parser = ParseAnnotation(vanno_file)
    parser.parse()
    
    print("Running over!")
    