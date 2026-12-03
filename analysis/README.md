# analysis —— 基于关键点的健身动作分析

对 `estimating.estimate_landmarks()` 输出的 landmark 序列做运动学分析，
并完成健身打分。所有 landmark 为 MediaPipe Pose 的 33 点，shape `(33, 3)`：
`x, y` 归一化到 `[0,1]`（y 向下为正），`z` 为相对深度。

## 目录结构

| 文件 | 说明 |
| --- | --- |
| `landmarks.py` | 33 个关键点索引、名称（中/英）、骨骼连接、关节定义 |
| `kinematics.py` | 位置 / 角度 / 速度 / 角速度 / 加速度 / 角加速度 / 躯干姿态 / 对称性 |
| `features.py` | 打分用高层特征：关节 ROM、角度统计、速率统计、动作计数 |
| `scoring.py` | 可配置打分器：`ScoringProfile` → `ScoreReport`，内置动作模板 |
| `demo.py` | 完整示例（合成数据 / 视频 / 图像三种模式） |

## 处理思路

整体是一条“**关键点 → 时序清洗 → 运动学量 → 高层次特征 → 规则打分**”的流水线，
每一层只依赖上一层，便于单独替换（例如换打分器而不动 kinematics）。

```
┌──────────────────────────────────────────────────────────────────┐
│ 视频 / 图像                                                       │
└───────────────┬──────────────────────────────────────────────────┘
                │  estimating.estimate_landmarks()   (MediaPipe Pose)
                ▼
      seq: List[Optional[(33,3)]]        每帧 33 个归一化关键点 / None
                │
                ▼
┌──────────────────────────────────────────────────────────────────┐
│ ① kinematics.to_array()       None → NaN，堆成 (T, 33, 3)         │
│ ② kinematics.valid_mask()     标记有效帧，保留帧序号对齐          │
│ ③ kinematics.fill_missing()   沿时间线性插值填补缺失点            │
│ ④ kinematics.smooth()         Savitzky-Golay（无 scipy 退化为均值）│
└───────────────┬──────────────────────────────────────────────────┘
                ▼
┌──────────────────────────────────────────────────────────────────┐
│ ⑤ 运动学量（逐帧）                                                │
│    角度      joint_angle_series / all_joint_angles                │
│    角速度    joint_angular_velocity  (角度的梯度)                 │
│    角加速度  joint_angular_acceleration                           │
│    速度      landmark_velocity / landmark_speed                   │
│    加速度    landmark_acceleration                                │
│    姿态      torso_inclination / torso_rotation                   │
│    对称      symmetry_score                                       │
│    ------ 以上由 analyze_sequence() 一次性打包返回 ------         │
└───────────────┬──────────────────────────────────────────────────┘
                ▼
┌──────────────────────────────────────────────────────────────────┐
│ ⑥ features.extract_features()   时序 → 标量（打分可用的摘要）     │
│    joint_angle_summary  每关节 mean/max/min/rom/std               │
│    speed_summary        每关键点 mean/max/std                     │
│    torso_inclination/rotation/symmetry 的统计块                   │
│    activity（全身平均速率）、motion_range（平均 ROM）             │
│    rep_count_from_angle()  周期性动作计数                         │
└───────────────┬──────────────────────────────────────────────────┘
                ▼
┌──────────────────────────────────────────────────────────────────┐
│ ⑦ scoring.score_features() / ExerciseScorer                       │
│    ScoringProfile(评分项) → MetricRule(指标+理想区间+容差)        │
│    → ItemResult(项得分) → ScoreReport(总分 + 等级)                 │
└──────────────────────────────────────────────────────────────────┘
```

### 每个阶段的处理要点

**① 结果对齐（`to_array`）**
`estimate_landmarks` 在未检测到人体时返回 `None`。若直接过滤掉会导致运动量
时间轴错位（速度被算快）。这里把 `None` 帧填成 `NaN` 并**保留帧位置**，
保证差分时 `t` 与真实时间一致。

**② 有效帧掩码（`valid_mask`）**
记录哪些帧本来是有效的，供最后一步把无效帧的分析结果重新置回 `NaN`，
避免插值/平滑产生的“假数据”被当作真实结果参与打分。

**③ 缺失填补（`fill_missing`）**
对每个关键点的每个坐标维度沿时间做线性插值（单点缺失则复制相邻值）。
只用于“喂给差分器”，不改变帧数与时间戳。

**④ 平滑（`smooth`）**
MediaPipe 单帧关键点有抖动，直接差分会让速度 / 角速度噪声极大。
默认用窗口 5、2 阶的 Savitzky-Golay（保形，不明显削峰）；未安装 scipy 时
退化为同尺寸滑动平均。窗口会自动截断到合法奇数且不超过序列长度。

**⑤ 运动学计算（`analyze_sequence`）**
所有微分都用 `np.gradient(values, dt, axis=0)`，即中心差分（首尾为单边差分），
`dt = 1/fps`。角度由三点 `(上游, 顶点, 下游)` 的向量夹角得到，天然范围 `[0,180]`。
躯干姿态用「肩中点 → 髋中点」向量与竖直方向比较；对称性用左右同名关节角之差取平均。

**⑥ 特征提取（`extract_features`）**
把 `(T,)` 的时序压缩成标量：ROM = `max - min`（活动范围），`std` 用来表达
“稳定性/顺滑度”，`activity` 用全身关键点速率的均值表达“运动量”。
所有统计对 `NaN` 安全（全 `NaN` 返回 `NaN`，打分时按 0 分处理）。

**⑦ 打分（`score_features`）**
两层加权：`MetricRule` 加权 → 评分项分数；评分项加权 → 总分。
单项指标落在理想区间得 100 分，越界后按 `tolerance` 线性衰减到 0。

## 调用流程（按代码执行顺序）

```text
estimate_landmarks(source)                       # estimating.py，输出 seq
        │
        ▼
analyze_sequence(seq, fps, use_3d=False, smooth_window=5)
        ├─ to_array(seq)                         # (T,33,3)，None→NaN
        ├─ valid_mask(raw)                       # (T,) bool
        ├─ fill_missing(raw)                     # 插值补齐
        ├─ smooth(filled, window)                # 去抖
        ├─ all_joint_angles(smoothed)            # {关节: (T,)} 角度
        ├─ _gradient_over_time ×2                # 角速度、角加速度
        ├─ all_landmark_speeds / landmark_velocity
        ├─ torso_inclination / torso_rotation
        ├─ symmetry_score(angles)
        └─ 无效帧结果回填 NaN
        │
        ▼
extract_features(analysis)
        ├─ summarize_joint_angles(angles)        # mean/max/min/rom/std
        ├─ summarize_speeds(speeds)              # mean/max/std
        ├─ stat_block(torso_inclination / torso_rotation / symmetry)
        └─ activity, motion_range
        │
        ▼
score_features(features, profile)
        └─ ExerciseScorer(get_profile(profile)).score(features)
                └─ ScoreReport(total_score, level, items[])
```

### 中间结果的 shape 与类型速查

| 名称 | 类型 / shape | 说明 |
| --- | --- | --- |
| `seq` | `List[Optional[ndarray]]`，元素 `(33,3)` | `estimate_landmarks` 输出 |
| `raw` | `(T, 33, 3) float32` | `to_array` 结果，缺失为 `NaN` |
| `valid_mask` | `(T,) bool` | 该帧是否原始有效 |
| `angles[joint]` | `(T,) float` | 关节内角，度，无效帧 `NaN` |
| `angular_velocity[joint]` | `(T,) float` | 度/秒 |
| `angular_acceleration[joint]` | `(T,) float` | 度/秒² |
| `speeds[landmark]` | `(T,) float` | 归一化单位/秒 |
| `velocity[landmark]` | `(T, 2 或 3) float` | 速度向量 |
| `torso_inclination` / `torso_rotation` | `(T,) float` | 度 |
| `symmetry` | `(T,) float` | `[0,1]`，1 为完全对称 |
| `features[...]` | `dict` | 标量摘要，可直接 JSON 序列化 |
| `ScoreReport` | dataclass | `.to_dict()` 可转 JSON |

## 快速开始

```bash
# 合成数据自测（无需任何视频）
python -m analysis.demo synth

# 分析视频（深蹲模板）
python -m analysis.demo video path/to/squat.mp4 squat

# 分析单张图片
python -m analysis.demo image path/to/image.jpg
```

在代码中使用：

```python
from estimating import estimate_landmarks
from analysis.kinematics import analyze_sequence
from analysis.features import extract_features
from analysis.scoring import score_features

# 1) 关键点
seq = estimate_landmarks("squat.mp4")          # List[Optional[np.ndarray(T=33,3)]]

# 2) 运动学分析（fps 传视频真实帧率）
kin = analyze_sequence(seq, fps=30, smooth_window=5)

# 可选：单独取某个量
#   kin["angles"]["left_knee"]            关节角 (T,)  deg
#   kin["angular_velocity"]["left_knee"]  角速度 (T,)  deg/s
#   kin["speeds"]["left_wrist"]           速率   (T,)  unit/s
#   kin["velocity"]["left_wrist"]         速度向量 (T,2)
#   kin["torso_inclination"]              躯干倾角 (T,) deg
#   kin["symmetry"]                       对称度 (T,)  [0,1]

# 3) 高层特征
features = extract_features(kin)

# 4) 打分
report = score_features(features, profile="squat")   # generic/squat/curl/lateral_raise
print(report.total_score, report.level)              # 例：82.3 良好
```

## 指标与单位说明

- **角度**：由三点 `(上游, 顶点, 下游)` 计算向量夹角，范围 `[0,180]` 度。
  > 注意这是「**关节内角**」：肢体伸直时接近 180°，弯曲时变小。
  > 例如站立时膝角 ≈ 170~180°，深蹲到底时 ≈ 90~110°。
  > 如果你习惯「屈曲角（伸直为 0°）」的约定，可自行做 `180 - angle` 转换。
  > 这一约定直接影响 `rep_count_from_angle` 的阈值方向，见下文「关于动作计数」。
- **角速度**：角度对时间求导，`度/秒`。
- **速度 / 速率**：关键点位置对时间求导，单位为 `归一化长度/秒`
  （因为 `x,y` 是归一化坐标，不是米）。若需真实尺度，可用已知参考长度换算，
  例如 `real_len ≈ normalized_len * body_pixel_height / height_m`。
- **缺失帧**：`estimate_landmarks` 未检测到时返回 `None`，内部转成 `NaN`
  并对齐帧序；差分前会插值填补 + Savitzky-Golay 平滑（无 scipy 时退化为滑动平均），
  最终无效帧的分析结果重新置为 `NaN`。

## 打分机制

打分基于「规则 + 阈值」模板：

- 每个 `ScoreItem`（评分项，如“动作幅度”“躯干稳定”）由多个 `MetricRule` 组成；
- `MetricRule` 用 `ideal_range=(low, high)` 或单边 `higher_is_better` / `lower_is_better`
  定义理想区间，超出后按 `tolerance` 线性衰减到 0 分：
  `score = 100 * (1 - gap / tolerance)`；
- 单项分数 = 指标加权平均，总分 = 各评分项按权重加权平均；
- 等级：≥90 优秀，≥75 良好，≥60 合格，其余待改进。

### 自定义动作模板

```python
from analysis.scoring import (
    ExerciseScorer, ScoringProfile, ScoreItem, MetricRule, _joint_rom, _torso,
)

my_profile = ScoringProfile(
    name="my_pushup",
    items=[
        ScoreItem(name="肘部幅度", weight=2.0, rules=[
            MetricRule(_joint_rom("left_elbow"), "左肘 ROM", ideal_range=(60, 140), tolerance=40),
            MetricRule(_joint_rom("right_elbow"), "右肘 ROM", ideal_range=(60, 140), tolerance=40),
        ]),
        ScoreItem(name="身体稳定", weight=1.0, rules=[
            MetricRule(_torso("std"), "躯干倾角波动", lower_is_better=5.0, tolerance=15),
        ]),
    ],
)
report = ExerciseScorer(my_profile).score(features)
```

> 默认阈值是经验先验，实际应按动作、机位、个体差异校准后再上线。

## 关于动作计数

`features.rep_count_from_angle(angle_series, low_threshold, high_threshold)`
用**迟滞阈值**统计次数：角度跌破 `low_threshold`（记为“下放到位”），
之后回升到 `high_threshold`（记为“回到起始位”）时计 1 次。
迟滞能避免在阈值附近抖动导致重复计数。适合周期性动作（深蹲、弯举、抬举）。

由于本包角度是「关节内角」（伸直≈180°，弯曲变小），深蹲计数应为：

```python
knee_angle = (analysis["angles"]["left_knee"] + analysis["angles"]["right_knee"]) / 2.0
reps = rep_count_from_angle(knee_angle, low_threshold=120, high_threshold=170)
```

如果你用的是「屈曲角」（伸直为 0°），方向相反，应改成 `low=60, high=10` 的语义
（即先增大到 60 再回落到 10 计数一次）。

复杂多阶段动作（如硬拉：起始→锁定→放下）需要更细的状态机或模板匹配（DTW）。

---

# 交付说明

## 一、交付清单

本次交付在 `analysis/` 目录下新增 7 个文件，构成一个可独立使用的
「关键点 → 运动学 → 特征 → 打分」分析包：

| # | 文件 | 类型 | 内容 |
| --- | --- | --- | --- |
| 1 | `landmarks.py` | 常量/工具 | 33 点索引、中英名称、骨骼连接、13 个关节三点定义、左右对称关节对 |
| 2 | `kinematics.py` | 核心计算 | 位置、角度、速度、加速度、角速度、角加速度、躯干倾角、肩线倾角、对称度、jerk、`analyze_sequence()` |
| 3 | `features.py` | 特征提取 | 关节 ROM/统计、速率统计、`rep_count_from_angle()` 动作计数、`extract_features()` |
| 4 | `scoring.py` | 打分 | `MetricRule` / `ScoreItem` / `ScoringProfile` / `ScoreReport`，4 套内置模板 |
| 5 | `demo.py` | 示例 | 三种模式：`synth`（合成数据自测）/ `video` / `image` |
| 6 | `__init__.py` | 包入口 | 统一导出，支持 `from analysis import analyze_sequence` |
| 7 | `README.md` | 文档 | 本文件：处理思路、调用流程、指标单位、打分机制、交付说明 |

依赖：`numpy`、`cv2`；`scipy` 为**可选**（用于 Savitzky-Golay 平滑，缺失时自动退化为滑动平均）。

## 二、验证结果

### 语法检查

对全部模块执行 `py_compile`，结果 **OK**：

```powershell
python -m py_compile analysis\landmarks.py analysis\kinematics.py analysis\features.py `
                       analysis\scoring.py analysis\demo.py analysis\__init__.py
```

### 端到端运行（合成深蹲数据，120 帧 @ 30fps）

```powershell
python -m analysis.demo synth
```

输出摘要：

```
帧数: 120, fps: 30.0
有效帧: 120

== 关节角度摘要 (度) ==
  左髋: mean=160.4 max=179.7 min=130.4 rom=49.3
  右髋: mean=151.9 max=173.7 min=120.6 rom=53.0
  左膝: mean=146.9 max=180.0 min=103.2 rom=76.8
  右膝: mean=146.9 max=180.0 min=103.2 rom=76.8
  ...

检测到深蹲次数 (膝角): 2
躯干倾角 mean=0.0°, 对称度 mean=0.99

== 评分 (模板: squat) ==
总分: 95.2 (优秀)
  [下蹲幅度] 100.0  (权重 1.5)
  [躯干控制]  83.4  (权重 1.0)
  [左右对称] 100.0  (权重 1.0)
```

结论：膝角 ROM ≈ 76.8°、髋角 ROM ≈ 49~53°，与合成数据的设定一致；
深蹲计数 2 次准确；打分链路正常。

## 三、可调参数一览

| 参数 | 位置 | 默认 | 说明 |
| --- | --- | --- | --- |
| `fps` | `analyze_sequence(seq, fps=...)` | 由调用方传入 | **必须**传视频真实帧率，否则速度/角速度全部失真 |
| `use_3d` | `analyze_sequence(..., use_3d=False)` | `False` | 是否用 `z` 参与角度/速度计算。正面机位建议 `False`（z 噪声大） |
| `smooth_window` | `analyze_sequence(..., smooth_window=5)` | `5` | 平滑窗口（奇数），越大越平滑但会削峰；动作快时调小 |
| `low_threshold` / `high_threshold` | `rep_count_from_angle(...)` | 无默认 | 动作计数迟滞阈值，方向见「关于动作计数」 |
| `ideal_range` / `tolerance` | `MetricRule(...)` | 各模板内置 | 打分理想区间与容差，**上线前应按实际数据校准** |

## 四、使用示例：一行拿到分数

```python
from estimating import estimate_landmarks
from analysis.kinematics import analyze_sequence
from analysis.features import extract_features
from analysis.scoring import score_features
import cv2

video = "squat.mp4"
seq = estimate_landmarks(video, draw=False)

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.release()

kin = analyze_sequence(seq, fps=fps, smooth_window=5)
features = extract_features(kin)
report = score_features(features, profile="squat")

print(f"总分 {report.total_score:.1f} ({report.level})")
for item in report.items:
    print(f"  {item.name}: {item.score:.1f}")
    for rule in item.rules:
        print(f"    - {rule.name}: {rule.value:.2f}  (理想 {rule.ideal})")
```

## 五、已知限制与后续建议

1. **尺度不统一**：landmark 的 `x,y` 是归一化坐标，速度/长度类指标单位是
   「归一化单位/秒」而非 m/s。若需要真实尺度，应引入参考长度（如用户身高）
   做换算：`real_len ≈ normalized_len * body_pixel_height / height_m`。
2. **单目深度噪声**：`z` 由单张图像估计，抖动明显。多数健身动作在正/侧面
   机位下用 2D 角度即可，建议保持 `use_3d=False`。
3. **默认阈值是经验先验**：`scoring.py` 中各模板的 `ideal_range` / `tolerance`
   是通用估计值，实际应按动作类型、拍摄机位、个体差异（身高/柔韧度）校准。
   推荐用已有标注数据（`parse_annot.py` 可解析的 summary log）做一轮调参。
4. **动作计数仅支持单周期动作**：`rep_count_from_angle` 用迟滞阈值，
   适合深蹲/弯举/抬举等；多阶段动作（硬拉、抓举）建议引入状态机或 DTW 模板匹配。
5. **机位未做判定**：当前不区分正面/侧面视角。不同机位下“有效关节”不同
   （侧面看屈伸角、正面看对称性），后续可增加机位自动判定再选择对应打分模板。

## 六、待手动处理事项

- **`.gitignore` 行内注释问题**：git 不支持行内注释，因此形如
  `__pycache__ # cache files`、`*.task # mediapipe model file` 的规则**不会生效**。
  需把注释单独成行：

  ```gitignore
  # Python 缓存
  __pycache__/

  # 编辑器配置
  .vscode/

  # MediaPipe 模型文件
  *.task
  ```

  另外`analysis/__pycache__/` 已生成，上述 `__pycache__/` 规则可一并覆盖。

- **大模型文件不入库**：`pose_landmarker_full.task` 不应提交到仓库，
  建议通过发布附件 / 模型下载脚本获取，并把路径改为可配置（当前
  `estimating.py` 中硬编码为 `F:\01Work\pose_landmarker_full.task`）。
