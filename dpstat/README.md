# dpstat —— landmark 分析结果的统计绘图与可视化

把 `analysis` 包算出的运动学结果（位置、角度、角速度、角加速度、速率、加速度、躯干姿态）
画成一套可直接对外展示的图表，并生成一个 HTML 索引页，方便逐张浏览。

**一句话定位**：`analysis` 负责"算"，`dpstat` 负责"画"。

---

## 一、为什么叫 `dpstat` 而不是 `stat`

最初目录命名为 `stat`，但 `stat` 是 **Python 标准库模块名**。使用
`python -m stat.plot_stats` 时会优先命中标准库的 `stat`，导致：

```
ModuleNotFoundError: Error while finding module specification for 'stat.plot_stats'
(__path__ attribute not found on 'stat' while trying to find 'stat.plot_stats')
```

因此改名为 `dpstat`，彻底规避命名冲突。

---

## 二、设计思路

### 2.1 职责分层：不重复计算

`dpstat` **不自己实现任何运动学计算**，只做"取数 → 画图"：

```
analysis.kinematics.analyze_sequence()   ← 一次算好全部运动学量
                    │
                    ▼
        dpstat.plot_stats.generate_all()   ← 只负责画
```

好处：

- 同一套计算结果既可用于打分（`analysis.scoring`），也可用于出图，口径一致；
- 修运动学 bug 只需改 `analysis`，绘图自动跟着变；
- 想换可视化风格，只改 `dpstat`，不影响分析逻辑。

### 2.2 为什么先插值平滑再画

`analyze_sequence` 返回的序列在"检测失败帧"处为 `NaN`。直接画会出现断线，
而直接连线又会制造虚假的直线段。处理方式：

| 用途 | 用什么数据 | 原因 |
| --- | --- | --- |
| 画**位置**曲线 | `fill_missing` + `smooth` 后的数据 | 需要连续曲线才好看、才读得懂趋势 |
| 画**角度 / 速度**曲线 | `analyze_sequence` 的原始输出 | 保留 `NaN`，无效段如实断开，不掩盖检测失败 |
| 标记有效帧 | `valid_mask` | 在 dashboard 中显示 `有效帧 / 总帧数` |

画位置曲线时再用 `_mask_invalid()` 把原始无效帧重新置回 `NaN`，
即"**平滑只用于让曲线连贯，不用于伪造数据**"。

### 2.3 为什么要按身体部位分组

33 个关键点如果全部画在一张图上，会是 33 条互相缠绕的线，无法阅读。
因此对**位置**和**速率**按部位拆成三张图：

| 分组 | 包含关键点 |
| --- | --- |
| 上肢 | 左右肩、肘、腕 |
| 下肢 | 左右髋、膝、踝 |
| 躯干与头 | 鼻、左右肩、左右髋 |

**角度 / 角速度 / 角加速度** 只画 10 个主要关节（肩、肘、髋、膝、踝 × 左右），
一张图放得下，便于横向对比。

### 2.4 统一左右配色与线型

全图统一约定，降低阅读成本：

- **蓝色实线** = 左侧（`left_*`）
- **红色虚线** = 右侧（`right_*`）
- **灰色** = 无左右属性的点（如鼻子）

由 `_style_kw(name)` 统一生成，所有绘图函数共用，不会出现同一部位两种颜色。

### 2.5 中文字体处理

matplotlib 默认字体无中文字形，中文会显示成方框。`setup_style()` 按优先级
尝试 `Microsoft YaHei` → `SimHei` → `Noto Sans CJK SC` → … ，并关闭
`axes.unicode_minus` 避免负号变方块。

> **踩过的坑**：dashboard 的统计卡片曾用 `family="monospace"`，
> 会回退到无中文字形的 `DejaVu Sans Mono`，触发大量 `Glyph missing` 警告。
> 现在不指定 `family`，沿用全局中文字体。

### 2.6 惰性导入避免 `-m` 警告

`__init__.py` 若在包初始化时 `from .plot_stats import ...`，而用户又执行
`python -m dpstat.plot_stats`，同一模块会被加载两次并触发：

```
RuntimeWarning: 'dpstat.plot_stats' found in sys.modules after import of package 'dpstat'
```

因此 `__init__.py` 改用 `__getattr__` **惰性加载**，只有真正访问属性时才导入子模块。

### 2.7 无界面友好

模块开头 `matplotlib.use("Agg")`，在没有显示器的服务器 / CI 环境中也能正常出图，
不需要 X11 或图形界面。

---

## 三、做了哪些内容

### 3.1 输出文件清单

`generate_all()` 在 `<输出目录>/<name>/` 下生成：

| # | 文件名 | 内容 | 说明 |
| --- | --- | --- | --- |
| 1 | `dashboard.png` | 2×3 汇总大图 | **对外展示首图**，含 6 个面板 |
| 2 | `landmark_positions_上肢.png` | x / y 坐标 vs 时间 | 上下双子图 |
| 3 | `landmark_positions_下肢.png` | 同上 | |
| 4 | `landmark_positions_躯干与头.png` | 同上 | |
| 5 | `joint_angles.png` | 主要关节角度 vs 时间 | 10 条曲线 |
| 6 | `joint_angular_velocity.png` | 角速度 vs 时间 (°/s) | 含 0 参考线 |
| 7 | `joint_angular_acceleration.png` | 角加速度 vs 时间 (°/s²) | 含 0 参考线 |
| 8 | `landmark_speed_上肢.png` | 速率 vs 时间 | 归一化单位/s |
| 9 | `landmark_speed_下肢.png` | 同上 | |
| 10 | `landmark_speed_躯干与头.png` | 同上 | |
| 11 | `landmark_acceleration.png` | 加速度 a_x / a_y vs 时间 | 双子图 |
| 12 | `torso_posture.png` | 躯干倾角 + 肩线倾角 + 对称度 | 三行子图 |
| 13 | `joint_angle_table.png` | 关节角度统计表 | 均值/最大/最小/ROM/标准差 |
| 14 | `index.html` | HTML 索引页 | 按分类排布所有图片 |

合计 **13 张 PNG + 1 个 HTML**。

### 3.2 Dashboard 六个面板

```
┌──────────────┬──────────────┬──────────────┐
│ 主要关节角度  │ 主要关节角速度 │ 关键点速率    │
├──────────────┼──────────────┼──────────────┤
│ 躯干倾角      │ 左右对称度     │ 统计 + 评分卡片│
└──────────────┴──────────────┴──────────────┘
```

右下卡片显示：帧数、fps、有效帧数、平均关节 ROM、整体活跃度、平均对称度，
以及打分总分数与各评分项分数。总分 ≥75 显示绿色，否则红色。

### 3.3 HTML 索引页

`index.html` 按 9 个分类组织图片（核心总览 / 关键点位置 / 关节角度 / 角速度 /
角加速度 / 关键点速率 / 关键点加速度 / 躯干与对称性 / 统计表），
dashboard 占满整行，其余卡片自适应网格排列，直接双击即可在浏览器浏览。

### 3.4 模块内函数一览

| 函数 | 作用 |
| --- | --- |
| `setup_style()` | 设置中文字体与统一绘图风格 |
| `plot_landmark_positions()` | 关键点 x / y 随时间变化（分部位） |
| `plot_joint_angles()` | 主要关节角度曲线 |
| `plot_joint_angular_velocity()` | 角速度曲线 |
| `plot_joint_angular_acceleration()` | 角加速度曲线 |
| `plot_landmark_speeds()` | 关键点速率曲线（分部位） |
| `plot_landmark_acceleration()` | 关键点加速度 a_x / a_y 曲线 |
| `plot_torso_posture()` | 躯干倾角 + 肩线倾角 + 对称度 |
| `plot_dashboard()` | 2×3 汇总大图 |
| `plot_joint_summary_table()` | 关节角度统计表 |
| `write_html_index()` | 生成 `index.html` |
| `generate_all()` | **主入口**：串起以上全部步骤 |
| `_load_sequence()` | 按模式加载合成/视频/图像数据 |
| `main()` | 命令行入口 |

内部辅助：`_time_axis()` 生成时间轴、`_save()` 保存并关闭 figure、
`_mask_invalid()` 把无效帧置 NaN、`_side_of()` 判断左右、`_style_kw()` 统一配色线型。

---

## 四、调用逻辑与 Pipeline

### 4.1 整体 Pipeline

```
┌────────────────────────────────────────────────────────────────┐
│  数据来源 (三选一)                                              │
│   synth: analysis.demo.make_synthetic_squat()                  │
│   video: estimating.estimate_landmarks(视频路径)                │
│   image: estimating.estimate_landmarks(图像 ndarray)            │
└───────────────────────────┬────────────────────────────────────┘
                            │  seq: List[Optional[(33,3)]]
                            ▼
                 ┌──────────────────────┐
                 │  _load_sequence()    │  返回 (seq, fps, source)
                 └──────────┬───────────┘
                            ▼
                 ┌──────────────────────┐
                 │  generate_all()      │
                 └──────────┬───────────┘
                            ▼
   ┌────────────────────────────────────────────────────────────┐
   │ ① setup_style()            设置中文字体/风格                │
   │ ② to_array / valid_mask    转数组 + 有效帧掩码              │
   │ ③ _time_axis()             生成时间轴 (s)                   │
   │ ④ 帧数 < 3 ? 直接返回      单帧无时序曲线可言                │
   │ ⑤ fill_missing/smooth      位置绘图用数据                   │
   │ ⑥ analyze_sequence()       角度/速度等（不复算，直接用）      │
   │ ⑦ extract_features()       统计特征                         │
   │ ⑧ score_features()         打分（模板可选，失败不影响出图）    │
   └───────────────────────────┬────────────────────────────────┘
                               ▼
   ┌────────────────────────────────────────────────────────────┐
   │ 绘图阶段（7 步，每步打印进度）                               │
   │ [1/7] plot_landmark_positions()      3 张                   │
   │ [2/7] plot_joint_angles()            1 张                   │
   │ [3/7] angular_velocity + acceleration 2 张                  │
   │ [4/7] plot_landmark_speeds()         3 张                   │
   │ [5/7] plot_landmark_acceleration()   1 张                   │
   │ [6/7] plot_torso_posture()           1 张                   │
   │ [7/7] plot_dashboard() + summary_table 2 张                 │
   └───────────────────────────┬────────────────────────────────┘
                               ▼
   ┌────────────────────────────────────────────────────────────┐
   │ write_html_index()   生成 index.html，返回路径字典           │
   └────────────────────────────────────────────────────────────┘
```

### 4.2 返回值结构

`generate_all()` 返回 `Dict[str, List[str]]`，键与 HTML 分类一一对应：

```python
{
    "dashboard": [".../dashboard.png"],
    "positions": [".../landmark_positions_上肢.png", "...下肢.png", "...躯干与头.png"],
    "angles":    [".../joint_angles.png"],
    "angvel":    [".../joint_angular_velocity.png"],
    "angacc":    [".../joint_angular_acceleration.png"],
    "speeds":    [".../landmark_speed_上肢.png", "..."],
    "accel":     [".../landmark_acceleration.png"],
    "torso":     [".../torso_posture.png"],
    "table":     [".../joint_angle_table.png"],
    "index":     [".../index.html"],
}
```

### 4.3 绘图函数的输入依赖

| 绘图函数 | 依赖的输入 | 来源 |
| --- | --- | --- |
| `plot_landmark_positions` | `smoothed (T,33,3)`, `valid (T,)` | `fill_missing` + `smooth` |
| `plot_joint_angles` | `angles[joint] (T,)` | `analyze_sequence` |
| `plot_joint_angular_velocity` | `angular_velocity[joint]` | 同上 |
| `plot_joint_angular_acceleration` | `angular_acceleration[joint]` | 同上 |
| `plot_landmark_speeds` | `speeds[name] (T,)` | 同上 |
| `plot_landmark_acceleration` | `velocity[name] (T,2)` + `fps` | 同上（绘图时再求一次导） |
| `plot_torso_posture` | `torso_inclination/torso_rotation/symmetry` | 同上 |
| `plot_dashboard` | `analysis` + `features` + `score_report` | 上述全部 |
| `plot_joint_summary_table` | `features["joint_angle_summary"]` | `extract_features` |

---

## 五、如何使用

### 5.1 命令行

```powershell
# 1) 合成数据自测（无需任何视频，最快看到全部图）
python -m dpstat.plot_stats synth

# 2) 分析视频（推荐：附上动作模板，会自动打分并显示在 dashboard）
python -m dpstat.plot_stats video path\to\squat.mp4 --name squat01 --profile squat

# 3) 分析单张图像（单帧无法生成时序曲线，会给出提示后跳过）
python -m dpstat.plot_stats image test\000000017905.jpg
```

> 若 `python` 不在 PATH，可用完整路径，例如：
> `D:\conda_envs\envs\mediapipe\python.exe -m dpstat.plot_stats synth`

### 5.2 命令行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `mode` | `synth` | 数据来源：`synth` / `video` / `image` |
| `path` | 无 | 视频或图像路径（`video`/`image` 模式必填） |
| `--out` | `dpstat/output` | 输出根目录 |
| `--name` | 自动生成 | 输出子目录名；默认 `video_<文件名>` 或 `synth` |
| `--fps` | 视频实际帧率 | 覆盖 fps。**影响所有时间轴与速度单位**，不对会导致曲线横轴错误 |
| `--smooth` | `5` | 平滑窗口（奇数），越大越平滑但会削峰 |
| `--profile` | `generic` | 评分模板：`generic` / `squat` / `curl` / `lateral_raise` |
| `--dpi` | `150` | 输出图片 DPI，越高越清晰、文件越大 |

### 5.3 代码调用

```python
from estimating import estimate_landmarks
from dpstat.plot_stats import generate_all
import cv2

video = "squat.mp4"
seq = estimate_landmarks(video, draw=False)

cap = cv2.VideoCapture(video)
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
cap.release()

paths = generate_all(
    seq,
    fps=fps,
    out_dir="dpstat/output",
    name="squat01",
    source=video,
    smooth_window=5,
    profile="squat",
    dpi=200,
)

print(paths["dashboard"][0])   # 汇总图
print(paths["index"][0])       # HTML 索引
```

也可以只画某一张图：

```python
from dpstat.plot_stats import setup_style, plot_joint_angles
from analysis.kinematics import analyze_sequence

setup_style()
kin = analyze_sequence(seq, fps=30)
plot_joint_angles(kin["angles"], t=..., out_dir="my_out")
```

`dpstat` 通过 `__getattr__` 惰性导出，以下写法均可用：

```python
import dpstat
dpstat.generate_all(...)          # 惰性导入
from dpstat import plot_stats     # 也可直接取子模块
```

### 5.4 查看结果

直接双击打开：

```
dpstat/output/<name>/index.html
```

`index.html` 相对引用同目录图片，**整个输出目录可以直接拷贝/打包发给别人**，
在任意机器上用浏览器打开都能正常显示。

---

## 六、依赖与环境

| 依赖 | 必需性 | 说明 |
| --- | --- | --- |
| `numpy` | 必需 | 数值计算 |
| `matplotlib` | 必需 | 绘图（使用 `Agg` 后端） |
| `analysis` 包 | 必需 | 运动学计算与特征提取 |
| `estimating` 模块 | `video`/`image` 模式需要 | MediaPipe 关键点检测 |
| `cv2` | `video`/`image` 模式需要 | 读视频/图像、取 fps |
| 中文字体 | 建议 | `Microsoft YaHei` 或 `SimHei`，否则中文显示为方框 |

已验证环境：Python 3.11（conda env: `mediapipe`）、matplotlib 3.11.2、numpy 2.5.5。

---

## 七、注意事项

1. **`--fps` 务必正确**：时间轴与速度单位全部依赖 fps。视频模式会自动从
   `cv2.CAP_PROP_FPS` 读取，读不到时回退 30。若素材是变速/抽帧视频，请手动指定。
2. **单帧无法出时序图**：`image` 模式帧数为 1，会提示
   `[warn] 帧数过少 (1)，无法生成时序曲线。` 后跳过，这是预期行为。
3. **全部检测失败时不出图**：CLI 会提示"没有检测到任何人体关键点"并退出。
4. **速度类指标单位是「归一化单位/秒」**：因 landmark 的 x/y 是归一化坐标，
   不是米。需要真实尺度需额外提供参考长度换算。
5. **角度是关节内角**：伸直≈180°，弯曲变小。阅读曲线时不要与"屈曲角"混淆。
6. **无效帧在角度/速度曲线上会断开**：这是刻意保留的，用来如实反映检测质量；
   只有位置曲线经过了插值平滑。
7. **目录名不要改回 `stat`**：会与 Python 标准库冲突。

---

## 八、快速自检

```powershell
# 跑一遍合成数据，应输出 13 张 PNG + index.html，退出码 0
python -m dpstat.plot_stats synth --name demo_synth --profile squat
```

预期输出：

```
数据来源: 合成深蹲数据（3 个周期）
总帧数: 180, 有效帧: 180, fps: 30
[1/7] 关键点位置 ...
...
[7/7] 总览与统计表 ...

完成！输出目录: ...\dpstat\output\demo_synth
HTML 索引: ...\dpstat\output\demo_synth\index.html
```
