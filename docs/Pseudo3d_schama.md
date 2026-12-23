# Pseudo3d 改版方案（v2，定稿）：2D 躯干局部坐标系 → 人体转动分析

> 状态：**已定稿并实现**（`landmarks/Pseudo3d.py`）；验证见 `docs/Pseudo3d.md` §6。
> 目标：**只用 MediaPipe `pose_landmarks` 的 2D (x, y)**，通过「躯干局部坐标系」做 2.5D
> 分析，不再使用 `pose_world_landmarks`。

---

## 1. 思路（本次改版的核心）

不做「3D 重建」，而是：**用 2D 像素构造人体的局部坐标系，在这个局部系里分析人体转动**。

### 1.1 躯干局部坐标系怎么来（只用 2D）

躯干四点：左肩 LS、右肩 RS、左髋 LH、右髋 RH（MediaPipe 索引 11/12/23/24）。

**第一步：竖直轴**（由你指定：双肩中点 → 双髋中点）

```
肩中点 S_mid = (LS + RS) / 2
髋中点 H_mid = (LH + RH) / 2
up = normalize( S_mid − H_mid )            # 默认「竖直向下」的躯干轴
```

**第二步：水平轴**（肩线，扣掉 up 分量）

```
r_raw = RS − LS                            # 双肩连线
right = normalize( r_raw − (r_raw·up)·up ) # 与 up 正交化 → 水平轴
```

**第三步：第三轴**（叉乘出来）

```
forward = normalize( up × right )          # 躯干「正前方」（垂直于躯干平面）
```

**这三个轴 (up, right, forward) 就构成躯干局部坐标系（Pseudo 3D / 2.5D）。**

> 重要几何事实（已验证）：
> 在 2D 像素里，`up`、`right` 都落在**像平面内**，它们的叉乘 `forward` 永远只指向
> 「垂直于像平面」的方向（`cross_z ≡ −1`），**不含 yaw 信息**。
> 也就是说：**局部系在 2D 里能建立，但「朝向（yaw）」不能从这个 2D 局部系里直接读出来** ——
> 这正是「2.5D」要用的半个维度：**由 2D 的轴 + 尺度先验 `d0` 补出来**（见 §1.2）。

### 1.2 yaw 怎么从局部坐标系的「长度」读出来（2.5D）

人绕竖直轴 `up` 转动，**肩线 `right` 在像平面上的长度按 cos 缩短**：

```
d_pix  = |right 的像素长度| = | r_raw − (r_raw·up)·up |
d0     = 正对相机(yaw=0)时的 d_pix
cos(yaw) = d_pix / d0          ⟹   yaw = arccos( clip(d_pix/d0, 0, 1) )
```

实测（合成数据，肩宽像素随 yaw —— 已证 d_pix/d0 = cos）：
```
yaw     0°    15°    30°    45°    60°
d_pix   99.11 95.86  86.33  71.21  51.75
```

**「2.5D」的含义**：2D 给出躯干的**方向轴**（up / right / forward）；
再补一个尺度先验 `d0`，就能把「深度方向」的**朝向（yaw）**恢复出来 ——
这就是 pseudo 3D（2D + 半个维度）。

### 1.3 为什么用躯干轴而不是图像 x 轴

因为若直接用「右肩−左肩」的像素长度，人**侧倾 / 歪头**会让它虚增。
先扣掉 `up` 分量（`r_raw − (r_raw·up)·up`）就只取「垂直于躯干轴」的部分，
消掉侧倾影响 —— 这也是你提的「肩中点-髋中点算竖直轴」的用处。

---

## 2. 在局部坐标系里分析人体转动（完整流程）

```
pose_landmarks (2D x,y)
   │
   ├─ 躯干局部系（§1.1）
   │     up      = normalize(S_mid − H_mid)              # 竖直轴
   │     right   = normalize(r_raw − (r_raw·up)·up)      # 水平轴
   │     forward = normalize(up × right)                 # 第三轴
   │
   ├─ 转动分析（§1.2）
   │     d_pix = |r_raw − (r_raw·up)·up|                 # 肩线垂直分量长度
   │     cos(yaw) = d_pix / d0        → yaw
   │
   └─ 关节角
         原始角 = 2D 像素三点夹角
         校正角 = 在局部系里算的角度（用 yaw 把「正对相机」还原）
```

### 2.1 关节角：在局部坐标系里校正

上轮已验证的做法（**共面假设**：肩-肘-髋三点近似同深度）：

```
像素 (u,v) --反投影(z_ref)--> 3D --绕 up 轴转 −yaw--> 3D' --重投影--> 像素 (u',v')
```

在 `(u',v')` 上量 2D 夹角。

上轮实测（共面人体，yaw=0 基准）：±30° 未校正 8.60° → 校正 **0.006°**；
±45° 未校正 17.63° → 校正 **0.006°**。
前提：肩-肘-髋共面（**bentover-fly 不满足**，残差 10~26°）。

### 2.2 三个关节角定义

| 名称 | 三点 | 顶点 |
|---|---|---|
| 髋角 `hip` | 肩 – **髋** – 膝 | 髋 |
| 肘角 `elbow` | 肩 – **肘** – 腕 | 肘 |
| 肩角 `shoulder` | 肩 – **肘** – 髋 | 肘 |

---

## 3. d0 怎么来（你已定）

| 方式 | 做法 |
|---|---|
| A（序列） | `d0 = max( 本视频各帧的 d_pix )` |
| C（调用时给） | 调用参数直接传 `d0` |
| 单帧且未给 | yaw 无法定标 → 返回 `None`（或降级） |

---

## 3.1 内参（有内参 / 无内参 两条路径）

**内参只影响一处**：`rectify_pixels` 里的「反投影 → 绕轴转 −yaw → 重投影」，
其中 `(cx, cy)` 是**旋转轴心**。

| 量 | 作用 |
|---|---|
| `fx, fy` | 反投影与重投影用同一组，**中间抵消**，对校正后的角度无影响 |
| `cx, cy` | 旋转**轴心**；若不是真实光心 → 旋转残差无法完全抵消 → 有残余角度误差 |

**两条路径**：

| 路径 | 何时 | `cx, cy` 取什么 |
|---|---|---|
| **有内参** | `Pseudo3D(camera=dict(fx,fy,cx,cy))` | 用户给的**真实内参主点** |
| **无内参** | 不传 camera | **图像中心** `(W/2, H/2)` 近似 |

**实测差别**（合成共面人体，真值内参 cx=956.8 / cy=540.86，图像中心 (960,540)，偏移 +3.2/−0.9 px）：

| yaw | 用真实主点 误差 | 用图像中心 误差 |
|---|---|---|
| +15° | **0.000°** | 0.053° |
| +30° | **0.000°** | 0.119° |
| +45° | **0.000°** | 0.212° |

> 结论：**有内参时校正误差归零**；无内参（主点用图像中心近似）会残留 0.05~0.21°
> （本例主点只偏 3.2 px；**主点偏移越大，残留越大**）。
> 因此内参**能提高结果的确定性**：有就给，没有就退回图像中心。

**内参只在这一步用**：`trunk_frame_2d` / `shoulder_width_px` / `yaw`（`d_pix/d0`）
全都是像素内的向量运算，**与内参无关**（`f` 在比值里约掉）。

---

## 4. 接口设计（2D 版）

```python
from landmarks.Pseudo3d import Pseudo3D

# 有内参：给 camera（fx, fy, cx, cy）→ 主点用真实值（精度更高）
solver = Pseudo3D(camera=dict(fx=743.3, fy=743.4, cx=956.8, cy=540.9),
                  image_shape=(H, W))
# 无内参：不给 camera → 主点退回图像中心 (W/2, H/2)
solver = Pseudo3D(image_shape=(H, W))

# 单帧（d0 可选）
yaw = solver.solve(pose_landmarks, d0=None)

# 序列（自动 d0 = max d_pix）
yaws = estimate_yaw_sequence(frames)

# 局部系（可单独取）
axes = solver.trunk_frame_2d(pose_landmarks)   # -> (up, right, forward)
```

### 4.1 新增 / 保留的方法

| 方法 | 说明 |
|---|---|
| `Pseudo3D.trunk_frame_2d(uv)` | 由 2D 造 (up, right, forward) |
| `Pseudo3D.shoulder_width_px(uv)` | `d_pix`（肩线垂直分量长度） |
| `Pseudo3D.solve(lm2d, d0=None)` | 返回 yaw（2D） |
| `Pseudo3D.joint_angles_2d(uv, yaw, z_ref)` | 髋/肘/肩角（corrected + raw） |
| `Pseudo3D.rectify_pixels(uv, yaw, z_ref)` | 2D 透视校正（内部用 camera 的 cx,cy 作轴心） |
| `Pseudo3D(camera=None, image_shape=...)` | 有内参传 camera；无内参用 image_shape 退回图像中心 |
| `estimate_yaw_sequence(frames)` | 序列 yaw |

### 4.2 删除（3D 链路，用户已确认不需要）

| 删除 | 原因 |
|---|---|
| `recover_3d` / `estimate_depth` / `_similarity_umeyama` / `_pnp_refine` / `_reproj_rms` | 依赖 world landmarks |
| `cam_points` / `revised` / `reproj_rms` / `scale` / `R` / `t` / `local` | 3D 产物 |
| `CameraParams` | **保留**（有内参路径用 fx,fy,cx,cy；无内参退回图像中心） |

---

## 5. 与旧实现的改动对照

| 文件 | 改动 |
|---|---|
| `landmarks/Pseudo3d.py` | 重写为 2D 版：局部系 + yaw（cos 反推）+ 2D 关节角 |
| `tools/verify_pseudo3d.py` | 重写：纯 2D 合成数据验证（yaw、d_pix/d0=cos、关节角校正） |
| `docs/Pseudo3d.md` | 同步（或被本文档替代） |

---

## 6. 风险 / 局限

1. **yaw 符号**：`cos(yaw)` 只给绝对值（0~90°）；2D 无深度，无法区分左右转。
   → 可选：只给绝对值 / 用肩线倾斜方向判左右 / 业务假设单侧（**待确认**）。
2. **d0 依赖**：视频内取 max 的前提是「人至少有一刻正对相机」。
3. **共面前提**：关节角校正只在肩-肘-髋共面时成立；bentover-fly 例外。
4. **d_pix/d0 = cos(yaw) 是近似**（透视/深度变化），实测 ±1.5° 内。
5. **2D 局部系的 forward 轴不含 yaw**（已在 §1.1 说明），yaw 靠 d0 尺度补出。

---

---

## 7. 实现状态（已落地）

已在 `landmarks/Pseudo3d.py` 实现；验证 `tools/verify_pseudo3d.py`（纯 2D）。

**已实现的方法/入口**

| 对象 | 说明 |
|---|---|
| `Pseudo3D(camera=None, image_shape=..., d0=None)` | 有 camera 用真实主点；无 camera 用图像中心 |
| `trunk_frame_2d(uv)` | → (up, right, forward) |
| `shoulder_width_px(uv)` | → d_pix（肩线 ⊥ up 分量长度） |
| `yaw_from_width(d_pix, d0)` | → yaw 绝对值（度） |
| `rectify_pixels(uv, yaw_deg, z_ref)` | 2D 透视校正（z_ref 外部输入） |
| `joint_angles_2d(uv, yaw, z_ref)` | {hip, elbow, shoulder: {corrected, raw}} |
| `joint_angles_both_sides_2d(...)` | 左右两侧 |
| `solve(lm2d, d0=None, z_ref=None)` | → `Pseudo2DResult` |
| `estimate_trunk_yaw(...)` | 一行调用 → yaw |
| `estimate_yaw_sequence(frames, ...)` | 序列；未给 d0 → 取序列最大肩宽 |

**d0 记录**：`Pseudo3D.d0_history` / `d0_mean`（每帧最终用的 d0，便于比较判断）。

**验证结果**（合成共面人体，`tools/verify_pseudo3d.py`）

| 项 | 结果 |
|---|---|
| yaw（d0=99.11） | ±15/30/45/60° 误差 ≤ 0.13° |
| 关节角校正（±30/45°） | 残差 ≤ 0.06°；未校正 raw 最大差 ~9° |
| 有内参(真实主点) vs 无内参(图像中心) | 主点 0.03~0.06° vs 图像中心 0.62~0.87° |
| d0 缺省（单帧） | 用默认先验 100 → yaw≈30.8°（真值 30） |
| 序列 auto-d0 | d0=99.11，yaw=[0.0, 14.94, 29.89, 44.87] |
| 退化（2 点） | yaw=None |

---

---

## 8. 最终决定（Q1~Q4）

| # | 问题 | 最终决定 |
|---|---|---|
| Q1 | yaw 符号 | **用绝对值**（0~90°）；左右转向后续版本再改进（用肩线倾斜） |
| Q2 | 单帧无 `d0` | **默认先验**；内部记录每帧 `d0` 均值（`d0_history` / `d0_mean`）便于比较判断 |
| Q3 | `z_ref` | **外部输入**（调用方用其它方式得到 trunk 与相机的距离） |
| Q4 | 旧接口 | **删掉 3D 链路，改 2D 签名**（避免「接受但不使用 landmarks3d」的误导） |

## 9. 后续可改进项

* yaw 符号：用肩线倾斜方向判左右。
* `d0` 的默认先验值（现为 100）可随分辨率/距离配置。
* 非共面动作（bentover-fly 等）的关节角处理。
