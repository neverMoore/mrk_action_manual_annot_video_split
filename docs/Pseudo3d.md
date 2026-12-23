# Pseudo 3D（纯 2D 版）：躯干 yaw 与关节角

> 本文描述**当前实现**：`landmarks/Pseudo3d.py`（纯 2D landmarks，不用 `pose_world_landmarks`）。
> 方案与决策记录见 `docs/Pseudo3d_schama.md`。
> 验证脚本：`tools/verify_pseudo3d.py`。

---

## 0. 前提与适用范围（先读）

| 前提 | 说明 |
|---|---|
| **只用 2D landmarks** | MediaPipe `pose_landmarks` 的 (x, y)。**不用** `pose_world_landmarks` |
| **不使用 world 的原因** | world landmarks 的深度不准，尤其**人体转动时**；2D (x,y) 才是可信的观测 |
| 输入应为**单人、全身**的 pose | 依赖肩/髋/膝/肘/腕等关键点 |
| 常见有效范围 | yaw 0° ~ 90°（**只给绝对值**）；大侧倾/遮挡会退化 |
| 关节角校正的前提 | **肩-肘-髋近似共面**（健身动作基本成立）；bentover-fly 不满足 |

---

## 1. 要解决什么

1. **躯干 yaw**：人绕竖直轴转了多少（用作「人体转动分析」）。
2. **关节角**：髋角 / 肘角 / 肩角（2D 像素角，并按 yaw 做透视校正）。

---

## 2. 数学原理

### 2.1 躯干局部坐标系（2D 像素里构造）

躯干四点：左肩 LS(11)、右肩 RS(12)、左髋 LH(23)、右髋 RH(24)。

```
肩中点 S_mid = (LS + RS) / 2
髋中点 H_mid = (LH + RH) / 2

up      = normalize( S_mid − H_mid )                 # 竖直轴（默认竖直向下）
r_raw   = RS − LS                                     # 双肩连线
right   = normalize( r_raw − (r_raw·up)·up )          # 水平轴（扣掉 up 分量）
forward = normalize( up × right )                     # 第三轴
```

`(up, right, forward)` 就是躯干局部坐标系（Pseudo 3D / 2.5D）。

> **几何事实**：`up`、`right` 都在像平面内，`up × right` 只指向「垂直于像平面」
> 的方向（2D 里只有 z 分量），**不含 yaw 信息**。yaw 不能从这个 2D 局部系直接读出来。

### 2.2 yaw 从「肩宽像素」反推（2.5D）

人绕竖直轴转 `yaw`，**肩线在像平面上的长度按 cos 缩短**：

```
d_pix    = | r_raw − (r_raw·up)·up |        # 肩宽像素（⊥ up 分量）
d0       = 正对相机(yaw=0) 时的 d_pix        # 尺度先验
cos(yaw) = d_pix / d0      ⟹  yaw = arccos( clip(d_pix/d0, 0, 1) )
```

`d0` 就是「2.5D」里那半个维度：2D 给出方向轴，`d0` 把深度方向的朝向补出来。

### 2.3 为什么用躯干轴，而不是图像 x 轴

直接量「右肩−左肩」的像素长度，人**侧倾/歪头**会把它虚增。
先扣掉 `up` 分量（`r_raw − (r_raw·up)·up`）只留「垂直于躯干轴」的部分，
可消掉侧倾影响。

### 2.4 关节角的 2D 透视校正

2D 像素角在人体转动后会有透视偏差，需按 yaw 校正（**共面假设**）：

```
像素 (u,v) --反投影(z_ref)--> 3D --绕竖直轴转 −yaw--> 3D' --重投影--> 像素 (u',v')
```

然后在 `(u',v')` 上量 2D 夹角。

公式（`f = (fx+fy)/2`）：

```
反投影:  X = (u − cx)/f · z_ref ,  Y = (v − cy)/f · z_ref ,  Z = z_ref
旋转:    绕 y 轴转 −yaw  (R_y)
重投影:  u' = cx + f·X'/Z' ,  v' = cy + f·Y'/Z'
```

### 2.5 内参（有内参 / 无内参 两条路径）

| 量 | 作用 |
|---|---|
| `fx, fy` | 反投影与重投影用同一组，**中间抵消**，对校正后的角度无影响 |
| `cx, cy` | 旋转**轴心**；不是真实光心 → 旋转残差消不掉 → 有残余误差 |

| 路径 | 条件 | `cx, cy` |
|---|---|---|
| **有内参** | `Pseudo3D(camera=dict(fx,fy,cx,cy))` | 真实主点（误差归零） |
| **无内参** | 只给 `image_shape=(H,W)` | 图像中心 `(W/2, H/2)`（有微小残留） |

实测（合成共面人体，真实主点 vs 图像中心）：
yaw=30° → 主点 0.03° / 图像中心 0.62°；yaw=45° → 0.06° / 0.87°。

### 2.6 坐标系与单位约定

* **图像坐标**：x 向右、y 向下（与 MediaPipe 一致），**像素**。
* **角度**：yaw、关节角均为**度**；yaw 为**绝对值**（0~90°）。
* **z_ref**：trunk 到相机的距离，由**调用方外部输入**。

---

## 3. 实现流程（Pipeline）

### 3.1 `solve(landmarks2d, d0=None, z_ref=None)` 逐步

```
1.  _prepare_2d        归一化→像素；取 (xy, vis)
2.  检查点数 / 关键点有限性（TRUNK_INDEX 4 点）
3.  trunk_frame_2d     → (up, right, forward)
4.  shoulder_width_px  → d_pix
5.  _resolve_d0        → d0_used（显式 d0 > self.d0 > 默认先验 DEFAULT_D0=100）
6.  _record_d0(d0_used) 记入 d0_history
7.  yaw_from_width      → yaw（绝对值）
8.  joint_angles_2d     → {hip, elbow, shoulder: {corrected, raw}}
    joint_angles_both_sides_2d → 左右两侧
9.  返回 Pseudo2DResult
```

### 3.2 数据流总览

```
pose_landmarks (2D)
   │
   ├─ 躯干局部系: up / right / forward
   ├─ d_pix → cos(yaw)=d_pix/d0 → yaw
   └─ 关节角: 2D 像素角(raw) / yaw 校正后(corrected)
```

### 3.3 对外接口

```python
from landmarks.Pseudo3d import Pseudo3D, estimate_trunk_yaw, estimate_yaw_sequence

# 有内参（推荐）
solver = Pseudo3D(camera=dict(fx=743.3, fy=743.4, cx=956.8, cy=540.9),
                  image_shape=(1080, 1920))
# 无内参（主点退回图像中心）
solver = Pseudo3D(image_shape=(1080, 1920))

# 单帧
res = solver.solve(pose_landmarks, d0=99.1, z_ref=3.0)
res.yaw, res.d_pix, res.d0, res.d0_mean
res.up, res.right, res.forward
res.joint_angles["hip"]["corrected"], res.joint_angles["hip"]["raw"]

# 序列（未给 d0 → 自动取本序列最大肩宽）
yaws, results = estimate_yaw_sequence(frames, camera=cam, image_shape=(H, W), z_ref=3.0)

# 一行调用
yaw = estimate_trunk_yaw(pose_landmarks, camera=cam, image_shape=(H, W), d0=99.1, z_ref=3.0)
```

**方法一览**

| 方法 | 说明 |
|---|---|
| `trunk_frame_2d(uv)` | → (up, right, forward) |
| `shoulder_width_px(uv)` | → d_pix（肩线 ⊥ up 分量） |
| `yaw_from_width(d_pix, d0)` | → yaw 绝对值 |
| `rectify_pixels(uv, yaw, z_ref)` | 2D 透视校正 |
| `joint_angles_2d(uv, yaw, z_ref)` | {hip,elbow,shoulder: {corrected, raw}} |
| `joint_angles_both_sides_2d(...)` | 左右两侧 |
| `solve(lm2d, d0, z_ref)` | → `Pseudo2DResult` |
| `d0_history` / `d0_mean` | 每帧 d0 记录 / 均值 |

### 3.4 结果字段（`Pseudo2DResult`）

| 字段 | 含义 |
|---|---|
| `yaw` | 躯干 yaw 绝对值（度）；失败 None |
| `d_pix` | 肩宽像素（⊥ up 分量） |
| `d0` | 本帧使用的 d0 |
| `d0_mean` | 历史 d0 均值 |
| `up / right / forward` | 躯干局部系 (2,) |
| `joint_angles` | `{name: {corrected, raw}}` |
| `joint_angles_lr` | `{left, right}` |
| `z_ref` | 本次校正用的 z_ref |

### 3.5 异常与降级

| 情况 | 行为 |
|---|---|
| 点数不足（< max(TRUNK_INDEX)） | `yaw=None`，其余保持 None |
| 躯干点含 NaN | `yaw=None` |
| `up` 退化（肩中=髋中） | `yaw=None` |
| `d_pix` 为 0（肩线退化） | `yaw=None` |
| `d0` 缺失 | 用 `DEFAULT_D0=100` |
| `z_ref` 缺失 | `rectify_pixels` 尝试 `last_z_ref`；仍无 → 不校正（corrected=None） |
| 关节角三点缺/退化 | 该关节角返回 None |

### 3.6 序列模式（auto-d0）

`estimate_yaw_sequence(frames, ...)`：
1. 未给 d0 → 先扫全部帧取 `shoulder_width_px` 最大值（排除 nan）当 d0；
2. 再逐帧 `solve`。

单帧/无序列时 d0 不会自动定标，应显式给 d0。

---

## 4. 注意事项（易踩坑）

1. **yaw 只有绝对值**（0~90°），无法区分左右转（按 Q1 的约定）。
2. **d0 是尺度先验**：d0 错了 → yaw 整体偏。单帧无 d0 会用 100（一个常数先验，不通用）；
   推荐给 d0，或用序列 auto-d0。
3. **内参只影响 `cx, cy`**（旋转轴心）；无内参用图像中心近似会有残留（实测 0.6~0.9°）。
   `fx, fy` 对角度无影响。
4. **z_ref 是外部输入**：直接用调用方给的值；其准确性决定校正效果量级。
5. **共面前提**：关节角校正只在肩-肘-髋共面时成立；bentover-fly（躯干前倾）不满足。
6. **不要用 world landmarks**：深度不准，尤其人体转动时。
7. **不要用 `x*1/cos(yaw)`** 直接改像素（忽略了旋转轴/深度）。
8. `d0_history` 记录的是每帧**实际使用的 d0**（便于比较判断），不是 d_pix。

---

## 5. 已知局限与风险

| 项 | 说明 |
|---|---|
| yaw 符号 | 只有绝对值；左右转向需后续改进（肩线倾斜） |
| 默认 d0=100 | 常数先验，不随分辨率/距离自适应 |
| 共面假设 | bentover-fly 等非共面动作残差大 |
| 主点近似 | 无内参时残留 0.6~0.9°（主点偏 3.2px） |
| z_ref | 外部给定，未做敏感性验证 |
| 真实数据 | 验证用合成共面人体；**尚未用真实 MediaPipe 输出回归** |

---

## 6. 验证结果（`tools/verify_pseudo3d.py`）

合成共面人体，真实内参 (fx=fy=743.35, cx=956.80, cy=540.86), 1920×1080。

| 项 | 结果 |
|---|---|
| yaw（d0=99.11） | ±15/30/45/60° 误差 ≤ 0.13° |
| 关节角校正（±30/45°） | 残差 ≤ 0.06°；未校正 raw 最大差 ~9° |
| 有内参 vs 无内参 | 主点 0.03~0.06° / 图像中心 0.62~0.87° |
| d0 缺省（单帧） | 默认先验 100 → yaw≈30.8°（真值 30） |
| 序列 auto-d0 | d0=99.11 → yaw=[0.0, 14.94, 29.89, 44.87] |
| 退化（2 点） | yaw=None |

---

## 7. 维护提示

* 改任何公式 → 跑 `python tools/verify_pseudo3d.py` 回归。
* `DEFAULT_D0` 是全局默认先验，改它会影响「单帧无 d0」的所有结果。
* `z_ref` 的符号/量级不要随意改，且需外部保持稳定。
* 新增接口时说明：输入输出、坐标系、单位、时间戳格式、异常处理。
