# SEIA 项目进度

## 当前阶段
Phase 1：PyTorch 纯算法验证。**Step 0 已完成，Step 1 已完成。**

## 当前状态
- Step 0（1D 位移预测）验证通过：512 步训练，100% argmax 准确率，FM 为正
- Step 1（Rule 110 横向分裂）验证通过：横向分裂触发、双节点协作训练、融合效果确认
- 核心代码：`src/{config,data,node,fm,lateral,topology,bifurcation}.py`
- 实验脚本：`experiments/{step0_1d_shift,step1_rule110}.py`
- 108 个测试全部通过
- 上次更新：2026-03-08

## Step 1 新增模块
- `src/lateral.py` — 横向连接（lateral_head + 残差融合，spec §5.2.1）
- `src/topology.py` — 多节点拓扑管理（位置列表、邻居关系）
- `src/bifurcation.py` — 分裂触发（纵向=误差平台期，横向=PI 方差代理）
- `src/data.py:Rule110Generator` — Rule 110 细胞自动机数据生成器

## 关键发现

### Step 0: 预测接口带宽瓶颈
8 维 PI 对 16 维 one-hot 存在固有重建误差（MSE ~0.028），argmax 100% 正确。
这在 Step 1 中成功推动了横向分裂。

### Step 1: 融合公式方向修正
原始残差修正 `z' = z + α*err_BA` 导致 alpha 爆炸（→1.2+），因为正 alpha 放大自身信号而非信息共享。
修正为 `z' = z + α*err_AB`（A 接收自己对 B 的预测误差 = A 不知道的 B 的信息），加 clamp 限制。
详见 `devlog/step1-findings.md`。

### Step 1: 横向融合理论上限
Rule 110 仅 1/16 边界信息可通过横向共享，实测融合改善 ~1.6%。
Game of Life（Step 2）有更多边界依赖，预期改善更大。

### Step 1: PI 方差需要 warmup
PI 方差在初始阶段（随机权重）就很高（~0.058 >> 阈值 0.01），需 200 步 warmup 防止过早分裂。

## 已解决的阻塞项

### #1 预测编码更新规则 → 局部梯度下降
**决策**：`Δw = -lr × ∂(prediction_error²)/∂w`，逐节点局部计算，独立 optimizer。
**理由**：Rao & Ballard 1999 标准实现，PyTorch autograd 天然支持。
**代码**：`src/node.py:SEIANode.local_update()`

### #3 横向连接的数学定义 → spec §5.2.1
**决策**：三步流程（独立预测 → 交换预测误差 → 残差修正融合）。
**α 可学习**，初始 0.01。每个节点最小化主预测误差 + 横向预测误差。
**代码**：`src/lateral.py:LateralConnection`

### #4 FM 时间窗口 → 100 步
**实现**：`src/fm.py:FMTracker(window_size=100)`

### #5 分裂触发阈值 → Phase 1 预设
**纵向**：α=1e-4, N=50（误差变化率低于阈值持续 50 步）
**横向**：PI 输出时间方差作为熵代理，β=0.01
**代码**：`src/bifurcation.py:BifurcationTrigger`

## 待解决问题（按优先级）

### 优先级 1：Step 2 实验需要

#### Step 2 训练循环
**行动**：Game of Life 2D 扩展 + 冻结 + 挑战循环。

### 优先级 2：Phase 1 实验需要

#### #6 挑战胜出阈值（spec §8.3）
**行动**：初始值为低 10%、持续 50 步。经验调优。

#### #7 生成代价 C_spawn 的值（spec §4.4）
**行动**：设为等价于 100 训练步计算量的 FM 值。Phase 1 暂设为 0 简化。

### 优先级 3：Phase 2+ 需要

#### #8 公共基金税率（spec §11.2）
**行动**：初始值为每笔专利交易的 5%。

#### #9 Phase 1 FM 退化（spec §9.3）
**已记录**：Phase 1 带宽和延迟项为零，FM = ΔAccuracy / (params × activations)。

#### #10 备份/持久化策略（spec §16）
**行动**：Phase 1 每次关键事件保存 state dict。

#### #11 变异到独立的边界（spec §7.5）
**行动**：节点首次 FM > 0 时成为独立个体。

#### #12 变量命名映射表
代码已使用与 spec 一致的命名：`prediction_interface`、`observation_frame`、`prediction_error`、`fm_value` 等。

## 已完成
- [x] 项目初始化
- [x] 设计文档 principles.md v3.1 + spec.md v3.1
- [x] Claude Code 配置（rules、skills、agents）
- [x] #2 方向约定统一（2026-03-08）
- [x] 文档中文化与工作流重构（2026-03-08）
- [x] #1 预测编码更新规则 → 局部梯度下降（2026-03-08）
- [x] Step 0: 种子节点 + 1D 位移预测验证通过（2026-03-08）
- [x] #3 横向连接数学定义 → spec §5.2.1（2026-03-08）
- [x] #5 分裂触发阈值 → Phase 1 预设（2026-03-08）
- [x] Step 1 准备：spec 更新 + 模块实现 + 97 测试通过（2026-03-08）
- [x] Step 1 完成：多节点训练循环 + 横向分裂 + 融合公式修正 + 108 测试通过（2026-03-08）

## 下一步行动
1. Step 2：Game of Life 2D 扩展 + 冻结 + 挑战循环
2. 更新 spec §5.2.1 融合公式方向（err_AB 而非 err_BA）
3. 观察 2D 拓扑中横向连接的效果（更多边界依赖）
