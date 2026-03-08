# SEIA 项目进度

## 当前阶段
Phase 1：PyTorch 纯算法验证。**Step 0 已完成，Step 1 已完成，Step 2 已完成。**

## 当前状态
- Step 0（1D 位移预测）验证通过：512 步训练，100% argmax 准确率，FM 为正
- Step 1（Rule 110 横向分裂）验证通过：横向分裂触发、双节点协作训练、融合效果确认
- Step 2（Game of Life 冻结 + 挑战）验证通过：冻结 + 规则漂移 + 挑战者胜出
- 核心代码：`src/{config,data,node,fm,lateral,topology,bifurcation,freezing}.py`
- 实验脚本：`experiments/{step0_1d_shift,step1_rule110,step2_game_of_life}.py`
- 155 个测试全部通过
- 上次更新：2026-03-08

## Step 2 新增模块
- `src/freezing.py` — 冻结追踪器 + 挑战机制（NodeState 状态机，spec §8）
- `src/data.py:GameOfLifeGenerator` — Game of Life 数据生成器（支持规则变体 B3/S23, B36/S23 等）
- `src/topology.py:Topology2D` — 2D 拓扑管理（2D 位置、4 方向邻居、横向连接）
- `src/config.py` — 新增冻结/挑战参数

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

### Step 2: GoL 上节点收敛极快
4×4 视野的 GoL 局部规则简单，68 步即达冻结条件（误差 3e-5）。
freeze_error_threshold 必须随任务复杂度调整。

### Step 2: 规则漂移有效触发挑战
从 B3/S23 切换到 HighLife B36/S23 后，冻结节点误差跳到 ~0.16，15 步触发挑战。
比纯重置初始状态有效得多（纯重置不改变规则，节点泛化性足以应对）。

### Step 2: 克隆+变异的挑战者快速适应
挑战者仅 86 步胜出——旧知识大部分仍有效（B3/S23 规则不变），只需适应新增 B6 规则。
详见 `devlog/step2-findings.md`。

## 已解决的阻塞项

### #1 预测编码更新规则 → 局部梯度下降
**决策**：`Δw = -lr × ∂(prediction_error²)/∂w`，逐节点局部计算，独立 optimizer。
**代码**：`src/node.py:SEIANode.local_update()`

### #3 横向连接的数学定义 → spec §5.2.1
**决策**：三步流程（独立预测 → 交换预测误差 → 残差修正融合）。
**代码**：`src/lateral.py:LateralConnection`

### #4 FM 时间窗口 → 100 步
**实现**：`src/fm.py:FMTracker(window_size=100)`

### #5 分裂触发阈值 → Phase 1 预设
**代码**：`src/bifurcation.py:BifurcationTrigger`

### #6 挑战胜出阈值 → Phase 1 预设
**决策**：挑战者误差低于冻结节点 5%（challenge_win_margin=0.05），持续 15-50 步。
**代码**：`src/freezing.py:FreezingTracker`

## 待解决问题（按优先级）

### 优先级 1：Step 3 实验需要

#### Step 3 训练循环
**行动**：热传导方程，从二进制到连续值的跨域适应。

### 优先级 2：Phase 1 实验需要

#### #7 生成代价 C_spawn 的值（spec §4.4）
**行动**：设为等价于 100 训练步计算量的 FM 值。Phase 1 暂设为 0 简化。

### 优先级 3：Phase 2+ 需要

#### #8 公共基金税率（spec §11.2）
#### #9 Phase 1 FM 退化（spec §9.3） — 已记录
#### #10 备份/持久化策略（spec §16）
#### #11 变异到独立的边界（spec §7.5）
#### #12 变量命名映射表 — 已完成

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
- [x] Step 2 完成：Game of Life + 冻结 + 规则漂移挑战 + 155 测试通过（2026-03-08）

## 下一步行动
1. Step 3：热传导方程，从二进制到连续值的跨域适应
2. 考虑 Step 2.1：HighLife 等规则变体的自动切换 + 持续适应
3. 更大网格（32×32+）验证 2D 横向分裂的规模效果
