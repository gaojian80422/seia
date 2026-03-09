# SEIA 项目进度

## 当前阶段
Phase 2 进行中。Phase 1（Step 0-3）已完成，**Step 4 已完成**。

## 当前状态
- Step 0-3（Phase 1）全部验证通过
- Step 4（反应扩散 + 纵向分裂）验证通过：5/5 标准达成
- 核心代码：`src/{config,data,node,fm,lateral,topology,bifurcation,freezing,vertical}.py`
- 实验脚本：`experiments/{step0_1d_shift,step1_rule110,step2_game_of_life,step3_heat_diffusion,step4_reaction_diffusion}.py`
- 250 个测试全部通过（189 旧 + 61 新）
- 上次更新：2026-03-09

## Step 4 新增
- `src/data.py:ReactionDiffusionGenerator` — Gray-Scott 反应扩散方程求解器
  - 参数预设（spots/maze/waves/mitosis）
  - 3 种初始条件（center_seed/random_seeds/stripe）
  - CFL 稳定性检查、clamp [0,1]
  - `set_parameters()` 环境漂移
- `src/vertical.py` — 纵向连接与链管理（**新建**）
  - `VerticalConnection`：母体→子代预测误差交换，可学习 scale（初始 0.01）
  - `VerticalChain`：多层纵向节点链，母体+子代列表+连接列表
  - detach 保证局部学习：子代梯度不流向母体
- `src/config.py` — 5 个新字段（向后兼容）
  - `adaptive_threshold_warmup`, `freeze_relative_ratio`, `challenge_relative_multiplier`
  - `vertical_scale_init`, `vertical_scale_max`
- `src/topology.py` — `NodeSlot2D` 新增 `vertical_chain` 字段，`Topology2D.spawn_vertical()`
- `experiments/step4_reaction_diffusion.py` — 五阶段实验（训练→分裂→链训练→漂移→挑战）
- `tests/test_reaction_diffusion.py` — 31 个数据生成器测试
- `tests/test_vertical.py` — 18 个纵向连接测试
- `tests/test_step4.py` — 9 个集成测试 + 3 个端到端测试

## Step 4 关键发现

### PI 压缩不构成瓶颈（验证洞见二）
8:1 压缩的 8×8 Gray-Scott patch：单层 MLP 误差从 0.268 持续下降到 0.00002，无真正平台期。
扩散型 PDE 在局部 patch 尺度上天然高冗余，PI 效率极高。
Phase 1 洞见二预判"反应扩散非线性斑图信息密度高"在局部 patch 不成立。

### 纵向分裂触发策略
平台检测（|Δε|/ε_avg < α）在平滑收敛时不触发——误差持续下降，无平台。
方案：冻结条件满足时优先触发分裂（先尝试加深，再确认不需要）。

### 纵向链训练可行
分裂后误差先上升后恢复，最终改善 79.6%。
scale 参数可能变负（母体反向利用子代信号）——可学习 scale 的设计合理性验证。

### 核心模块零修改（验证洞见九）
`node.py`、`fm.py`、`freezing.py`、`bifurcation.py`、`lateral.py` 均未修改。

详见 `devlog/step4-findings.md`。

## Step 4 实验结果

| 指标 | 值 |
|------|------|
| 非线性学习 | 0.268 → 0.000000 (>99%) |
| 纵向分裂 | 步 162（冻结条件驱动） |
| 链深度 | 2 |
| 分裂后改善 | 79.6% |
| 冻结 | 步 322 |
| 挑战触发 | 漂移后 10 步 |
| 挑战者胜出 | 漂移后 20 步 |
| FM 正值比例 | 69.3% |

## 已解决的阻塞项

### #1 预测编码更新规则 → 局部梯度下降
**代码**：`src/node.py:SEIANode.local_update()`

### #3 横向连接的数学定义 → spec §5.2.1
**代码**：`src/lateral.py:LateralConnection`

### #4 FM 时间窗口 → 100 步
**实现**：`src/fm.py:FMTracker(window_size=100)`

### #5 分裂触发阈值 → Phase 1 预设
**代码**：`src/bifurcation.py:BifurcationTrigger`

### #6 挑战胜出阈值 → Phase 1 预设
**代码**：`src/freezing.py:FreezingTracker`

## 待解决问题（按优先级）

### Phase 2 待解决

#### #7 生成代价 C_spawn 的值（spec §4.4）
**行动**：Phase 1 暂设为 0，Phase 2 需启用。

#### #13 阈值自适应机制（methodology 洞见七）
**行动**：Step 4 已新增 config 字段，实验中已使用 warmup 均值计算自适应阈值。

#### #14 数据新鲜度指标（methodology 洞见十）
**行动**：Step 4 实验中已实现新鲜度监控，但 Gray-Scott 未触发（未趋稳态到 10% 以下）。

## 已完成
- [x] Phase 1 完成（Step 0-3，189 测试通过）
- [x] Phase 1 方法论提炼：10 条洞见（2026-03-09）
- [x] Step 4 完成：反应扩散 + 纵向分裂 + 冻结/挑战 + 250 测试通过（2026-03-09）

## 下一步：Step 5（变异原语）

**数据**：复用 Step 4 Gray-Scott 或 GoL 大网格
**新机制**：四种变异原语（加宽/缩窄/加深/减层）+ FM 引导选择
**验证目标**：加宽改善、缩窄有效、FM 引导、PI 宽度不变
**实现要点**：`src/mutation.py` + FM 验证循环

## Phase 2 路线图

| Step | 数据 | 新机制 | 状态 |
|------|------|--------|------|
| Step 4 | 反应扩散 | 纵向分裂 | **已完成** |
| Step 5 | 复用 Step 4 | 变异原语 | 待开始 |
| Step 6 | 多环境切换 | 算子库 | 待开始 |
| Step 7 | MNIST | 语义区域 | 待开始 |
