# SEIA 项目进度

## 当前阶段
Phase 2 进行中。Phase 1（Step 0-3）已完成，**Step 4-5 已完成**。

## 当前状态
- Step 0-3（Phase 1）全部验证通过
- Step 4（反应扩散 + 纵向分裂）验证通过：5/5 标准达成
- Step 5（变异原语 + FM 引导）验证通过：4/4 标准达成
- 核心代码：`src/{config,data,node,fm,lateral,topology,bifurcation,freezing,vertical,mutation}.py`
- 实验脚本：`experiments/{step0_1d_shift,step1_rule110,step2_game_of_life,step3_heat_diffusion,step4_reaction_diffusion,step5_mutation}.py`
- 299 个测试全部通过（250 旧 + 49 新）
- 上次更新：2026-03-09

## Step 5 新增
- `src/mutation.py` — 变异原语引擎（**新建**）
  - 四种原语：`mutate_deepen`/`mutate_reduce`/`mutate_widen`/`mutate_narrow`
  - `ActivationTracker`：隐藏层激活追踪，支持 Narrow 决策
  - `MutationEngine`：FM 触发 + 类型选择 + snapshot/rollback + FM 验证循环
  - `collect_activations()`：forward hook 采集隐藏层激活
  - 外科手术模式：不修改 node.py，通过外部操作 encoder/decoder
- `src/config.py` — 8 个新字段（向后兼容）
  - `mutation_fm_threshold`, `mutation_stagnation_patience`, `mutation_validation_steps`
  - `mutation_deepen_hidden_width`, `mutation_widen_extra`, `mutation_narrow_min_width`
  - `mutation_narrow_percentile`, `mutation_activation_window`
- `experiments/step5_mutation.py` — 五阶段实验（基线→Deepen→Widen→Narrow→验证）
- `tests/test_mutation.py` — 38 个单元测试
- `tests/test_step5.py` — 11 个集成测试

## Step 5 关键发现

### 零初始化神经元可被精准识别移除
Widen 新增的 4 个零初始化神经元训练 200 步后仍低活跃，被 ActivationTracker 精确定位 [8,9,10,11] 并由 Narrow 移除。

### FM 引导全部接受，未触发回退
三次 FM 验证（Deepen/Widen/Narrow）均接受。Gray-Scott 场景下 PI 非瓶颈，变异安全但改善有限。需 PI 瓶颈场景验证回退。

### 核心模块零修改第三次验证（验证洞见九）
node.py 等 6 个核心模块未修改。mutation.py 通过外部操作实现所有变异。

### Deepen 后误差短期上升但长期恢复
Deepen 后误差升 270%，但最终降至基线的 44%（0.0135→0.0059）。

详见 `devlog/step5-findings.md`。

## Step 5 实验结果

| 指标 | 值 |
|------|------|
| 基线误差 | 0.0135 |
| 最终误差 | 0.0059（改善 56%） |
| Deepen | 接受（encoder 1→3 层） |
| Widen | 接受（隐藏层 8→12） |
| Narrow | 接受（12→8，精准移除） |
| FM 回退 | 0 次 |
| PI 宽度 | 全程 8（不变） |
| 总参数量 | 1096 → 2192 |

## Step 4 关键发现

### PI 压缩不构成瓶颈（验证洞见二）
8:1 压缩的 8×8 Gray-Scott patch：单层 MLP 误差从 0.268 持续下降到 0.00002，无真正平台期。

### 纵向分裂触发策略
平台检测在平滑收敛时不触发。方案：冻结条件满足时优先触发分裂。

### 纵向链训练可行
分裂后误差先上升后恢复，最终改善 79.6%。scale 参数可能变负。

### 核心模块零修改（验证洞见九）
`node.py`、`fm.py`、`freezing.py`、`bifurcation.py`、`lateral.py` 均未修改。

详见 `devlog/step4-findings.md`。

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
**行动**：Step 4 实验中已实现新鲜度监控，但 Gray-Scott 未触发。

#### #15 FM 回退验证（Step 5 发现）
**行动**：需在 PI 瓶颈场景（如 GoL 大网格）上验证变异回退机制。

## 已完成
- [x] Phase 1 完成（Step 0-3，189 测试通过）
- [x] Phase 1 方法论提炼：10 条洞见（2026-03-09）
- [x] Step 4 完成：反应扩散 + 纵向分裂 + 冻结/挑战 + 250 测试通过（2026-03-09）
- [x] Step 5 完成：变异原语 + FM 引导 + 299 测试通过（2026-03-09）

## 下一步：Step 6（算子库）

**数据**：多环境切换
**新机制**：冻结入库 + 特征身份码检索 + 从库挑战
**验证目标**：入库/检索完整链条 + 挑战者来源选择
**实现要点**：`src/operator_library.py` + 特征身份码相似度检索

## Phase 2 路线图

| Step | 数据 | 新机制 | 状态 |
|------|------|--------|------|
| Step 4 | 反应扩散 | 纵向分裂 | **已完成** |
| Step 5 | 复用 Step 4 | 变异原语 | **已完成** |
| Step 6 | 多环境切换 | 算子库 | 待开始 |
| Step 7 | MNIST | 语义区域 | 待开始 |
