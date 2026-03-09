# SEIA 项目进度

## 当前阶段
Phase 2 进行中。Phase 1（Step 0-3）已完成，**Step 4-6 已完成**。

## 当前状态
- Step 0-3（Phase 1）全部验证通过
- Step 4（反应扩散 + 纵向分裂）验证通过：5/5 标准达成
- Step 5（变异原语 + FM 引导）验证通过：4/4 标准达成
- Step 6（算子库）验证通过：5/5 标准达成
- 核心代码：`src/{config,data,node,fm,lateral,topology,bifurcation,freezing,vertical,mutation,operator_library}.py`
- 实验脚本：`experiments/{step0_1d_shift,step1_rule110,step2_game_of_life,step3_heat_diffusion,step4_reaction_diffusion,step5_mutation,step6_operator_library}.py`
- 363 个测试全部通过（345 旧 + 18 新）
- 上次更新：2026-03-09

## Step 6 新增
- `src/operator_library.py` — 算子库（**新建**）
  - `OperatorStatus`：ACTIVE / SUPERSEDED 枚举
  - `OperatorEntry`：算子条目（feature_identity_code + encoder/decoder deepcopy + 元数据）
  - `OperatorLibrary`：register / retrieve / instantiate_node / mark_superseded / reactivate
  - deepcopy 存储策略（与 mutation.py:snapshot_node 一致，支持变异后结构）
- `src/config.py` — 3 个新字段（向后兼容）
  - `challenge_dramatic_multiplier=3.0`：误差飙升判定倍率
  - `library_similarity_threshold=0.5`：库检索最低余弦相似度
  - `challenge_source_strategy="error_ratio"`：挑战者来源选择策略
- `src/freezing.py` — 最小扩展（完全向后兼容）
  - `freeze()` 新增可选 `operator_library` 参数，自动入库
  - `start_challenge()` 新增可选 `operator_library` + `current_error` 参数，挑战者来源选择
  - `complete_challenge()` 新增可选 `operator_library` + `frozen_operator_id` 参数，自动标记 SUPERSEDED
  - 新增 `frozen_snapshot_error` 和 `challenger_source` 属性
  - `_try_library_challenger()` 支持三种策略 + include_superseded
- `experiments/step6_operator_library.py` — 四阶段多环境实验
- `tests/test_operator_library.py` — 37 个单元测试（+11 新）
- `tests/test_step6.py` — 20 个集成测试
- `tests/test_freezing.py` — 新增 7 个策略测试

## Step 6 关键发现

### GoL 规则切换误差跳升幅度远超预期
冻结误差 ~0.008，切换规则+重置数据后误差跳到 0.12-0.25（15-30 倍）。dramatic_multiplier=3.0 下所有切换都判定为"剧烈飙升"。渐进式漂移需不重置数据，但 GoL 稳态对规则变化不敏感。

### PI 编码余弦相似度不适合跨源比较
不同随机种子训练的节点，PI 编码方向完全不同，相似度为负。特征身份码的价值在于同源节点的时序对比（历史版本回退），而非跨节点知识移植。

### 核心模块零修改第四次验证（洞见九）
node.py 等 8 个核心模块未修改。operator_library.py 独立新模块，freezing.py 仅增加可选参数。

### 库挑战者有效且快速收敛
Phase B 101 步胜出，Phase C 67 步胜出，与 clone_mutate 速度一致。

详见 `devlog/step6-findings.md`。

## Step 6 后续修复（4 个设计问题）

### P4：SUPERSEDED 库清空 → 环境感知状态管理
- `retrieve()` 新增 `include_superseded` 参数（SUPERSEDED 算子惩罚后可检索）
- `reactivate()` 方法允许旧算子"复活"
- 环境标签过滤：同标签算子排序优先

### P2：dramatic_multiplier 区分失效 → 可配置策略
- `challenge_source_strategy`：error_ratio（连续值域）/ library_first（离散域）/ clone_only（调试）
- 库检索启用 include_superseded，SUPERSEDED 算子也可作为挑战来源

### P1：PI 编码跨源不可比 → 文档化约束
- `retrieve()` docstring 明确跨源限制

### P3：GoL 稳态不敏感 → 已文档化（无代码改动）

## Step 6 实验结果

| 指标 | 值 |
|------|------|
| 库中算子 | 3（B3/S23, B36/S23, B368/S245）|
| ACTIVE 算子 | 1 |
| SUPERSEDED 算子 | 2 |
| Phase B 来源 | library:op_0000 |
| Phase C 来源 | library:op_0001 |
| Phase B 挑战步数 | 101 |
| Phase C 挑战步数 | 67 |
| 测试总数 | 363（+18 修复新增）|
| 回归 | 0 |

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

#### #16 特征身份码跨源可比性（Step 6 发现）
**行动**：当前 PI 编码不适合跨源比较。未来可考虑标准化或领域自适应方案。

#### #17 旧数据低频回放机制缺失（P3，spec §15.1）
**现状**：spec §15.1 设计了"旧数据不废弃，低频喂入以发现跨域共性结构"，当前实现完全缺失——每次环境切换丢弃旧数据。
**评估**：P3（观察级）。防遗忘已由冻结机制覆盖（§15.4），跨域共性发现的前提条件不满足（无多域同训、PI 编码跨源不可比）。
**行动**：Phase 3 多模态融合阶段或首次多域同训时实现。方案为实验脚本层 DataMixer，核心模块零修改。

## 已完成
- [x] Phase 1 完成（Step 0-3，189 测试通过）
- [x] Phase 1 方法论提炼：10 条洞见（2026-03-09）
- [x] Step 4 完成：反应扩散 + 纵向分裂 + 冻结/挑战 + 250 测试通过（2026-03-09）
- [x] Step 5 完成：变异原语 + FM 引导 + 299 测试通过（2026-03-09）
- [x] Step 6 完成：算子库 + 多环境切换 + 345 测试通过（2026-03-09）

## 下一步：Step 7（语义区域）

**数据**：MNIST
**新机制**：语义区域 + 掩码推理分类
**验证目标**：统计模式适应 + 分类准确率
**实现要点**：观察帧语义区域配置 + 训练/推理掩码切换

## Phase 2 路线图

| Step | 数据 | 新机制 | 状态 |
|------|------|--------|------|
| Step 4 | 反应扩散 | 纵向分裂 | **已完成** |
| Step 5 | 复用 Step 4 | 变异原语 | **已完成** |
| Step 6 | 多环境切换 | 算子库 | **已完成** |
| Step 7 | MNIST | 语义区域 | 待开始 |
