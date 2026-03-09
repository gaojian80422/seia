# 冻结与原地挑战规则（详见 spec §8）

## 冻结条件（spec §8.1）
- 预测误差连续低于 `freeze_error_threshold` 持续 `freeze_patience` 步
- 冻结后 NodeState → FROZEN，参数 `requires_grad=False`
- 冻结节点仍产生预测，只是不再更新参数

## 特征身份码（spec §8.2）
- 冻结时一次性快照 PI 层的稳态输出模式
- 用于算子库相似度检索

## 原地挑战（spec §8.3）
- **触发**：冻结节点误差持续高于 `challenge_error_threshold` 达 `challenge_patience` 步
- **挑战者来源**：克隆冻结节点 + 变异（μ=0.1, σ=0.01）
- **比较方式**：同输入，冻结节点推理 + 挑战者训练
- **胜出条件**：挑战者误差持续低于冻结节点 `challenge_win_margin` 比例，达 `challenge_win_patience` 步
- **胜出后**：挑战者替换冻结节点，状态重置为 ACTIVE

## 实现
- `src/freezing.py`：`FreezingTracker`（逐节点状态机）+ `NodeState` 枚举
- 三态：ACTIVE → FROZEN → CHALLENGED → (ACTIVE 或 FROZEN)
- `src/config.py`：冻结/挑战相关参数

## 挑战触发的语义澄清（Step 2-6 验证）
- spec §8.3.1"FM 信号触发"：指环境变化导致冻结节点误差上升的信号
- 实际触发条件：`prediction_error > challenge_error_threshold`
- 环境漂移（规则变化/参数变化）是有效的间接触发方式
- **注意**：漂移有效性取决于数据状态——GoL 稳态对规则变化不敏感（洞见五 Step 6 补充）
- 挑战者来源选择（洞见五，Step 6 实现）：
  - 误差轻微上升（< frozen_error × `challenge_dramatic_multiplier`）→ 克隆+变异
  - 误差剧烈飙升（> frozen_error × `challenge_dramatic_multiplier`）→ 从算子库检索
  - 库中无足够相似算子（< `library_similarity_threshold`）→ 退回克隆+变异
  - **Step 6 发现**：GoL 规则切换+数据重置的误差跳升通常 15-30 倍，multiplier=3.0 下全部走库检索
- 挑战来源记录：`FreezingTracker.challenger_source`（"clone_mutate" 或 "library:op_XXXX"）

## 算子库集成（Step 6，详见 spec §12）
- 冻结时可选自动入库：`freeze(operator_library=lib)` → 返回 operator_id
- 记录 `frozen_snapshot_error`：用于挑战来源决策
- 挑战完成时可选标记：`complete_challenge(operator_library=lib, frozen_operator_id=id)` → 旧算子标记 SUPERSEDED
- **特征身份码局限**（洞见十四）：PI 编码只在同源节点间可比，跨源检索需功能性指标

## 阈值自适应策略（洞见七）

绝对阈值已迁移为自适应策略，绝对值保留为 warmup 期 fallback。

| config.py 参数 | 绝对值 fallback | 自适应方案 | 默认值 |
|----------------|----------------|-----------|--------|
| `freeze_error_threshold` | 0.01 | `mean(error[0:warmup]) * freeze_relative_ratio` | ratio=0.05 |
| `challenge_error_threshold` | 0.1 | `frozen_snapshot_error * challenge_relative_multiplier` | multiplier=10.0 |
| `freeze_patience` | 50 | 保持绝对值（步数不需自适应） | 50 |
| `challenge_patience` | 20 | 保持绝对值 | 20 |
| `challenge_win_patience` | 30 | 保持绝对值 | 30 |

- 实现位置：`src/freezing.py:FreezingTracker` 和 `src/bifurcation.py:BifurcationTrigger`
- config 字段：`adaptive_threshold_warmup=50`, `freeze_relative_ratio=0.05`, `challenge_relative_multiplier=10.0`
- warmup 期内使用绝对值 fallback，warmup 后切换为自适应

## 经验（Step 2-6 跨域验证）
- GoL 上节点收敛快，`freeze_error_threshold` 需随任务调整
- 规则漂移（如 B3/S23→HighLife）比纯重置初始状态更有效触发挑战
- **但**：GoL 稳态下规则切换不重置数据则误差不变（Step 6）——漂移有效性取决于数据活跃度
- 克隆+变异的挑战者快速适应新规则（旧知识大部分有效）
- 扩散率漂移（alpha 0.25→0.05）有效触发挑战（20 步触发，21 步挑战者胜出）
- Gray-Scott F/k 漂移（0.04,0.06→0.025,0.05）：10 步触发，20 步胜出
- 连续值域挑战速度快于离散域（热传导 21 步 vs GoL 86 步）
- 克隆+变异策略跨域一致有效，μ=0.1 无需调整
- **库挑战者与 clone_mutate 速度一致**：Phase B 101 步、Phase C 67 步胜出（Step 6）
