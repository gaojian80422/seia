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

## 经验（Step 2 验证）
- GoL 上节点收敛快，`freeze_error_threshold` 需随任务调整
- 规则漂移（如 B3/S23→HighLife）比纯重置初始状态更有效触发挑战
- 克隆+变异的挑战者快速适应新规则（旧知识大部分有效）
