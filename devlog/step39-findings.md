# Step 39: DEEPEN 纵向加深机制

## 实现

跨 Cell PC 层级：parent cell 观察 child 的 μ[:pi_bandwidth]，通过 Jacobi 双向消息传递。

触发条件：stagnant cell 无法 EXPAND（receptor 太小）且 depth < max_depth。

运行时修复：
1. parent 需观察所有 children 的 μ（含 frozen），否则空列表崩溃
2. _cleanup_orphan_parents 需先修剪已移除的 children 引用
3. _check_expand_adaptive 需防护 _baseline_std=None

## 验证结果

Rule110 管线（obs_dim=16, 1000 步）：
- D1 (DEEPEN 触发): PASS — 4 次 DEEPEN 事件
- D2 (误差改善): FAIL — 有 DEEPEN 时最终误差更高（1.13 vs 1.00）
- D3 (持续学习): PASS — 后半段误差 < 前半段

## 分析

DEEPEN 机制正常工作但效果有限。根因：parent cell 是单层 linear + none 激活，只提供线性约束，深度增益需要非线性。parent 带来了训练开销但表达力增益不足。

后续改进方向：
- parent 应使用非线性激活（tanh/relu），通过 change_activation 变异可自然演化
- 或 DEEPEN 时强制给 parent 加非线性（违反自演化原则但更实用）
- 更长训练时间可能让 parent 的线性约束（正则化效果）展现价值
