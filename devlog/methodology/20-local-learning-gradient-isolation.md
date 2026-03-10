# 二十、局部学习 = 梯度图不跨节点连通

**实验证据**: Step 11 发现 #3（detached 梯度隔离是局部学习的正确实现）

**提炼**: Step 11 的初版设计将所有 Tile 的预测误差 + lateral 误差合并为单一 loss，由一个 backward() 更新所有参数。这导致 lateral 误差的梯度推动 encoder 产生更"可预测"（即更简单、更低维）的 PI，准确率从 80% 暴跌到 46.8%——lateral 误差实质上在"惩罚"encoder 产生复杂编码。

**修复**：每 Tile 的 local_update() 完全独立（各自 backward），lateral 头用 detached PI 学习，修正量 detach 后作为"自由信息"注入 Tile。修复后无退化。

**核心洞见**: spec §2.1 的"局部学习"不仅意味着"每节点用自己的预测误差更新"，更严格地要求**梯度计算图不跨节点连通**。否则：
- 节点 A 的 loss 会通过共享计算图影响节点 B 的 encoder → 违反"独立学习"
- 辅助 loss（如 lateral）可能引入与主任务（预测）矛盾的梯度信号 → 能力退化

**与深度学习常规实践的对比**:
- 常规多任务学习：多个 loss 共享 backbone，联合优化 → 梯度冲突由 loss 权重平衡
- SEIA 局部学习：每节点一个 loss，一个 optimizer，一个独立的 backward → 零冲突

**与硬件实现的对应**: 在可重构芯片上，每个 Tile 是物理独立的处理单元，没有全局 backward pass。detached 方案精确模拟了这个物理约束——跨 Tile 的信息只能是值传递（detached tensor），不能是梯度传递。

**哲学对应**: principles.md 第二章"纯局部预测编码"、spec §2.1"学习纯局部——禁止全局 loss 反向传播"。Step 11 将这条原则从"禁止全局 loss"精确化为"禁止跨节点梯度连通"。

**指导意义**:
- **多 Tile/多节点设计**：每节点必须有独立的 optimizer + 独立的 backward
- **跨节点信息传递**：只允许 detached tensor（值传递），不允许梯度传递
- **辅助 loss（lateral/vertical）**：必须与主节点 loss 梯度隔离，使用独立的 optimizer
- **测试验证方法**：联合 backward 后检查各节点 encoder 梯度是否独立——如果不独立，说明梯度泄漏

**状态**: `初步`（Step 11 一个案例，但从代码 bug 到修复的过程提供了强证据）
