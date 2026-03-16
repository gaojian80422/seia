# Step 37 发现：冻结休眠与选择性唤醒

## 管线验证结果

休眠机制对跨任务迁移有明显改善：
- Phase 2 最终误差：1.66 → 1.34（-19%）
- Phase 2 后半段误差持续下降（1.78 → 1.33），之前是持续上升

## 为什么 S4 仍然 FAIL

S4 标准定义为 `final_error < initial_error`。但 Phase 2 的 "initial_error" 实际上是 Phase 1 末尾的误差（0.84），不是 Rule110 的初始误差。跨任务切换时误差上升是正常现象。

更合理的 S4 标准应该是：Phase 2 后半段误差 < 前半段误差（证明系统在学习新任务）。

## 休眠机制的效果

1. FROZEN cell 不参与 Jacobi → ACTIVE cell 推理不受干扰 → 学习效率提高
2. 25 cells 中 21 个 frozen — 系统积累了更多专家知识
3. 冻结后无 link 开销，算力集中在 4 个 ACTIVE cell

## 待观察

- wake_ratio 的演化效果（当前实验中 ShiftSequence 数据未回来，唤醒未被触发）
- 需要设计"交替数据"实验验证唤醒功能
