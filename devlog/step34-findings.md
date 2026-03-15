# Step 34: 自演化验证 — ShiftSequence → Rule110

## 实验配置
- Phase 1: ShiftSequence(width=32) × 1000 步
- Phase 2: Rule110(width=32) × 1000 步
- Seed: width=8, 单层 linear+tanh, CUDA

## 结果

| Phase | 初始 err | 最终 err | Cells | Frozen | EXPAND | FREEZE | RECYCLE |
|-------|---------|---------|-------|--------|--------|--------|---------|
| ShiftSequence | 1.2960 | 1.2793 | 1 | 1 | 0 | 1 | 0 |
| Rule110 | 2.3780 | 3.8599 | 1 | 1 | 0 | 0 | 0 |

成功标准：S2 S5 通过，S1 S3 S4 失败。

## 关键发现

### F1: Hebbian 学习在时序预测上效果很弱（P0）

ShiftSequence 是最简单的 one-hot 循环（32 维），但 1000 步后误差仅降 1.3%（1.30→1.28）。对比 MNIST 场景（Step 32 width=64 达到 84%），差异巨大。

**根因分析**：
- MNIST 实验中 observation = target_frame（含标签），系统在"重建"输入
- 时序预测中 observation = next_frame，系统需要从当前状态**预测下一步**
- Hebbian 学习 ΔW = lr · ε · μᵀ 在重建任务上有效（最小化 ε 即可），但预测任务需要捕获时序关系
- 当前 PC 架构只有一步 observation → μ → predict(observation)，没有时序记忆

**这是架构层面的问题**：标准预测编码假设输入是静态的，时序预测需要某种记忆机制（μ 持久化、时间窗口、或 RNN 风格的状态更新）。

### F2: 过早冻结 — FM>=0 阈值太松（P1）

step=118 时 FM=0.000002 触发冻结。Cell 还没有真正学会（误差仍很高），只是误差方差碰巧很低（因为学习效果本来就弱，误差一直在高位平台）。

**修复方向**：
- 冻结条件应加入绝对误差要求：不仅方差低，误差本身也要足够低
- 或 FM 阈值从 >= 0 改为 > positive_threshold

### F3: 冻结阻断演化 — 单 Cell 冻结 = 系统死亡（P0）

Cell 冻结后 state=FROZEN，`_structure_decisions` 中 EXPAND 跳过 FROZEN Cell。当只有一个 Cell 且它被冻结时，系统完全失去演化能力。Phase 2 环境切换后，系统无法分裂、无法学习、无法适应。

**修复方向**：
- 冻结不应阻止 EXPAND：即使 Cell 自身冻结，如果环境变化（误差突然升高），应能分裂出新的 ACTIVE 子代
- 或者：环境变化时解冻（AP 检测到误差上升 → 解冻）

## 结论

自演化框架的核心问题不在 EXPAND/淘汰机制本身，而在更基础的两层：
1. **时序预测能力缺失**：当前 PC 架构不支持真正的时序预测
2. **冻结-演化矛盾**：冻结应保护知识，不应阻止结构演化

下一步应先解决 F1（时序预测能力），否则 EXPAND/冻结/淘汰都无法在时序任务上验证。
