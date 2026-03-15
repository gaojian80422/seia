# SEIA 项目进度

## 当前阶段
**Step 33 基础设施完成**。CUDA 全链路支持 + EXPAND 修复 + SI/AP 三维评价。139 测试通过。

## 当前状态
三项基础设施改进完成：CUDA device 全链路传播、EXPAND 感受器下限保护（自适应 `max(obs_dim//16, 4)`）、SI/AP 计算 + 淘汰决策集成。

## 下一步
- **Step 34**：自演化验证（ShiftSequence → Rule110），自动冻结 + 环境切换 + 阶段化实验

## 自演化验证路线图
1. ShiftSequence → Rule110（当前，最小验证）
2. GameOfLife → HeatDiffusion（2D 跨模态适应）
3. ReactionDiffusion（高复杂度）
4. MNIST / CIFAR（分类任务端到端）

## 待解决问题（按优先级）

#### #20 EXPAND 大 width 过度分裂（P2，已缓解）
**已修复**：自适应 `min_receptor_length` 下限保护。待 width=128 重测验证。

#### #19 Patch 信息量瓶颈（P3，Step 19 发现）
**现状**：v2 通过 Receptor 重新设计，待验证是否解决。

## 已完成
- [x] Phase 1 完成（Step 0-29，150 测试通过，v1 encoder-decoder 架构）
- [x] v2 架构设计：spec v5.0 重写 + principles 2 处更新（2026-03-15）
- [x] v2 实现完成：16 Task / 71 测试通过 / MNIST 45%（2026-03-15）
- [x] v2 分层 PC 重构：PCLayer + 双模式推理 + Link 集成 + 自适应 EXPAND / 94 测试通过（2026-03-15）
- [x] v1→v2 清理：旧实验归档 + pytest.ini 配置（2026-03-15）
- [x] Step 31 MNIST 验证：测试 60.5%（+15.5%），泛化 gap 从 20.8%→0.6%（2026-03-15）
- [x] 对抗双路径集成：AdversarialWrapper + LayerGene 扩展 + PCLayer 适配 + toggle_adversarial 变异 / 120 测试通过（2026-03-15）
- [x] Step 32 Width 扫描：width=64 测试 84.0%（+23.5%），突破 80% 目标 / width≥128 EXPAND 崩溃（2026-03-15）
- [x] Step 33 基础设施：CUDA 全链路 + EXPAND 感受器下限 + SI/AP 三维评价 + 淘汰决策 / 139 测试通过（2026-03-15）
