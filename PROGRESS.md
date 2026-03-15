# SEIA 项目进度

## 当前阶段
**v2 分层 PC 重构完成**。三个 P2/P3 问题 (#21/#22/#23) 全部解决。

## 当前状态
v2 分层 PC 重构完成：PCLayer 显式分层、Jacobi/Autonomous 双模式推理、Link 集成到 step()、自适应 EXPAND Z·σ 阈值。94 测试通过。

## 下一步
- 运行 MNIST 实验验证分层 PC 性能
- 提升 MNIST 准确率：增大 width / 启用 EXPAND 生长 / 调参
- 实现 SI/AP 评价维度

## 待解决问题（按优先级）

#### #19 Patch 信息量瓶颈（P3，Step 19 发现）
**现状**：v2 通过 Receptor 重新设计，待验证是否解决。

## 已完成
- [x] Phase 1 完成（Step 0-29，150 测试通过，v1 encoder-decoder 架构）
- [x] v2 架构设计：spec v5.0 重写 + principles 2 处更新（2026-03-15）
- [x] v2 实现完成：16 Task / 71 测试通过 / MNIST 45%（2026-03-15）
- [x] v2 分层 PC 重构：PCLayer + 双模式推理 + Link 集成 + 自适应 EXPAND / 94 测试通过（2026-03-15）
- [x] v1→v2 清理：旧实验归档到 experiments/v1_archive/，已完成计划归档（2026-03-15）
