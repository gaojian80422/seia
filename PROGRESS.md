# SEIA 项目进度

## 当前阶段
**v2 实现完成**。Phase 1 (v1, Step 0-29) + v2 重写 (Task 0-15) 完成。

## 当前状态
v2 核心实现完成：16 Task 全部完成，71 测试通过，MNIST 实验 45%（单 Cell 容量不足，预期内）。

## 下一步
- 提升 MNIST 准确率：增大 width / 启用 EXPAND 生长 / 调参
- 解决 `_multi_layer_learn()` 反向传播问题（P2，改为真正的分层局部 Hebbian）
- 集成 Link exchange 到 System.step()
- 实现 Jacobi 同步推理
- 实现 SI/AP 评价维度

## 待解决问题（按优先级）

#### #21 _multi_layer_learn 使用全局反向传播（P2，v2 审查发现）
**现状**：多层学习路径通过 autograd 计算全局梯度，等价于反向传播，与 spec §4.3 局部 Hebbian 和 principles "无反向传播" 原则不一致。数学结果正确。
**行动**：实现真正的分层局部学习，每层维护 μₙ 和 εₙ。

#### #22 Link 未集成到 System.step()（P2，v2 审查发现）
**现状**：EXPAND 创建 Link 但 step() 中未调用 exchange()。
**行动**：在 System.step() 中增加 peer exchange 阶段。

#### #23 EXPAND 阈值硬编码（P3，v2 审查发现）
**现状**：使用 `variance > mean_err * 0.5` 硬编码，spec 要求自适应策略。
**行动**：后续实现 Z*sigma 自适应阈值。

#### #19 Patch 信息量瓶颈（P3，Step 19 发现）
**现状**：v2 通过 Receptor 重新设计，待验证是否解决。

#### #20 旧实验脚本未迁移（P3，Step 20）
**现状**：`experiments/step0~19` 引用旧模块，失效。v2 实现后视需求重写。

## 已完成
- [x] Phase 1 完成（Step 0-29，150 测试通过，v1 encoder-decoder 架构）
- [x] v2 架构设计：spec v5.0 重写 + principles 2 处更新 + 设计文档（2026-03-15）
- [x] v2 实现计划：15 Task / 4 Chunk + 2 轮审查通过（2026-03-15）
- [x] v2 实现完成：16 Task / 71 测试通过 / MNIST 45%（2026-03-15）
