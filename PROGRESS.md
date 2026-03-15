# SEIA 项目进度

## 当前阶段
**Step 34 自演化验证 + 根因诊断**。发现 tanh 饱和是学习效果差的根因。自演化机制（EXPAND/FREEZE/RECYCLE）已验证可触发。

## 当前状态
自演化管线已搭建（自动冻结 + EvolutionRunner + 事件检测），机制均可触发。但 Hebbian 学习在 tanh 激活下无法收敛（activation=none 时完美收敛到 0.0000）。需先解决激活函数/数据归一化问题。

## 下一步（阻塞项）
- **解决 tanh 饱和问题**：选项：(1) 数据归一化到 tanh 可表达范围 (2) 换激活函数 (3) 让激活可演化
- 解决后重新运行自演化验证（ShiftSequence → Rule110）

## 自演化验证路线图
1. ShiftSequence → Rule110（当前，阻塞于 tanh 问题）
2. GameOfLife → HeatDiffusion（2D 跨模态适应）
3. ReactionDiffusion（高复杂度）
4. MNIST / CIFAR（分类任务端到端）

## 待解决问题（按优先级）

#### #21 tanh 饱和导致学习无法收敛（P0，Step 34 发现）
**根因**：tanh 输出 [-1,1]，数据超出此范围时误差永远无法归零。activation=none 时完美收敛。
**影响**：所有非 [0,1] 归一化的数据源。MNIST 之所以能到 84% 是因为像素已在 [0,1]。
**待决策**：数据归一化 / 换激活 / 可演化激活

#### #20 EXPAND 大 width 过度分裂（P2，已缓解）
**已修复**：自适应 `min_receptor_length` 下限保护。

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
- [x] Step 34 自演化验证：自动冻结 + EvolutionRunner + 机制验证（EXPAND/FREEZE/RECYCLE 均可触发）+ 根因诊断（tanh 饱和）（2026-03-15）
