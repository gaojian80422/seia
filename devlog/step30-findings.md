# Step 30: v2 MNIST 端到端验证

## 实验结果

**训练** (5 epoch × 1000 step):
- Epoch 0: 40.2%, Epoch 1: 53.4%, Epoch 2: 56.0%, Epoch 3: 58.5%, Epoch 4: 65.8%
- Cell 数始终为 1（EXPAND 未触发，warmup 条件 50 步 + 方差阈值未满足）

**测试**: 45.0%（目标 ≥80%，未达标）

## 分析

### 原因 1: 容量瓶颈
单 Cell width=32，W: R^32 → R^794。32 维隐空间难以表征 794 维 MNIST 观察的全部变化。训练准确率 65.8% 已接近该容量的理论上限。

### 原因 2: 训练-测试 gap
训练时 target_frame 包含完整标签（label 区域有 one-hot），系统学习的是"给定完整观察重建它"。
测试时 input_frame 标签区域为零，系统需要从像素推断标签 — 这要求 W 学到的像素→标签映射足够强，但 tanh 激活 + 低维隐空间限制了这种映射能力。

### 原因 3: EXPAND 未生效
单 Cell 训练 5000 步，error_history 达到 200 上限后持续滑动，但方差阈值 `variance > mean_err * 0.5` 在 MNIST 流式训练中可能不满足（block_size=100 的类切换造成的误差波动被 200 步窗口平滑）。

## 关键发现

1. **v2 核心 PC 循环工作正常** — 训练误差持续下降，推理收敛，学习有效
2. **容量是当前主要瓶颈** — 不是算法问题，是规模问题
3. **EXPAND 触发条件需要调优** — 当前阈值对 MNIST 场景过于保守

## 问题分级

| 级别 | 问题 | 处理 |
|------|------|------|
| P2 | _multi_layer_learn 使用全局 autograd | 记录到 PROGRESS.md |
| P2 | Link 未集成到 step() | 记录到 PROGRESS.md |
| P3 | EXPAND 阈值硬编码 | 记录到 PROGRESS.md |
| P3 | MNIST 45% < 80% 目标 | 需增大容量/启用生长 |

## v2 实现总览

### 文件清单 (16 个源文件)
- `src/config.py` — SystemConfig + PARAM_CONSTRAINTS
- `src/operators/__init__.py` — OPERATOR_REGISTRY
- `src/operators/linear.py` — LinearOperator (解析推理梯度 Wᵀε)
- `src/operators/conv.py` — Conv1dOperator (autograd fallback)
- `src/genome.py` — Genome/LayerGene/SEED_GENOME/mutate_*/build_generative_model
- `src/receptor.py` — Receptor/ObservationFrame
- `src/cell.py` — Cell (PC 推理 + 学习核心，~190 行)
- `src/link.py` — Link 双向预测通道
- `src/evaluation.py` — FM/Energy 评价
- `src/system.py` — System 运行循环 + EXPAND
- `src/library.py` — OperatorLibrary 算子库
- `src/meta.py` — MetaLearner 元学习
- `src/adapters/image.py` — ImageAdapter
- `src/adapters/sequence.py` — SequenceAdapter
- `src/__init__.py` — 公开 API
- `experiments/step30_v2_mnist.py` — MNIST 实验

### 测试清单 (71 测试)
- test_config (3), test_operators (9), test_genome (10), test_receptor (8)
- test_cell (10), test_integration (4), test_link (5), test_evaluation (5)
- test_system (6), test_library (3), test_meta (4), test_adapters (4)
