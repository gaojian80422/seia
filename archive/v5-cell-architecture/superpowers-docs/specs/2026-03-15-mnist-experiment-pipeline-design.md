# MNIST 实验管线设计

## 目标
构建配置驱动的自动化实验管线，用于系统化提升 MNIST 准确率（当前 60.5% → 目标 ≥80%）。

## 实验策略
两阶段混合：先 width 扫描确定 Hebbian 单 Cell 表达力天花板，再叠加结构变化（多层 PC → EXPAND → 对抗路径）。轻量实验（5 epoch × 1000 样本），快速出趋势。

## 文件结构

```
experiments/
├── runner.py          # ExperimentRunner：配置驱动的实验执行器
├── sweep_mnist.py     # MNIST 扫描脚本（调用 runner）
└── step30_v2_mnist.py # 保留，不动
```

## 数据结构

### ExperimentConfig
一次实验的完整描述，平铺所有参数：

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| name | str | - | 实验名，如 "width=64" |
| width | int | 32 | μ 维度 |
| layers | list[LayerGene] \| None | None | None 则自动构造 `[LayerGene("linear", out_features=width)]` |
| pi_bandwidth | int | 8 | 通信带宽 |
| lr | float | 1e-3 | 权重学习率 |
| inference_steps | int | 5 | 推理迭代步数（映射到 Genome + SystemConfig.max_inference_steps） |
| inference_alpha | float | 0.1 | 推理步长 |
| max_cells | int | 50 | 最大 Cell 数 |
| inference_mode | str | "jacobi" | 推理模式 |
| expand_warmup_min | int | 30 | EXPAND warmup 最少样本 |
| expand_z_threshold | float | 2.0 | EXPAND Z 阈值 |
| meta_enabled | bool | False | 元学习开关 |
| epochs | int | 5 | 训练 epoch 数 |
| steps_per_epoch | int | 1000 | 每 epoch 步数 |
| test_samples | int | 200 | 测试样本数 |
| test_inference_steps | int | 20 | 测试推理步数 |

### EpochMetrics
单 epoch 指标：epoch、accuracy、mean_error、cell_count。

### ExperimentResult
单次实验结果：config、epoch_metrics、test_accuracy、train_accuracy、cell_count、duration_seconds。

## Runner 核心逻辑

### ExperimentRunner.run(config)
1. config → Genome + SystemConfig 参数映射：
   - `width` → `Genome.width`（μ 维度，即最高层表征的大小）
   - `layers` 为 None 时构造 `[LayerGene("linear", out_features=width)]`。注意 `build_generative_model` 会将最后一层 `out_features` 覆写为 `obs_dim`(794)，`width` 实际控制的是 `Genome.width`
   - `inference_steps` → 同时写入 `Genome.inference_steps` 和 `SystemConfig.max_inference_steps`，确保 Jacobi/Autonomous 两种模式行为一致
   - 其余字段按名称直接映射
2. 创建 System + MNISTGenerator
3. 训练循环，每 epoch 收集 EpochMetrics（accuracy、mean_error、cell_count）。`train_accuracy` 取最后一个 epoch 的 online accuracy（每步先 `system.step` 完成推理+学习，再 `root.predict()` 取预测结果，与现有代码一致）
4. 测试循环：调用 `cell.infer(obs, steps=config.test_inference_steps)`，语义 dropout 屏蔽标签
5. 返回 ExperimentResult

### ExperimentRunner.sweep(configs)
顺序执行所有 config（GPU 内存限制，不并行），每次实时打印 epoch 进度。每个实验完成后 `del system` + `torch.cuda.empty_cache()` 释放 GPU 内存。全部完成后输出对比表格，按测试准确率降序排列。

对比表格格式：
```
| 实验名     | 训练 acc | 测试 acc | Cells | 耗时  |
| width=32  | 61.1%   | 60.5%   | 1     | 45s  |
| width=64  | 72.3%   | 71.8%   | 1     | 52s  |
```

## Sweep 脚本设计

4 个 Phase 函数，每个返回 `list[ExperimentConfig]`：

### Phase 1: width_sweep()
扫描 width = 32, 64, 128, 256，单层 Cell，隔离表达力变量。

### Phase 2: depth_sweep(best_width)
最优 width 上叠加 2 层、3 层 PC。中间层维度均使用 `best_width`，示例：2 层 = `[LayerGene("linear", best_width, "tanh"), LayerGene("linear", best_width, "tanh")]`。`build_generative_model` 会将最后一层覆写为 `obs_dim`。实际效果：第一层为 width→width 的特征变换层（配合 tanh 激活提供非线性深度），第二层为 width→obs_dim 的生成层。

### Phase 3: expand_sweep(best_width, best_layers)
启用 EXPAND（warmup_min=20, z_threshold=1.5），验证多 Cell 生长效果。

### Phase 4: adversarial_sweep(best_width, best_layers)
对抗双路径修饰符，验证 Hebbian + anti-Hebbian 双路径贡献。

脚本入口默认只跑 Phase 1，后续 Phase 根据结果手动调用。

## 成功标准
- 管线可配置驱动，新实验只需定义 ExperimentConfig
- 对比表格清晰展示各配置效果
- 最终组合达到 MNIST ≥80% 测试准确率
