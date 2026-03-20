# 粒子自动生长实验设计

## 目标

验证粒子按需生长机制的自适应能力：从少量粒子出发，系统自动发现"不够用"时生长，自然终止于"加了没用"。

**训练方式**：纯全局反传（不涉及局部学习）。

**成功标准**：growing 从 N=4 出发，自动生长到 N\*，最终精度 ≥ fixed-N\* 精度的 90%。

## 基础架构

基于 `FastParticleClassifier`（Step 47-59 所有结果的来源架构），不是 `GrowingGNN`。

**粒子独立参数**（生长时需要扩展）：
- `positions`: (N, 2) — 可学习 2D 位置
- `particle_embed`: (N, d_hidden) — 粒子嵌入向量

**共享参数**（所有粒子共用，生长时不变）：
- `dim_proj`: Linear(1, d_hidden) — 像素特征投影
- `mp_layers`: [Linear(d_hidden*2, d_hidden)] × 2 — 消息传递层
- `readout`: Linear(d_hidden, d_hidden) → ReLU → Linear(d_hidden, n_classes)

生长 = 扩展 `positions` 和 `particle_embed` 的行数 + 更新 `n_particles`。

## 核心机制

### 生长触发

每 `check_interval`（100）epochs 检查一次。比较最近两个窗口的平均验证精度，若改善率 < `improve_threshold`（1%），触发生长。

### 误差引导放置

1. 对训练集做一次 forward pass，收集每个样本的 cross-entropy loss
2. 利用粒子 positions 与 input_anchors 的距离，将每个样本的误差按感知权重分配到各粒子
3. 找到加权误差最高的粒子（"父粒子"），新粒子初始化在其附近：
   - **位置**：父粒子位置 + 随机扰动 σ=0.1（接近 perception_radius=0.15，确保新粒子覆盖相邻区域而非完全重叠）
   - **嵌入**：克隆父粒子的 `particle_embed` + 小噪声 σ=0.01

### 生长后处理

- 生长后重建 optimizer（新参数加入参数组），已有参数的 Adam 状态丢失（简单方案，后续可优化）
- 生长后进入 `cooldown` 期（200 epochs），期间不检查生长，让新粒子经历 Phase 1 位置重组
- cooldown 结束后恢复正常 check_interval 检查

### 自然终止

生长 cooldown 结束后，在下一个 check_interval 检查时评估：当前验证精度相比生长前是否提升 ≥ δ（0.5%）。若未达标，标记为"无效生长"。连续 `max_fail`（2）次无效生长 → 停止生长，后续只训练不再生长。

给 2 次容错的依据：Step 49 的覆盖阈值效应表明可能在某个点单加 1 个粒子暂时没用，但再加 1 个就跨过阈值。

安全上限：max_nodes=64（Step 49 发现 N=64 已出现非凸优化问题）。

## 实验对比设计

全部跑完整 MNIST 10 类，4000 epochs。使用 Step 59 最优配置：网格初始化 + 两阶段学习率。

| 组 | 配置 | 目的 |
|---|------|------|
| fixed-4 | N=4 固定 | 起始点基线 |
| fixed-16 | N=16 固定 | 中等基线 |
| fixed-32 | N=32 固定 | 已知最优区间基线 |
| growing | N_init=4, 自动生长 | 实验组 |

growing 组的初始 4 个粒子用网格初始化（2×2 均匀分布）。总 epochs 扩到 4000 以容纳多次 cooldown 窗口。

## 记录指标

- 验证精度曲线（每 10 epoch）
- 粒子数量随 epoch 变化
- 每次生长事件的触发时刻、新粒子位置、生长前后精度变化
- 最终 N\*（自动停止时的粒子数）
- 最终精度 vs fixed-N\* 的精度比

## 超参数

| 参数 | 值 | 依据 |
|------|---|------|
| N_init | 4 | 起始粒子数 |
| check_interval | 100 epochs | Step 50 Phase 1 约 50ep，给足稳定时间 |
| improve_threshold | 1% | 验证精度改善率阈值 |
| cooldown | 200 epochs | 生长后免检期，让新粒子经历 Phase 1 |
| max_fail | 2 | 覆盖阈值效应容错 |
| max_nodes | 64 | 安全上限 |
| 总 epochs | 4000 | 容纳多次生长 cooldown |
| 位置扰动 σ | 0.1 | 接近 perception_radius，覆盖相邻区域 |
| 嵌入噪声 σ | 0.01 | 小扰动保留父粒子知识 |
| δ（精度提升阈值） | 0.5% | 区分有效/无效生长 |

## 实现范围

- 新建 `src/growing_particle.py`：基于 `FastParticleClassifier` 的可生长版本（`GrowingParticleClassifier`）
- 新增实验脚本 `experiments/run_particle_growth.py`
- `src/growing_model.py` 和 `src/models.py` 保持不动

## 不做的事

- 不做粒子删除/修剪（先验证生长，修剪是独立问题）
- 不做局部学习（纯反传）
- 不做 optimizer 状态迁移（简单重建）
