# Step 24: 序列化 + 独立语义头实验发现

## 实验目标

结合 Step 22（序列化+PI 反馈）和 Step 23（独立语义头），验证：
1. 独立语义头能否解决 Step 22b 的 every_chunk 坍缩问题
2. 序列化+独立头能否接近 patch 方案基线

帧结构: `[data_chunk=196 | PI_feedback=8] = 204`（无语义区）
语义: 独立 SemHead(8→10)

## 实验结果

### Phase A: 单 Cell

| 配置 | stride | PI | 语义模式 | 准确率 | 对照 |
|------|--------|-----|---------|--------|------|
| A1 | 100% | 无 | every_chunk | 28.0% | — |
| A2 | 100% | 有 | every_chunk | 25.6% | vs A1: -2.4% |
| A3 | 50% | 有 | every_chunk | 12.2% | vs A2: -13.4% |
| **A4** | 100% | 有 | **last_only** | **52.8%** | vs A2: +27.2% |

### Phase B: WTA

| 配置 | stride | WTA | 语义模式 | 准确率 |
|------|--------|-----|---------|--------|
| B1 | 100% | 8 | every_chunk | 35.7% |

### 全历史对比

| 步骤 | 方案 | 准确率 | 帧结构 |
|------|------|--------|--------|
| Step 21 | patch + 共享 decoder | **82.9%** | 206→8→206 |
| Step 23 | patch + 独立 head | **83.3%** | 196→8→196+10 |
| Step 22 A2 | 序列化 + 共享 dec + last_only | 45.8% | 214→8→214 |
| Step 22 B1 | 序列化 + 共享 dec + WTA | 58.2% | 214→8→214 |
| **Step 24 A4** | **序列化 + 独立 head + last_only** | **52.8%** | 204→8→204+10 |
| Step 24 B1 | 序列化 + 独立 head + WTA | 35.7% | 204→8→204+10 |
| Step 22b D1 | 序列化 + 共享 dec + every_chunk WTA | 36.9% | 214→8→214 |
| Step 24 A2 | 序列化 + 独立 head + every_chunk | 25.6% | 204→8→204+10 |

## 关键发现

### P1-1: 独立语义头未能解决 every_chunk 问题

核心预期被推翻。Step 22b 中 every_chunk 坍缩（20.4%）归因于「共享 decoder 容量竞争」。
但 Step 24 用独立头后 every_chunk 仍然低迷（25.6%），说明**真正的瓶颈不在 decoder，而在 encoder**。

根因：独立语义头保护了 decoder，但 **encoder 仍通过反向传播接收语义梯度**。
`sem_loss.backward()` → `∂sem_loss/∂z → ∂z/∂encoder_params`。
semantic_weight=50 使语义梯度 50× 于数据梯度，encoder 在每个 chunk 都被拉向分类，数据表征学习被严重干扰。

### P3-1: last_only + 独立头改善 +7%

A4（52.8%）> Step 22 A2（45.8%），独立头在 last_only 模式下提供 +7% 改善。
原因：last_only 使 encoder 3/4 时间专注数据重建（无语义梯度），
独立头让 decoder 完全服务数据重建（不分容量给语义），两者协同改善了表征质量。

### P1-2: PI 反馈在 every_chunk 下为负效

A2（25.6%）< A1（28.0%），PI 反馈 -2.4%。
原因：every_chunk 模式下 encoder 已被语义梯度主导，PI 反馈增加的额外信息被扭曲的表征淹没。
对比 Step 22 中 last_only 下 PI +9.1%，说明 PI 反馈的有效性依赖于 encoder 表征质量。

### P1-3: 序列化 vs patch 的根本差距确认

最佳序列化方案（A4 52.8%，单 Cell）vs 最佳 patch 方案（Step 23 83.3%，WTA）差距 30.5%。
即使控制了信号密度（last_only）和语义路径（独立头），序列化在 MNIST 上仍远逊于 patch。
**根本原因：1D 序列化破坏 2D 空间局部性**，这一结论在四轮实验（22/22b/24）中被反复验证。

### P3-2: 架构洞见——梯度隔离是关键

如果需要 every_chunk 工作，必须完全隔离语义梯度对 encoder 的影响：
- 方案 A: `sem_head(z.detach())` — stop_gradient，语义头从冻结的 PI 学习
- 方案 B: 大幅降低 semantic_weight（如 1.0 而非 50.0）
- 方案 C: 双 encoder——数据和语义各有独立编码器

这些方案本质上是在问：「encoder 应该学习数据表征还是分类表征？」
当前设计中 encoder 被迫在两个目标间妥协，这是所有变体的共同瓶颈。

## 问题分级

| 级别 | 问题 | 影响 |
|------|------|------|
| **P1** | 序列化+MNIST 根本性局限（4 轮验证） | 序列化方案限定于天然序列数据 |
| **P1** | encoder 语义梯度干扰是跨方案共性问题 | 影响所有多任务场景 |
| **P3** | PI 反馈有效性依赖表征质量 | PI 机制本身正确，但前提是 encoder 健康 |

## 结论

1. **独立语义头在 patch 方案下有效**（Step 23: +0.4%），在序列化方案下有限（last_only: +7%）
2. **every_chunk 坍缩根因是 encoder 语义梯度污染**，不是 decoder 容量竞争
3. **序列化替代 patch 在 MNIST 上不可行**——四轮实验一致确认，应终止此方向探索
4. **有价值的组件**：PI 反馈机制（在正确条件下 +9.1%）、独立语义头（缓解容量竞争）
5. **spec 不需更新**：序列化未达到替代 patch 的门槛，独立语义头改善幅度不足

## 新增文件

- `experiments/step24_serialized_semhead.py` — 完整实验脚本
