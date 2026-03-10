# Step 15 实验发现：MNIST Multi-Tile + WTA + Lateral 完整组合验证

## 实验概述
在 MNIST（信息多样数据）上验证 WTA+lateral 组合，与 Step 14（GoL 信息同质数据）形成互补。2×2 Factorial 设计：Single/WTA × Isolated/Connected。

## 关键发现

### 1. WTA+Lateral 组合不退化（P0 关键验证，洞见二十二（methodology/22）再次确认）
D=80.3% ≥ min(B=51.2%, C=82.0%) × 0.95 = 48.6%。交互效应 = -1.9%（<2%），两机制近似可加独立贡献。

与 Step 14 GoL 结果一致：WTA+lateral 不互相干扰。MNIST 上 WTA 高度活跃（28 分裂，8 节点/Tile），lateral 仍无干扰。

### 2. WTA 在信息多样数据上极其活跃（P0 关键验证，洞见二十一（methodology/21）再次确认）
Phase C/D 均产生 28 次分裂，4 Tile 全部 8 节点填满。Phase C 在 seed 训练结束后 1500 步起立即分裂（PI variance 因多类数据天然高），~460 步内全部 Tile 填满。

与 Step 14 GoL 0 分裂形成鲜明对比，完整验证了洞见二十一（methodology/21）：WTA 生长的前提是信息多样性。

### 3. Lateral 对 MNIST 无效但不退化（P3 观察，洞见十九（methodology/19）再次验证）
- Single 场景 lateral 增益：+0.2%（噪声级）
- WTA 场景 lateral 增益：-1.7%（噪声级）
- Lateral 误差在 MNIST 上**发散**：前 100 步 0.365 → 后 100 步 0.413，+13.2%
- Alpha 参数固定在初始值 0.100（detach 方案下无梯度路径）

与 Step 11 (-0.3%) 和 Step 13 GoL (+0.8%) 一致：MNIST 非重叠 patch 的 PI 跨区域相关性极低，encoder 持续更新导致 PI 漂移，lateral heads 学习不稳定目标。

### 4. WTA 准确率达 82.0%，超过 Step 12 的 80.8%（P3 观察）
Phase C（WTA+Isolated）82.0% vs Step 12 80.8%（+1.2%）。尽管使用相同参数和数据源，但本次使用独立的数据生成器（seed=42），略有随机波动。

Phase D（WTA+Connected）80.3% 略低于 Phase C 82.0%，但 D 无 lateral 评估也只有 80.0%——说明 lateral 对 WTA 准确率有微小正向（+0.3%），但均在噪声范围内。

### 5. 弱类分布与 Step 12 一致（P3 观察）
类 8 (55%)、类 5 (68%) 仍是弱类。PI 8 维压缩下类间视觉相似性是瓶颈，多 Tile 分区不改变这一限制。

### 6. 专化模式：WTA 生长轨迹几乎一致（P3 观察）
Phase C 和 Phase D 的分裂时间点几乎完全一致（两者都在 Step 1500-1958 内完成 28 次分裂），说明 lateral 对 WTA 生长动态无影响——WTA 的分裂信号来自 PI variance（数据多样性驱动），lateral 的 PI 修正幅度太小不影响分裂判断。

### 7. 核心模块零修改第十三次验证（洞见九（methodology/09））
所有 `src/` 文件未修改。MNIST WTA+lateral 组合完全在实验脚本层实现。

## 实验结果

| 指标 | 值 |
|------|------|
| A: Single+Isolated 准确率 | 51.0% |
| B: Single+Connected 准确率 | 51.2% |
| C: WTA+Isolated 准确率 | 82.0% |
| D: WTA+Connected 准确率 | 80.3% |
| D 无 lateral 准确率 | 80.0% |
| Lateral 增益 (Single) | +0.2% |
| Lateral 增益 (WTA) | -1.7% |
| WTA 增益 (Isolated) | +31.0% |
| WTA 增益 (Connected) | +29.1% |
| 交互效应 | -1.9% |
| 总节点数 (Phase C/D) | 32（4×8）|
| 分裂事件 (C/D) | 28/28 |
| 冻结事件 | 0 |
| Lateral 误差变化 | +13.2%（发散）|
| 核心模块零修改 | 是（第 13 次）|
| 测试总数 | 606（+22）|

## 成功标准

| 标准 | 结果 |
|------|------|
| D ≥ min(B,C) × 0.95 | 通过（80.3% ≥ 48.6%）|
| \|交互效应\| < 2% | 通过（1.9%）|
| WTA 准确率 ≥ 75% | 通过（82.0%）|
| 平均 ≥ 3 节点/Tile | 通过（8.0）|
| Lateral 误差有跟踪 | 通过（6500 条）|
| 核心模块零修改 | 通过（第 13 次）|

## 与 Step 14 交叉验证总结

| 维度 | Step 14 (GoL) | Step 15 (MNIST) |
|------|---------------|-----------------|
| 数据特性 | 信息同质（确定性规则）| 信息多样（10 类统计模式）|
| WTA 生长 | 0 分裂（无信息压力）| 28 分裂（强信息压力）|
| Lateral 增益 | -0.4%（噪声级）| +0.2%（噪声级）|
| Lateral 误差 | -99.8%（收敛）| +13.2%（发散）|
| 交互效应 | -0.0% | -1.9% |
| 组合不退化 | 是 | 是 |

洞见二十一（methodology/21）（WTA 生长前提 = 信息多样性）和洞见二十二（methodology/22）（机制可组合不退化）在两个互补数据域上均得到验证。
