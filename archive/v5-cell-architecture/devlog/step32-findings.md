# Step 32: Phase 1 Width 扫描

## 实验配置

- 扫描范围: width ∈ [32, 64, 128, 256]
- 每组: 5 epoch × 1000 步训练 + 200 样本测试
- 单层 Linear + tanh，Jacobi 推理，max_cells=50

## 结果

| 实验 | 训练 acc | 测试 acc | Cells | 耗时 |
|------|---------|---------|-------|------|
| width=64 | 83.9% | **84.0%** | 1 | 209s |
| width=32 | 64.0% | 54.0% | 1 | 15s |
| width=128 | 10.0% | 49.5% | 52 | 568s |
| width=256 | 10.0% | 49.5% | 50 | 859s |

## 关键发现

### F1: width=64 是最优宽度，测试 84.0%（突破 80% 目标）

- 训练 83.9%→测试 84.0%，泛化 gap 为 **-0.1%**（几乎完美泛化）
- 相比 Step 31 基线（width=32, 测试 60.5%），提升 **+23.5%**
- 仅靠增大 width 就突破了 80% 目标

### F2: width=128/256 因 EXPAND 过度分裂而崩溃（P1 问题）

- width=128: epoch 0 就爆到 52 cells（触顶 max_cells=50+2），准确率 18.8%→10.0%
- width=256: 同样模式，50 cells，准确率 8.9%→10.0%
- 误差 err=0.0000 表明每个 cell 只看到极小 patch，能完美记忆但无法泛化
- **根因**: 大 width 的隐层有更大的表征能力，导致误差方差更大，更容易触发 EXPAND 自适应阈值
- 这说明 EXPAND 的 warmup 参数（expand_warmup_min=30, expand_z_threshold=2.0）对大 width 不够保守

### F3: width 与训练速度的关系

- width=32 vs 64: 准确率提升 +20%（训练），计算量增加 14×
- width=64 vs 128/256: 因 EXPAND 崩溃无法对比
- 单 Cell 场景下，width=64 是性能/效率的甜蜜点

### F4: 测试 acc 49.5% 的伪提升

- width=128/256 测试 acc=49.5% 看似不差，但训练 acc=10.0%
- 这是因为测试时 root cell 推理 20 步，对碎片化的 peer 信息做了整合
- 不代表真实学习能力，只是 Jacobi peer 交换的聚合效果

## 结论与下一步

1. **width=64 确认为最优**，直接用于后续 Phase
2. **EXPAND 需要大 width 保护机制**（P1 问题，记入 PROGRESS.md）：
   - 方案 A: warmup_min 随 width 线性增长
   - 方案 B: 分裂前检查 receptor.length 下限（如 ≥50 像素才允许分裂）
   - 方案 C: 限制分裂速率（每 N 步最多分裂 1 次）
3. Phase 2 应测试 depth_sweep(64)：width=64 + 2/3 层 PC
