# 粒子基座时序数据域验证设计

## 目标

验证粒子基座在时序数据域上的表现。时序数据有天然 1D 时间局部性，是粒子局部感知可能真正发挥优势的场景。通过两阶段实验（原始波形 + MFCC 特征），回答：粒子能否利用时间/时频局部性。

## 成功标准

- 每阶段精度差距 < 5%（vs 同参数 MLP）
- ECG 的 1D-line anchor 应优于 random grid（差距 > 2% 视为显著）

## 实验总体结构

| 阶段 | 数据 | 维度 | 样本量 | anchor 策略 |
|------|------|------|--------|------------|
| A ECG 波形 | ECG5000 (UCR) | 140 时间步 | 5K | 1D-line(d_space=1) / grid(d_space=2) / MLP |
| B MFCC 特征 | Spoken Digits | 13×20=260D | ~3K | 2D-grid(20×13) / random-grid / MLP |

模型配置：N=32, d_hidden=16, 10K epochs, lr=0.001, Adam。
MLP 基线：1 层 MLP 匹配参数量（Step 55 风格，与 3 层 BaselineMLP 不同但更公平——3 层在小参数量下 h 太小）。

## 代码改动

`make_grid_anchors` 增加 d_space=1 分支：

```python
if d_space == 1:
    return torch.linspace(0, 1, d_in).unsqueeze(1)  # (d_in, 1)
```

## 阶段 A：ECG5000 原始波形分类

**数据**：
- UCR Time Series Archive 的 ECG5000
- 140 时间步，5 类（正常 + 4 种异常心电图）
- UCR 标准划分：训练 500 / 测试 4500
- 预处理：z-score 标准化（减均值除标准差），与 Wine 数据处理方式一致

**三种配置**：

| 策略 | d_space | 构建方式 | 预期 |
|------|---------|---------|------|
| 1D-line | 1 | 140 点均匀排在 [0,1] | 最优——时间局部性天然匹配 |
| grid | 2 | 140 点均匀 2D 网格 | 对照 |
| MLP | — | 1 层匹配参数量 | 基线 |

**KNN 基线**：k=5（与 Step 55 一致）。

**d_space=1 的 perception_radius 预调**：
- 1D 中 140 个 anchor 间距 ≈ 0.0072，默认 perception_radius=0.15 覆盖约 42 个点（30%）
- 先用默认值跑，如果效果异常差再做 radius sweep（0.05, 0.10, 0.15, 0.20）

**行为分析**：1D-line 粒子位置是否沿时间轴有意义分布（如聚集在关键波形附近）。

**过拟合应对**（训练集仅 500）：
- 跟踪训练精度与测试精度的 gap
- 如 gap > 20%，考虑加 weight decay 或减少 epochs

## 阶段 B：Spoken Digits MFCC 分类

**数据**：
- Free Spoken Digit Dataset (FSDD)
- 13 MFCC × 截断/填充到 20 帧 = 260D 展平
- 10 类（0-9），~3K 样本，80/20 划分
- 预处理：z-score 标准化

**MFCC 提取参数**：
- 使用 torchaudio.transforms.MFCC（避免额外安装 librosa）
- 采样率：8kHz（FSDD 原始）
- n_mfcc=13, n_fft=512, hop_length=160（20ms 步长，对应约 50 帧/秒）
- 截断/填充：从头截取或零填充到 20 帧（覆盖 0.4 秒）

**三种配置**：

| 策略 | d_space | 构建方式 | 预期 |
|------|---------|---------|------|
| 2D-grid | 2 | 20×13 网格（时间×频率） | 最优——时频双轴局部性 |
| random-grid | 2 | 260 点随机分布 | 对照 |
| MLP | — | 1 层匹配参数量 | 基线 |

## 参数量预估

阶段 A（d_in=140, N=32, d_hidden=16, n_classes=5）：
- 1D-line(d_space=1): positions(32) + particle_embed(512) + dim_proj(32) + mp(1056) + readout(Linear(16,16)+Linear(16,5)=272+85=357) ≈ **2.0K**
- grid(d_space=2): positions(64) + 其余同上 ≈ **2.0K**
- MLP 1层: h≈14 → 140×14+14+14×5+5=2039 ≈ 2.0K

阶段 B（d_in=260, N=32, d_hidden=16, n_classes=10）：
- grid(d_space=2): positions(64) + particle_embed(512) + dim_proj(32) + mp(1056) + readout(Linear(16,16)+Linear(16,10)=272+170=442) ≈ **2.1K**
- MLP 1层: h≈8 → 260×8+8+8×10+10=2178 ≈ 2.1K

## 实验顺序

1. 下载 ECG5000 + FSDD 数据
2. 阶段 A：ECG 三种配置对比 → 确认 1D 局部性假设
3. 阶段 B：MFCC 三种配置对比 → 验证时频 2D 局部性

每阶段完成后评估：如果粒子全面失败（差距 > 10%），记录结论并讨论。

## 依赖

- ECG5000：UCR Time Series Archive（tsv 格式，直接下载）
- FSDD：GitHub 仓库（wav 文件）
- torchaudio：MFCC 提取
- 现有 ParticleClassifier（experiments/run_mds_dim_sweep.py）

## 风险

- ECG5000 训练集仅 500 样本 → 跟踪过拟合 gap，必要时加正则化
- MFCC 帧数变化大 → 截断/填充到 20 帧，跟踪覆盖率
- d_space=1 下 perception_radius 可能不合适 → 默认值先跑，不行做 sweep
