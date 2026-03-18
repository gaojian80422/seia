# 粒子基座文本语义域验证设计

## 目标

验证粒子基座在文本语义数据域上的表现，补充已有的图像和表格数据验证。通过三阶段渐进实验（词→句子→序列），系统对比三种 anchor 策略（grid / MDS / learnable），回答：粒子的局部感知机制能否利用语义空间的局部性。

## 成功标准

- **每个阶段**精度差距 < 5%（vs 同参数 MLP）
- 粒子展现语义局部感知行为：感知权重矩阵与特征语义相似度矩阵的 Spearman 相关系数 > 0.3

## 实验总体结构

三阶段 × 三策略 = 9 组核心实验 + MLP 对照。

| 阶段 | 输入 | 维度 | 样本量 | anchor 策略 |
|------|------|------|--------|------------|
| A 词级别 | GloVe 300D 词向量 | 300 | ~800 词 | grid / MDS / learnable |
| B 句子级别 | GloVe 均值池化 300D | 300 | AG News 5K | grid / MDS / learnable |
| C 词序列 | 变长词向量序列 | 300×L | AG News 5K | grid / MDS / learnable |

每组配同参数量 MLP 基线。anchor 空间维度统一 16D（依据 Step 54 经验：高维输入 anchor ≈ d_in^(1/3)）。

**参数量预估**：

阶段 A（d_in=300, N=32, d_space=16, d_hidden=16, n_classes=6）：
- positions: 32×16 = 512
- particle_embed: 32×16 = 512
- dim_proj: Linear(1,16) = 32
- mp_layers: 2×Linear(32,16) = 2×528 = 1056
- readout: Linear(16,16)+Linear(16,6) = 272+102 = 374
- **固定 anchor 合计 ≈ 2.5K**；learnable anchor 额外 +input_anchors(300×16=4800) ≈ **7.3K**

阶段 B/C（n_classes=4）：readout 略少，固定 anchor ≈ 2.4K，learnable ≈ 7.2K

MLP 基线：**1 层 MLP**（Linear(300,h) + Linear(h,C)），h≈8 匹配 2.5K，h≈24 匹配 7.3K

**训练配置**：lr=0.001, Adam, 与 Step 52-54 一致。

## 预实验：GloVe 特征相关性分析

在阶段 A 开始前，先分析 GloVe 300D 的特征结构：
1. 从词表中取阶段 A 的 ~1K 词子集，计算 300 维特征的相关矩阵
2. 对相关矩阵做 MDS 特征值分解，检查前 16 个特征值的累积解释方差比
3. 如果累积方差 < 50%，考虑提高 anchor 维度到 32D 或更高
4. 可视化 MDS 2D 投影，检查特征是否有可辨认的聚类结构

此步骤决定 anchor 维度的最终选择，不影响实验流程设计。

## 阶段 A：词级别分类

**数据构建流程**：
1. 加载 GloVe 6B 300D 词表（~40 万词）
2. 筛选：仅保留频率排名前 50K 的纯英文单词（排除数字、标点、特殊字符、含大写的专有名词）
3. 定义 6 个语义类别的种子词（每类 10-15 个无歧义的典型词，人工编制）：
   - 动物（dog, cat, lion, ...）、颜色（red, blue, green, ...）、职业（teacher, doctor, engineer, ...）
   - 食物（apple, bread, rice, ...）、运动（football, tennis, swimming, ...）、国家（china, france, japan, ...）
4. 扩展：对每个种子词，在 50K 词表中取余弦相似度 top-30 近邻
5. 去歧义：排除与 2 个以上类别种子词余弦相似度差值 < 0.1 的词
6. 每类取 100-150 词，总计 ~800 词，80/20 划分训练/测试

**模型配置**：
- 粒子：N=32, d_space=16（或预实验调整后的值），perception_radius 自适应
- MLP 基线：1 层，隐藏维度匹配粒子参数量
- 训练：10K epochs, Adam, lr=0.001

**三种 anchor 策略**：

| 策略 | anchor 空间构建 | 预期 |
|------|----------------|------|
| grid | 300 特征均匀排在 16D 网格 | 基线，预期最差 |
| MDS | 300 维特征间相关性 → 16D MDS | 应优于 grid |
| learnable | MDS 初始化 + 可学习微调 | 预期最优 |

**行为分析**：
- 粒子感知权重热力图：语义相近维度是否被同一粒子感知
- 粒子功能专化：不同粒子是否对应不同语义簇
- 感知权重与特征语义相似度的 Spearman 相关系数

## 阶段 B：句子级别分类

**数据**：
- AG News 4 类（World / Sports / Business / Sci-Tech），通过 HuggingFace datasets 获取
- 句子表示：所有词取 GloVe 300D 均值池化 → 300D 向量
- 子采样 5K（每类 1250），80/20 划分

**表示质量预检**：开始前用 KNN（k=5）在均值池化 300D 空间上做分类。若 KNN 精度 < 65%，说明表示可分性太差，改用 TF-IDF 加权池化或换用 sentence-transformers 嵌入。

**模型配置**：同阶段 A（N=32, d_space=16），三种 anchor 策略，10K epochs。

**与 A 的关键区别**：
- A 的输入语义清晰、类内紧凑
- B 的输入是多词平均，语义模糊、类间重叠大
- 测试粒子在输入分布更散、边界更模糊时的表现

**预期**：任务更难，grid vs MDS/learnable 差距可能缩小。

## 阶段 C：词序列聚合

**数据**：
- 同 B 的 AG News 5K 子采样
- 输入为变长词向量序列，截断/填充到 L=50 词（AG News 文本中位长度约 35-45 词，L=50 覆盖 ~70% 样本）

**模型扩展方案**：

基于 Step 54 版本的 ParticleClassifier，拆分 forward 为 encode + readout 两步：

```python
class SequenceParticleClassifier(nn.Module):
    def __init__(self, ...):
        self.encoder = ParticleEncoder(...)  # positions + anchors + perception + mp_layers
        # encoder 输出 (B, d_hidden)，已在粒子维度做均值池化（与 A/B 一致）
        self.readout = nn.Sequential(...)     # Linear(d_hidden, d_hidden) + ReLU + Linear(d_hidden, C)

    def forward(self, x_seq):  # x_seq: (B, L, 300)
        B, L, D = x_seq.shape
        x_flat = x_seq.reshape(B * L, D)        # (B*L, 300)
        h = self.encoder(x_flat)                  # (B*L, d_hidden) — 粒子维度已聚合
        h = h.reshape(B, L, -1)                   # (B, L, d_hidden)
        h = h.mean(dim=1)                          # (B, d_hidden) — 序列维度均值池化
        return self.readout(h)                     # (B, n_classes)
```

encoder 输出维度与 A/B 的 readout 输入维度一致（d_hidden=16），readout 结构完全复用。序列维度的均值池化是唯一新增操作，无额外可学习参数。

**模型配置**：
- 粒子部分：同 A/B（N=32, d_space=16）
- 三种 anchor 策略，10K epochs
- **计算量注意**：每个样本 forward 是 B 阶段的 L=50 倍。5K 样本 × 50 词 × 10K epochs，预估训练时间约为 B 的 50 倍。如时间不可接受，减少 epochs 至 2K 或子采样至 2K 样本。

**与 B 的对比意义**：
- B = 外部池化 → 粒子分类
- C = 粒子处理 → 内部池化 → 分类
- C > B 则说明粒子从词级别提取了比简单均值更好的表示

**成功标准**：C 精度 > B。

## 依赖

- **GloVe 300D**：glove.6B.300d.txt（~1GB，从 Stanford NLP 下载 glove.6B.zip 解压）
- **AG News**：通过 HuggingFace `datasets` 库获取（`load_dataset("ag_news")`）
- **代码基础**：基于 Step 54 版本的 ParticleClassifier（`experiments/run_mds_dim_sweep.py`）

## 实验顺序

1. 预实验：GloVe 特征相关性分析 → 确定 anchor 维度
2. 阶段 A：词分类全量对比（grid/MDS/learnable + MLP）→ 确认基础可行性
3. 阶段 B：表示质量预检 → 句子分类全量对比 → 根据 A 结论决定是否调参
4. 阶段 C：扩展模型代码 → 序列分类全量对比

每阶段完成后评估是否继续：如果粒子在某阶段全面失败（所有 anchor 策略差距 > 10%），记录结论并讨论是否继续下一阶段。

## 风险

- GloVe 300D 特征间相关结构可能不如传感器数据明显，MDS 可能收益有限（预实验可提前发现）
- 词分类任务可能太简单（GloVe 本身为语义相似度优化），MLP 可能轻松高精度
- C 阶段模型改动引入额外变量 → 通过 encoder 参数复用和最小化新增代码控制
- C 阶段计算量 ×50 → 准备降 epochs 或子采样的后备方案
