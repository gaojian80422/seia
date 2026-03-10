# SEIA 项目进度

## 当前阶段
**Phase 3 进行中**。Step 16（PI 宽度扩展 + 跨 Tile 置信度加权聚合）完成。

## 当前状态
- Step 0-3（Phase 1）全部验证通过
- Step 4（反应扩散 + 纵向分裂）验证通过：5/5 标准达成
- Step 5（变异原语 + FM 引导）验证通过：4/4 标准达成
- Step 6（算子库）验证通过：5/5 标准达成
- Step 7（MNIST 语义区域 + 掩码推理分类）验证通过：6/6 标准达成
- Step 8（节点热身 + MNIST 持续生长）实验完成，核心发现已记录
- Step 9（预测误差路由）验证通过：4/4 标准达成
- Step 10（自主生长 + WTA 竞争）验证通过：4/4 标准达成
- Step 11（多 Tile 空间协作）完成：3/4 标准达成（lateral 提升未达 10%）
- Step 12（多 Tile WTA）验证通过：5/5 标准达成
- Step 13（GoL 多 Tile Lateral）验证通过：5/5 标准达成
- Step 14（3×3 GoL + WTA + Lateral 组合）完成：4/6 标准达成（GoL 不驱动 WTA 生长）
- Step 15（MNIST Multi-Tile + WTA + Lateral 组合）验证通过：6/6 标准达成
- Step 16（PI 宽度 + 跨 Tile 加权聚合）完成：2/5 标准达成（PI 宽度效应微弱，加权聚合退化）
- 核心代码：`src/{config,data,node,fm,lateral,topology,bifurcation,freezing,vertical,mutation,operator_library,warmup,routing}.py`
- 实验脚本：`experiments/{step0_1d_shift,step1_rule110,step2_game_of_life,step3_heat_diffusion,step4_reaction_diffusion,step5_mutation,step6_operator_library,step7_mnist,step8_mnist_growth,step9_routing,step10_autonomous_growth,step11_multi_tile,step12_multi_tile_wta,step13_gol_lateral,step14_combined_wta_lateral,step15_mnist_combined,step16_pi_width_routing}.py`
- 631 个测试通过（606 旧 + 25 新）
- 上次更新：2026-03-10

## Step 16 新增
- `experiments/step16_pi_width_routing.py` — PI 宽度 + 跨 Tile 聚合实验（**新建**）
  - 2-factor 设计：PI 宽度（8 vs 16）× 聚合方式（简单平均 vs 置信度加权）
  - MNIST 28×28 → 2×2 网格（每 Tile 14×14），Per-Tile WTA（最多 8 节点/Tile）
  - Phase A(PI=8 训练) / Phase B(PI=16 训练) / Phase C(4 条件评估) / Phase D(比较分析)
- `tests/test_step16.py` — 25 个测试（21 quick + 4 functional）
- `devlog/step16-findings.md` — 实验发现

## Step 16 关键发现

### PI 宽度加倍仅提升 +0.4%（P3 观察，洞见二十三）
PI=16 简单平均 81.2% vs PI=8 简单平均 80.8%（+0.4%，统计误差范围内）。在 WTA 多节点场景中，每节点专化 2-3 类，PI=8 已够用。**WTA 专化本身是"等效 PI 宽度扩展"**——增加物理 PI 宽度的边际收益随 WTA 节点数增加而递减。

### 置信度加权聚合退化 -2.3%（P1 重要发现，洞见二十三）
感知区域预测误差在跨 Tile 场景中不是好的置信度代理。空白背景 Tile 误差极低但语义无信息量，加权聚合过度信任"容易预测但无语义信息"的 Tile。感知误差在**同视野节点间可比**（Step 9 路由有效），在**跨视野场景失效**——误差反映输入复杂度而非预测能力。

### WTA 生长动态在 PI=8/16 下完全一致（P3 观察，修正洞见二十一预测）
两种 PI 宽度下均 28 次分裂、全部 Tile 填满。PI 方差 PI=8 0.254 vs PI=16 0.153（-40%），但自适应阈值同步调低 → 分裂速度不变。WTA 生长取决于**相对波动率**而非绝对方差。

### 核心模块零修改第十四次验证（洞见九）
所有 `src/` 文件未修改。

详见 `devlog/step16-findings.md`。

## Step 16 实验结果

| 指标 | 值 |
|------|------|
| PI=8 简单平均准确率 | 80.8% |
| PI=8 加权平均准确率 | 78.5% |
| PI=16 简单平均准确率 | 81.2% |
| PI=16 加权平均准确率 | 80.3% |
| PI 宽度提升（最佳 vs 最佳）| +0.4% |
| 加权 vs 简单（PI=8）| -2.3% |
| 加权 vs 简单（PI=16）| -0.9% |
| PI=8 弱类平均（简单）| 70.3% |
| PI=16 弱类平均（简单）| 71.3% |
| PI=8/PI=16 总节点数 | 32/32（4×8）|
| PI=8/PI=16 分裂事件 | 28/28 |
| PI 方差（PI=8/16 后 100 步）| 0.254 / 0.153 |
| 核心模块零修改 | 是（第 14 次）|
| 测试总数 | 631（+25）|

## Step 15 新增
- `experiments/step15_mnist_combined.py` — MNIST WTA+Lateral 组合实验（**新建**）
  - MNIST 28×28 → 2×2 网格（每 Tile 14×14），4 Tile + 4 lateral
  - 2×2 Factorial：Phase A(Single+Iso) / Phase B(Single+Con) / Phase C(WTA+Iso) / Phase D(WTA+Con) / Phase E(评估) / Phase F(分析)
  - Detach 梯度隔离 + 有/无 lateral 评估对比
- `tests/test_step15.py` — 22 个测试（18 quick + 4 functional）
- `devlog/step15-findings.md` — 实验发现

## Step 15 关键发现

### WTA+Lateral 组合不退化（P0 关键验证，洞见二十二）
D=80.3% ≥ min(B,C)×0.95。交互效应 -1.9%（<2%），两机制近似可加独立贡献。与 Step 14 GoL 一致。

### WTA 在 MNIST 上极其活跃（P0 关键验证，洞见二十一）
28 次分裂，4 Tile 全部填满 8 节点（~460 步内）。与 Step 14 GoL 0 分裂形成完美对比。WTA 生长前提 = 信息多样性，完整验证。

### Lateral 对 MNIST 无效但不退化（P3 观察，洞见十九）
Single 增益 +0.2%，WTA 增益 -1.7%（均为噪声级）。Lateral 误差发散 +13.2%（encoder 持续更新 → PI 漂移）。Alpha 固定在初始值 0.1（detach 无梯度路径）。

### WTA 准确率 82.0% 超过 Step 12 的 80.8%（P3 观察）
随机波动范围内。Phase D 有/无 lateral 对比：80.3% vs 80.0%，lateral 微小正向 +0.3%（噪声级）。

### 核心模块零修改第十三次验证（洞见九）
所有 `src/` 文件未修改。

详见 `devlog/step15-findings.md`。

## Step 15 实验结果

| 指标 | 值 |
|------|------|
| A: Single+Isolated 准确率 | 51.0% |
| B: Single+Connected 准确率 | 51.2% |
| C: WTA+Isolated 准确率 | 82.0% |
| D: WTA+Connected 准确率 | 80.3% |
| Lateral 增益 (Single) | +0.2% |
| Lateral 增益 (WTA) | -1.7% |
| WTA 增益 (Isolated) | +31.0% |
| WTA 增益 (Connected) | +29.1% |
| 交互效应 | -1.9% |
| 总节点数 (Phase C/D) | 32（4×8）|
| 分裂事件 | 28/28 |
| Lateral 误差变化 | +13.2%（发散）|
| 核心模块零修改 | 是（第 13 次）|
| 测试总数 | 606（+22）|

## Step 14 新增
- `experiments/step14_combined_wta_lateral.py` — 3×3 GoL WTA+Lateral 组合实验（**新建**）
  - GoL 24×24 → 3×3 网格（每 Tile 8×8），9 Tile + 12 lateral
  - 2×2 Factorial：Phase A(Single+Iso) / Phase B(Single+Con) / Phase C(WTA+Iso) / Phase D(WTA+Con) / Phase E(分析)
  - Detach 梯度隔离 + 边界/内部 + 位置（角/边/中心）分析
- `tests/test_step14.py` — 24 个测试（20 quick + 4 functional）
- `devlog/step14-findings.md` — 实验发现

## Step 14 关键发现

### 3×3 网格扩展性验证通过（P0 关键验证）
9 Tile + 12 lateral 正确训练，角(2邻居)/边(3邻居)/中心(4邻居) 三种拓扑正确处理。从 2×2 扩展到 3×3 架构完全兼容。

### WTA+Lateral 组合不退化（P0 关键验证）
D_MSE (0.1592) ≤ min(B, C) × 1.05 (0.1666)。两机制不互相干扰，组合无退化。交互效应近零（-0.0%），机制完全独立。

### GoL 8:1 不驱动 WTA 生长（P1 重要发现）
9 Tile 无一分裂，0 节点生长。GoL 确定性局部规则 + 8:1 压缩 → 单节点完美学习 → 无 PI 压力 → 无分裂信号。**WTA 生长的前提是信息多样性**（如 MNIST 多类），GoL 数据同质性不满足此前提。

### Lateral 增益为噪声级别（P3 观察）
3×3 GoL: -0.4%（vs Step 13 2×2 GoL: +0.8%）。8:1 压缩下单节点已完美学习，lateral 修正无边际价值。

### Lateral heads 学习有效（P0 关键验证）
12 条连接 lateral 误差前 100 步 avg=3.40 → 后 100 步 avg=0.005，下降 -99.8%。3×3 规模下 lateral 学习机制正常。

### 核心模块零修改第十二次验证（洞见九）
所有 `src/` 文件未修改。

详见 `devlog/step14-findings.md`。

## Step 14 实验结果

| 指标 | 值 |
|------|------|
| A: Single+Isolated MSE | 0.1586 |
| B: Single+Connected MSE | 0.1592 |
| C: WTA+Isolated MSE | 0.1586 |
| D: WTA+Connected MSE | 0.1592 |
| Lateral 增益 (Single) | -0.4% |
| Lateral 增益 (WTA) | -0.4% |
| WTA 增益 (Isolated) | +0.0% |
| WTA 增益 (Connected) | -0.0% |
| 交互效应 | -0.0% |
| 总节点数 (Phase D) | 9（无生长）|
| 分裂事件 | 0 |
| Lateral 误差变化 | -99.8% |
| 核心模块零修改 | 是（第 12 次）|
| 测试总数 | 584（+24）|

## Step 13 新增
- `experiments/step13_gol_lateral.py` — GoL 多 Tile lateral 对比实验（**新建**）
  - GoL 16×16 → 2×2 网格（每 Tile 8×8），纯预测任务
  - Phase A: 隔离训练 / Phase B: 连接训练 / Phase C: 对比分析 / Phase D: 热传导验证
  - Detached 梯度隔离 + 边界/内部区域分析
- `tests/test_step13.py` — 23 个测试（19 quick + 4 functional）
- `devlog/step13-findings.md` — 实验发现

## Step 13 关键发现

### Lateral 通信在动态场景有效（P0 关键验证）
Connected MSE 0.1166 < Isolated MSE 0.1176，整体改善 +0.8%。GoL 相邻 Tile 共享物理边界，encoder 快速收敛使 PI 分布稳定，lateral heads 有稳定预测目标。与 Step 11 MNIST 上无效（-0.3%）形成正反对比，完整验证了洞见十九。

### 边界改善 > 内部改善（P0 关键验证）
边界 MSE 改善 +1.0% vs 内部 +0.7%。43.8% 的边界细胞缺跨 Tile 邻居信息，lateral 修正的价值集中在边界。

### Lateral 误差大幅下降 vs Step 11 发散（P0 关键验证）
前 100 步 avg=1.254 → 后 100 步 avg=0.001，下降 -99.9%。GoL 上 encoder 500 步即收敛（MSE≈0），PI 分布稳定不漂移。Step 11 MNIST 上 lateral 误差从 0.23 增长到 0.38——encoder 持续更新导致 PI 漂移。

### 改善幅度较小但方向正确（P3 观察）
整体仅 +0.8%（低于预测 5-25%）。8:1 压缩比下单 Tile encoder 学习能力已强，边界缺失的影响被部分补偿。

### 核心模块零修改第十一次验证（洞见九）
所有 `src/` 文件未修改。

详见 `devlog/step13-findings.md`。

## Step 13 实验结果

| 指标 | 值 |
|------|------|
| GoL 隔离 MSE | 0.117595 |
| GoL 连接 MSE | 0.116610 |
| 整体改善 | +0.8% |
| 边界改善 | +1.0% |
| 内部改善 | +0.7% |
| Lateral 误差变化 | -99.9% |
| 热传导整体改善 | +0.0% |
| 核心模块零修改 | 是（第 11 次）|
| 测试总数 | 560（+23）|

## Step 12 新增
- `experiments/step12_multi_tile_wta.py` — 多 Tile WTA 实验（**新建**）
  - MNIST 28×28 → 2×2 网格，每 Tile 内 WTA 竞争 + 跨 Tile 语义聚合
  - Phase A: 种子训练 / Phase B: Per-Tile WTA 竞争 / Phase C: 评估 / Phase D: 分析
  - 不使用 lateral 连接（Step 11 洞见十九）
- `tests/test_step12.py` — 19 个测试（15 quick + 4 functional）
- `devlog/step12-findings.md` — 实验发现

## Step 12 关键发现

### 空间分区 + WTA 几乎等效全图 WTA（P3 观察）
80.8% vs 全图 WTA 81.7%，仅差 0.9%。每 Tile 只看 1/4 像素（196 vs 784），但 WTA 竞争专化 + 跨 Tile 语义平均聚合几乎恢复全图信息水平。验证了 spec §10.2 两级路由架构的可行性。

### WTA 竞争对有限视野 Tile 的提升极其显著（P3 观察）
WTA 聚合 80.8% vs 单节点聚合 50.7%，+30.1%。局部 patch 信息密度低，需要多节点分工。

### 分裂极其活跃，无冻结事件（P2 改进）
4 Tile 全部 554 步内填满 8 节点（28 次自然分裂），但零冻结。25:1 压缩比的 PI variance 基线更高，分裂极快。WTA 分散训练导致每节点有效训练步数不足以触发冻结。

### 核心模块零修改第十次验证（洞见九）
所有 `src/` 文件未修改。

详见 `devlog/step12-findings.md`。

## Step 12 实验结果

| 指标 | 值 |
|------|------|
| WTA 聚合准确率（测试集）| 80.8% |
| WTA 聚合准确率（训练集）| 81.5% |
| 单节点聚合基线 | 50.7% |
| Step 11 隔离聚合参考 | 70.5% |
| Step 10 全图 WTA 参考 | 81.7% |
| 总节点数 | 32（4 Tile × 8）|
| 分裂事件 | 28（全部自然触发）|
| 冻结事件 | 0 |
| 核心模块零修改 | 是（第 10 次）|
| 测试总数 | 537（+19）|

## Step 11 新增
- `experiments/step11_multi_tile.py` — 多 Tile 空间协作实验（**新建**）
  - MNIST 28×28 → 2×2 网格（每 Tile 14×14）
  - Phase A: 隔离训练 / Phase B: 横向连接训练 / Phase C: 对比分析
  - Detached 梯度隔离（局部学习原则严格实现）
- `tests/test_step11.py` — 20 个测试（17 quick + 3 functional）
- `devlog/step11-findings.md` — 实验发现

## Step 11 关键发现

### 空间分区有效降低压缩负担（P3 观察）
4 Tile 独立训练（各 25:1 压缩）聚合达 70.5%，超过 Step 7 单节点全图（99:1）的 67.4%。分布式空间分区将 PI 压缩负担分摊到 4 个 Tile，每 Tile 压缩比从 99:1 降至 25:1，有效补偿了局部视野信息损失。

### Lateral PI 交换对非重叠静态分类无效（P1 重要）
连接训练 70.2% ≈ 隔离训练 70.5%，lateral 零提升。根因：(1) 非重叠 patch PI 跨区域相关性极低；(2) lateral 头学习非平稳目标（encoder 持续更新导致 PI 分布漂移），误差从 0.23 增长到 0.38；(3) detached 方案下 alpha 无梯度路径，固定在初始值 0.01。

### Detached 梯度隔离是局部学习的正确实现（P0 关键）
初版设计合并 tile+lateral loss，导致 lateral 误差推动 encoder 产生"可预测但低维"的 PI，准确率从 80% 暴跌到 46.8%。修复为 detached 方案后无退化。**局部学习 = 梯度图不跨节点连通**。

### 核心模块零修改第九次验证（洞见九）
node.py/lateral.py/config.py/data.py/fm.py/freezing.py 等全部零修改。空间分区在实验脚本层实现。

详见 `devlog/step11-findings.md`。

## Step 11 实验结果

| 指标 | 值 |
|------|------|
| 空间分区 | 2×2 网格，每 Tile 14×14=196 像素 |
| 压缩比 | 206:8 ≈ 25:1（vs Step 7 的 99:1） |
| 隔离聚合准确率 | 70.5% |
| 连接聚合准确率 | 70.2% |
| Lateral 提升 | -0.3%（未达 ≥10% 目标） |
| 单 Tile 独立准确率 | 45-49% |
| 核心模块零修改 | 是（第 9 次） |
| 测试总数 | 518（+20） |

## Step 10 新增
- `experiments/step10_autonomous_growth.py` — 四阶段自主生长实验（**新建**）
  - Phase A: 种子通才训练（2000 步）
  - Phase B: WTA 竞争训练（8000 步，自动分裂+冻结）
  - Phase C: PredictionErrorRouter 评估
  - Phase D: 专化分析
- `tests/test_step10.py` — 18 个测试（13 quick + 5 functional）
- `devlog/step10-findings.md` — 实验发现

## Step 10 关键发现

### 自主生长超越手动分配（P0 关键验证）
训练集 81.7%（vs Step 9 手动 77.6%，+4.1%），测试集 79.2%（vs Step 9 手动 73.8%，+5.4%）。15 个自主生长节点比 10 个手动专家更好——WTA 竞争自然形成的专化边界优于强制单类训练，子代继承母体知识的 clone_mutate 起点更好。

### 自主生长速度超预期（P3 观察）
936 步内从 1 → 15 节点（MAX_NODES 上限），14 次分裂全部自然触发（横向分裂，PI variance 超阈值）。MNIST 多类混合数据的 PI variance 天然偏高，强烈驱动分裂。

### 专化层次结构自然涌现（P3 观察）
强专化（top-2 > 80%，如节点 8 类 2 占 91%）、中等专化、通才节点共存。通才节点作为"垃圾桶"是 WTA 自然产物。

### WTA 场景冻结阈值偏低（P2 改进）
8000 步无冻结事件。`freeze_error_threshold=0.04` 对 WTA 偏低（winner 误差波动 0.05-0.06）。建议提高到 0.06-0.08 或启用自适应冻结。

### 核心模块零修改第八次验证（洞见九）
WTA 训练循环完全在实验脚本层实现，复用 BifurcationTrigger/FreezingTracker/PredictionErrorRouter 公开接口。

详见 `devlog/step10-findings.md`。

## Step 10 实验结果

| 指标 | 值 |
|------|------|
| 种子→节点数 | 1 → 15 |
| 分裂事件 | 14（全部自然触发） |
| 冻结事件 | 0 |
| 训练集路由准确率 | 81.7% |
| 测试集路由准确率 | 79.2% |
| Step 9 训练集基线 | 77.6% |
| Step 9 测试集基线 | 73.8% |
| 核心模块零修改 | 是（第 8 次） |
| 测试总数 | 473（+18） |

## Step 9 新增
- `src/routing.py` — 预测误差路由器（**新建**）
  - `RoutingResult`：路由结果数据类
  - `PredictionErrorRouter`：感知区域 MSE 路由（spec §10.1 核心机制）
  - `ConfidenceRouter`：语义置信度投票（Step 7 方法，对照组）
  - `RandomRouter`：随机路由（基线）
- `experiments/step9_routing.py` — 六阶段路由实验
- `tests/test_routing.py` — 21 个测试（18 quick + 3 functional）

## Step 9 关键发现

### 预测误差路由有效（P0 解决）
训练集 77.6%，测试集 73.8%，远超 60% 目标。对比置信度投票 33.7%，随机 9.9%。感知区域预测误差是天然可比的跨节点路由信号，不需要归一化。解决了 Step 7 多节点集成准确率仅 22% 的问题。

### 弱类混淆与 PI 瓶颈（P3 观察）
类 5（53%）最弱，主要误路由到类 3 和类 1。794→8 极端压缩下视觉相似类区分度有限，是 PI 容量限制的必然结果。

### 核心模块零修改第七次验证（洞见九）
routing.py 独立新模块，只使用 forward/param_count/activation_count 公开接口。

详见 `devlog/step9-findings.md`。

## Step 9 实验结果

| 指标 | 值 |
|------|------|
| 预测误差路由训练集准确率 | 77.6% |
| 预测误差路由测试集准确率 | 73.8% |
| 置信度投票准确率 | 33.7% |
| 随机路由准确率 | 9.9% |
| 各节点独立准确率 | 100% |
| 路由成本/单次 forward | 10x |
| 核心模块零修改 | 是（第 7 次） |
| 测试总数 | 424（+21） |

## Step 7 新增
- `src/data.py` — 新增 `MNISTGenerator` 类（追加，不修改已有类）
  - 流式生成器：类分组块内连续采样，块边界切换类
  - `semantic_weight`：mask 中语义区域权重放大（利用已有 mask 机制）
  - `input_semantic_dropout`：训练时对输入帧语义区域置零，防止标签复制捷径
  - `synthetic` 模式：测试用，无需下载 MNIST
- `src/config.py` — +1 字段 `freeze_permanent`（向后兼容）
  - True = 冻结后永不挑战，参数永久只读
- `src/freezing.py` — +2 行判断（record_step + should_challenge）
  - freeze_permanent 模式下跳过挑战检测
- `experiments/step7_mnist.py` — 四阶段 MNIST 分类实验
- `tests/test_step7.py` — 16 个测试（quick + functional）
- `tests/test_freezing.py` — +5 个 freeze_permanent 测试

## Step 7 关键发现

### 标签复制捷径（P0，已解决）
训练时输入帧包含标签，节点通过 PI 直接转发标签而非从像素学习。解决：`input_semantic_dropout=1.0` 训练时置零输入语义区域。

### 灾难性遗忘（P0，已解决）
block_size=100 导致最后训练类覆盖前类（准确率 10%）。解决：block_size=10 + lr=5e-4（72.5%→67.4%）。

### 794→8→794 极端压缩下分类可行
单节点 67.4% 训练 / 65.8% 测试，远超 40% 目标。弱类 3/5/8 在 8-dim 空间难区分。

### 核心模块零修改第五次验证（洞见九）
node.py 等 8 个核心模块未修改。从确定性规则到统计模式的跨越，仍无需修改核心架构。

详见 `devlog/step7-findings.md`。

## Step 8 新增
- `src/warmup.py` — 节点热身训练（**新建**）
  - `InputSnapshotBuffer`：帧对快照缓冲区（deque，detach+clone）
  - `apply_random_mask`：输入随机掩码（Bernoulli）
  - `node_warmup`：热身训练 + 收敛检测 + 快速冻结
- `src/config.py` — +6 个 warmup 字段（向后兼容，默认 `warmup_enabled=False`）
- `experiments/step8_mnist_growth.py` — MNIST 持续生长实验（含曲线 + 架构图输出）
- `tests/test_warmup.py` — 14 个单元测试

## Step 8 关键发现

### 纵向子代无法突破 PI 瓶颈（P1）
母体 `Linear(794→8)` 冻结后，所有纵向子代 `Linear(8→8)` 无法提升分类准确率。充分训练（4200 步，77%）后冻结，9 个子代 → 77%，20 个子代 → 35%（早冻结时）。这是信息论硬约束：有损压缩一旦冻结，PI 空间内无法恢复丢失信息。与 Step 4（时序预测，子代改善 79.6%）形成对比。

### 收敛检测参数敏感性（P2）
MNIST 类切换噪声导致短窗口（300 步）误判收敛。需长窗口（≥2000 步）+ 高门槛才能区分"噪声波动"和"真正平台期"。

### 核心模块零修改第六次验证（洞见九）
node.py 等核心模块未修改。warmup.py 独立新模块。

详见 `devlog/step8-findings.md`。

## Step 7 实验结果

| 指标 | 值 |
|------|------|
| 单节点训练准确率 | 67.4% |
| 单节点测试准确率 | 65.8% |
| 彻底冻结独立准确率 | 100% |
| 冻结集成准确率 | 22%（路由待改善） |
| 语义 MSE 下降 | 0.148→0.068 |
| 核心模块零修改 | 是（第 5 次） |
| 测试总数 | 384（+21） |

## Step 6 新增
- `src/operator_library.py` — 算子库（**新建**）
  - `OperatorStatus`：ACTIVE / SUPERSEDED 枚举
  - `OperatorEntry`：算子条目（feature_identity_code + encoder/decoder deepcopy + 元数据）
  - `OperatorLibrary`：register / retrieve / instantiate_node / mark_superseded / reactivate
  - deepcopy 存储策略（与 mutation.py:snapshot_node 一致，支持变异后结构）
- `src/config.py` — 3 个新字段（向后兼容）
  - `challenge_dramatic_multiplier=3.0`：误差飙升判定倍率
  - `library_similarity_threshold=0.5`：库检索最低余弦相似度
  - `challenge_source_strategy="error_ratio"`：挑战者来源选择策略
- `src/freezing.py` — 最小扩展（完全向后兼容）
  - `freeze()` 新增可选 `operator_library` 参数，自动入库
  - `start_challenge()` 新增可选 `operator_library` + `current_error` 参数，挑战者来源选择
  - `complete_challenge()` 新增可选 `operator_library` + `frozen_operator_id` 参数，自动标记 SUPERSEDED
  - 新增 `frozen_snapshot_error` 和 `challenger_source` 属性
  - `_try_library_challenger()` 支持三种策略 + include_superseded
- `experiments/step6_operator_library.py` — 四阶段多环境实验
- `tests/test_operator_library.py` — 37 个单元测试（+11 新）
- `tests/test_step6.py` — 20 个集成测试
- `tests/test_freezing.py` — 新增 7 个策略测试

## Step 6 关键发现

### GoL 规则切换误差跳升幅度远超预期
冻结误差 ~0.008，切换规则+重置数据后误差跳到 0.12-0.25（15-30 倍）。dramatic_multiplier=3.0 下所有切换都判定为"剧烈飙升"。渐进式漂移需不重置数据，但 GoL 稳态对规则变化不敏感。

### PI 编码余弦相似度不适合跨源比较
不同随机种子训练的节点，PI 编码方向完全不同，相似度为负。特征身份码的价值在于同源节点的时序对比（历史版本回退），而非跨节点知识移植。

### 核心模块零修改第四次验证（洞见九）
node.py 等 8 个核心模块未修改。operator_library.py 独立新模块，freezing.py 仅增加可选参数。

### 库挑战者有效且快速收敛
Phase B 101 步胜出，Phase C 67 步胜出，与 clone_mutate 速度一致。

详见 `devlog/step6-findings.md`。

## Step 6 后续修复（4 个设计问题）

### P4：SUPERSEDED 库清空 → 环境感知状态管理
- `retrieve()` 新增 `include_superseded` 参数（SUPERSEDED 算子惩罚后可检索）
- `reactivate()` 方法允许旧算子"复活"
- 环境标签过滤：同标签算子排序优先

### P2：dramatic_multiplier 区分失效 → 可配置策略
- `challenge_source_strategy`：error_ratio（连续值域）/ library_first（离散域）/ clone_only（调试）
- 库检索启用 include_superseded，SUPERSEDED 算子也可作为挑战来源

### P1：PI 编码跨源不可比 → 文档化约束
- `retrieve()` docstring 明确跨源限制

### P3：GoL 稳态不敏感 → 已文档化（无代码改动）

## Step 6 实验结果

| 指标 | 值 |
|------|------|
| 库中算子 | 3（B3/S23, B36/S23, B368/S245）|
| ACTIVE 算子 | 1 |
| SUPERSEDED 算子 | 2 |
| Phase B 来源 | library:op_0000 |
| Phase C 来源 | library:op_0001 |
| Phase B 挑战步数 | 101 |
| Phase C 挑战步数 | 67 |
| 测试总数 | 363（+18 修复新增）|
| 回归 | 0 |

## Step 5 关键发现

### 零初始化神经元可被精准识别移除
Widen 新增的 4 个零初始化神经元训练 200 步后仍低活跃，被 ActivationTracker 精确定位 [8,9,10,11] 并由 Narrow 移除。

### FM 引导全部接受，未触发回退
三次 FM 验证（Deepen/Widen/Narrow）均接受。Gray-Scott 场景下 PI 非瓶颈，变异安全但改善有限。需 PI 瓶颈场景验证回退。

### 核心模块零修改第三次验证（验证洞见九）
node.py 等 6 个核心模块未修改。mutation.py 通过外部操作实现所有变异。

### Deepen 后误差短期上升但长期恢复
Deepen 后误差升 270%，但最终降至基线的 44%（0.0135→0.0059）。

详见 `devlog/step5-findings.md`。

## Step 4 关键发现

### PI 压缩不构成瓶颈（验证洞见二）
8:1 压缩的 8×8 Gray-Scott patch：单层 MLP 误差从 0.268 持续下降到 0.00002，无真正平台期。

### 纵向分裂触发策略
平台检测在平滑收敛时不触发。方案：冻结条件满足时优先触发分裂。

### 纵向链训练可行
分裂后误差先上升后恢复，最终改善 79.6%。scale 参数可能变负。

### 核心模块零修改（验证洞见九）
`node.py`、`fm.py`、`freezing.py`、`bifurcation.py`、`lateral.py` 均未修改。

详见 `devlog/step4-findings.md`。

## 已解决的阻塞项

### #1 预测编码更新规则 → 局部梯度下降
**代码**：`src/node.py:SEIANode.local_update()`

### #3 横向连接的数学定义 → spec §5.2.1
**代码**：`src/lateral.py:LateralConnection`

### #4 FM 时间窗口 → 100 步
**实现**：`src/fm.py:FMTracker(window_size=100)`

### #5 分裂触发阈值 → Phase 1 预设
**代码**：`src/bifurcation.py:BifurcationTrigger`

### #6 挑战胜出阈值 → Phase 1 预设
**代码**：`src/freezing.py:FreezingTracker`

## 待解决问题（按优先级）

### 技术债务（Phase 2 遗留，均非 P0 阻塞，Phase 2 核心验证标准已全部达成）

#### #7 生成代价 C_spawn（~~P2~~→**已完成**，spec §4.4）
**已实现**：FM 余额账户（`FMTracker.fm_balance`/`try_spend`/`add_credit`）+ 分裂前可选成本检查（`topology.add_node_from_parent(parent_fm_tracker=)` / `spawn_vertical(fm_tracker=)`）。`spawn_cost=0.0` 向后兼容（0=不检查），`initial_fm_balance=0.0` 控制子代初始信用。8 个新测试。

#### #13 阈值自适应机制（~~P2~~→**已完成**，洞见七）
**已实现**：`freezing.py` 冻结阈值自适应（warmup 期收集误差均值 × `freeze_relative_ratio`）+ 挑战阈值自适应（`frozen_snapshot_error × challenge_relative_multiplier`）。warmup 期间使用绝对值 fallback，与 `bifurcation.py` 模式一致。6 个新测试。

#### #14 数据新鲜度指标（P3，洞见十）
**现状**：Step 4 实验脚本中有监控代码（`data_variances` + `freshness_reset` 事件），但检测后**不执行实际 reset**。Step 5-9 实验无该监控。核心模块无实现。
**行动**：待需要时在实验脚本层完善检测→重置链。

#### #15 FM 回退验证（~~P2~~→**已完成**，Step 5 发现）
**已验证**：PI 瓶颈场景（794→8→794）下 snapshot/rollback 完整性（输出+参数完全恢复）+ Deepen encoder/decoder 后 FM ≤ 0（符合预期——PI 瓶颈限制信息量，加深无法突破）。4 个新测试。

#### #16 特征身份码跨源可比性（P3，Step 6 发现）
**现状**：问题已诊断（PI 编码跨源余弦相似度为负），docstring 已标注约束。Step 9 验证了替代方案：**感知区域预测误差**作为跨节点比较度量（洞见十八），准确率 77.6%。
**影响**：实际需求已被规避——路由用感知误差而非 PI 编码。
**行动**：维持现状。若未来需要跨源知识迁移，再考虑功能性指标方案。

#### #18 跨 Tile 置信度度量（P2，Step 16 发现）
**现状**：感知区域预测误差在跨 Tile 聚合中退化 -2.3%（空白 Tile 误差低但无语义信息）。同视野节点间可比（Step 9），跨视野失效。
**方案**：(1) 语义区域最大输出值作为置信度；(2) 语义预测的熵（低熵=高置信）；(3) Per-Tile 误差归一化（减历史平均后比较）。
**行动**：下个需要跨 Tile 聚合的 Step 中验证替代方案。

#### #17 旧数据低频回放（P3，spec §15.1）
**现状**：完全未实现。防遗忘已由冻结机制覆盖（§15.4），跨域共性发现的前提不满足（无多域同训、PI 编码跨源不可比）。
**行动**：Phase 3 多模态融合或首次多域同训时实现。方案为实验脚本层 DataMixer，核心模块零修改。

## 已完成
- [x] Phase 1 完成（Step 0-3，189 测试通过）
- [x] Phase 1 方法论提炼：10 条洞见（2026-03-09）
- [x] Step 4 完成：反应扩散 + 纵向分裂 + 冻结/挑战 + 250 测试通过（2026-03-09）
- [x] Step 5 完成：变异原语 + FM 引导 + 299 测试通过（2026-03-09）
- [x] Step 6 完成：算子库 + 多环境切换 + 345 测试通过（2026-03-09）
- [x] Step 7 完成：MNIST 语义区域 + 掩码推理分类 + 384 测试通过（2026-03-09）
- [x] **Phase 2 核心验证全部完成**（4 个 Step 验证标准达成，6 个技术债务遗留见"待解决问题"）
- [x] Step 10 完成：自主生长 + WTA 竞争专化 + 473 测试通过（2026-03-09）
- [x] 技术债务清理：#7（FM 余额 + C_spawn）+ #13（冻结/挑战自适应阈值）+ #15（FM 回退验证）+ 498 测试通过（2026-03-09）
- [x] Step 11 完成：多 Tile 空间协作 + 518 测试通过（2026-03-09）
- [x] Step 12 完成：多 Tile WTA + 537 测试通过（2026-03-09）
- [x] Step 13 完成：GoL 多 Tile Lateral + 560 测试通过（2026-03-10）
- [x] Step 14 完成：3×3 GoL + WTA + Lateral 组合验证 + 584 测试通过（2026-03-10）
- [x] Step 15 完成：MNIST Multi-Tile + WTA + Lateral 组合验证 + 606 测试通过（2026-03-10）
- [x] Step 16 完成：PI 宽度扩展 + 跨 Tile 聚合实验 + 631 测试通过（2026-03-10）

## 下一步：Phase 3 继续

Step 16 揭示了三个重要设计边界：(1) WTA 专化使 PI 宽度不再是瓶颈，(2) 感知误差在跨视野场景不可比，(3) WTA 生长取决于相对波动率而非绝对方差。
下一步可考虑：
- 语义级跨 Tile 置信度度量（解决 #18）
- 3×3 MNIST 更大规模扩展
- 新数据域引入（spec §15.2 阶段三：CIFAR-10 或其他更复杂数据）
- 结构生长策略自动选择（横向 vs 纵向）

## Phase 2 路线图

| Step | 数据 | 新机制 | 状态 |
|------|------|--------|------|
| Step 4 | 反应扩散 | 纵向分裂 | **已完成** |
| Step 5 | 复用 Step 4 | 变异原语 | **已完成** |
| Step 6 | 多环境切换 | 算子库 | **已完成** |
| Step 7 | MNIST | 语义区域 | **已完成** |
