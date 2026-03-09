# Phase 2 规则（来自 Phase 1 方法论提炼）

## Phase 2 目标
验证 Phase 1 未覆盖的核心机制：纵向分裂、变异原语、算子库、MNIST 感知数据。
对应 spec §20.2"硬件约束模拟"阶段和 §15.2 数据路径第二阶段。

## 架构约束

### 纵向分裂（spec §4.1.1 + §5.1）
- 触发：预测误差平台期（|Δε|/ε_avg < α 持续 N 步）
- 子代在**同一 Tile 内**生长，共享 Tile 内高带宽
- 纵向连接：母体→子代预测 + 子代→母体误差
- 缩放系数 s ≈ 0.01（"几乎不说话"开始）
- **预测接口宽度不可变**（PI 层在纵向链中是不变的瓶颈）

### 变异原语（spec §7.1-7.5）
- 四种原语：加宽、缩窄、加深/减层、加/减连接
- **PI 宽度不可变**（物理常量，禁止变异）
- 编码侧和解码侧**独立变异**
- FM 引导：改善→保留，恶化→回退（回退 ≠ 销毁独立子代）

### 算子库（spec §12 + §8.2）
- 冻结时快照预测输出模式（特征身份码），入库
- 检索基于特征身份码相似度
- 挑战者来源选择：误差轻微上升→克隆+变异，误差剧烈飙升→从算子库检索

## 设计指导（来自方法论洞见）

### 阈值策略（洞见七，Phase 2 升级）
- Phase 1 用绝对阈值（如 freeze_error_threshold=0.01），Phase 2 迁移为：
  - **相对阈值**：误差降到初始值的 N%
  - **运行时统计**：误差低于近 K 步均值的 M 倍标准差
- 配置中保留绝对阈值作为 fallback，优先使用自适应策略

### 数据管理（洞见十）
- 反应扩散方程可能是持续动态型（图灵斑图持续演化），与热传导不同
- MNIST 是静态数据集，需要设计数据采样策略（不是 PDE 的时序 step）
- 引入"数据新鲜度"监控：当输入数据方差持续下降时，提示可能需要环境刷新

### PI 压缩预判（洞见二）
- Step 4：反应扩散的非线性斑图信息密度高于线性热传导，PI 压力更大
- Step 7：MNIST 28×28=784 维，需多节点覆盖，单节点 patch 的冗余度取决于 patch 大小
- PI 压缩效率低 = 数据信息密度超过 PI 容量 → 期待横向/纵向分裂

### 知识继承（洞见六）
- 纵向子代继承母体编码器权重（子代看到的是母体 PI 输出的变换）
- 变异比例 μ=0.1 在 Phase 1 有效，更大域跨度（PDE→MNIST）可能需要更大 μ
- 挑战者来源从"总是克隆"升级为"根据误差幅度选择克隆或检索"

### 阈值迁移方案（洞见七工程化）

Phase 1 使用绝对阈值，Phase 2 迁移为自适应策略。绝对值保留为 fallback（warmup 期内使用）。

| config.py 参数 | Phase 1 绝对值 | Phase 2 自适应方案 | 默认值 |
|----------------|---------------|-------------------|--------|
| `freeze_error_threshold` | 0.01 | `mean(error[0:warmup]) * freeze_relative_ratio` | ratio=0.05 |
| `challenge_error_threshold` | 0.1 | `frozen_snapshot_error * challenge_relative_multiplier` | multiplier=10.0 |
| `horizontal_split_beta` | 0.5 | `mean(pi_var[0:warmup]) + Z * std(pi_var[0:warmup])` | Z=3.0 |
| `freeze_patience` | 50 | 保持绝对值（步数不需自适应） | 50 |
| `challenge_patience` | 20 | 保持绝对值 | 20 |
| `challenge_win_patience` | 30 | 保持绝对值 | 30 |

- 实现位置：`src/freezing.py:FreezingTracker` 和 `src/bifurcation.py:BifurcationTrigger`
- Step 4 实现时新增 config 字段：`adaptive_threshold_warmup=50`, `freeze_relative_ratio=0.05`, `challenge_relative_multiplier=10.0`
- warmup 期内使用绝对值 fallback，warmup 后切换为自适应

### 数据新鲜度检测（洞见十工程化）

Gray-Scott 时间特性由参数 (F,k) 决定——某些产生持续动态斑图，某些趋向稳态。

- 监控指标：`data_variance = var(input_frames[-W:])`，W=50
- 触发条件：`data_variance < freshness_ratio * warmup_variance`（ratio=0.1）
- 动作：reset 环境或小幅扰动 F/k 参数
- **在实验脚本中实现，非核心模块变更**
- 与热传导 Step 3 的定期 reset（100 步间隔）不同，此处按需触发

### PI 压缩效率决策树（洞见二工程化）

| PI MSE 相对级别 | 含义 | 预期行为 |
|----------------|------|---------|
| 极低（< 1e-4） | 数据高冗余（如热传导） | 单节点足够，不期待分裂 |
| 中等（1e-4 ~ 1e-2） | 合理压缩 | 正常训练，可能触发分裂 |
| 高（> 0.02） | PI 容量不足 | 强烈期待横向分裂（扩视野）|
| 收敛后仍高 | 数据本质复杂 | 考虑纵向分裂（加深）|

- 预判 Step 4：反应扩散非线性斑图信息密度高，预期 PI MSE 在"中等~高"范围
- 预判 Step 7：MNIST 784 维，单节点 patch 的 PI MSE 取决于 patch 大小和位置

## Step 4 具体实现指南

### ReactionDiffusionGenerator
- Gray-Scott 模型：∂u/∂t = Dᵤ∇²u - uv² + F(1-u)，∂v/∂t = Dᵥ∇²v + uv² - (F+k)v
- 参数空间丰富（F, k 决定斑图类型：点状、条纹、迷宫、自复制）
- 环境漂移 = 改变 F/k 参数 → 斑图类型变化
- 与热传导共享大部分接口（get_view_2d, step, reset, generate_sequence）

### 纵向分裂实现
- `src/node.py` 扩展：支持多层结构（encoder chain → PI → decoder chain）
- 或新建 `src/vertical.py`：纵向连接管理器（母体→子代预测 + 误差回传）
- 关键：子代的输入 = 母体 PI 的输出经变换，不是原始观察帧
