# SEIA v2 架构设计：标准预测编码 + 混合进化

> **日期**：2026-03-15
> **状态**：设计完成，待实现
> **动机**：v1 架构（encoder-PI-decoder + Tissue 网格）在 CIFAR-10 上撞墙于 ~21%，自生长仅在 WTA 横向扩展一个维度上有效。根本性重新设计以实现真正的自演化智能架构。

---

## 一、设计决策总表

| # | 问题 | 决策 |
|---|------|------|
| 1 | 自演化范围 | A+B+C 全层级：计算结构 + 拓扑组织 + 资源分配 |
| 2 | 竞争机制 | 混合进化：分裂时子代可变异出不同结构，与预设算子共存竞争 |
| 3 | 组织架构 | 去掉 Tile/Tissue，纯层级 Cell 结构，分形自相似 |
| 4 | 生长方向 | 自底向上：种子→横向扩展→上层协调者涌现 |
| 5 | 初始输入 | 渐进全量：先看低分辨率全貌，分裂后逐步提升分辨率 |
| 6 | 学习机制 | 标准预测编码：迭代推理调整激活 + 局部权重更新，废弃 encoder-decoder |
| 7 | 参数策略 | 所有参数可演化（有初始值），冻结后才不变 |
| 8 | 元学习 | 方案 C：带元学习但可通过配置关闭，形成对照实验 |

---

## 二、Cell 架构

### 2.1 核心结构

废弃 encoder-PI-decoder，基于标准预测编码重新定义 Cell：

```
Cell {
    # === 计算核心（标准预测编码）===
    μ: Tensor                    # 激活状态（推理时迭代调整）
    W: GenerativeModel           # 生成模型（结构由 genome 决定）

    # === 可演化基因组 ===
    genome: Genome               # 结构 + 参数的完整描述

    # === 元学习（可关闭）===
    meta_learner: MetaLearner | None

    # === 层级关系 ===
    children: list[Cell]         # 下级 Cell
    peers: list[Link]            # 同级连接
    parent: Cell | None          # 上级协调者（涌现后才有）

    # === 感受器 ===
    receptor: Receptor           # 从 observation 中提取本 Cell 视野

    # === 自监控 ===
    error_history: deque         # 预测误差历史
    fm_balance: float            # FM 余额
    state: ACTIVE | FROZEN       # 生命周期状态
}
```

### 2.2 与 v1 的关键变化

| 旧 | 新 | 理由 |
|----|-----|------|
| `encoder + decoder` | `W`（生成模型）+ `μ`（激活） | 标准 PC，知识存在 W 中，推理调整 μ |
| `config.pi_width` 固定 | `genome.pi_bandwidth` 可演化 | 消除硬编码参数 |
| `config.lr` 固定 | `genome.lr` 可演化 | 分裂时可变异 |
| `Tissue` 管理 Cell | `parent/children/peers` 自组织 | 去掉外部管理者 |
| `CellState: ACTIVE/FROZEN` | 保留，但冻结语义变化 | 冻结 = W 不变但 μ 仍迭代推理 |

---

## 三、基因组与生成模型

### 3.1 基因组结构

```
Genome {
    # === 结构基因 ===
    layers: list[LayerGene]      # 生成模型的层级描述

    # === 通信基因 ===
    pi_bandwidth: int            # 与邻居的通信带宽

    # === 学习基因 ===
    lr: float                    # 权重学习率
    inference_steps: int         # 推理迭代步数
    inference_alpha: float       # 推理步长

    # === 生命周期基因 ===
    plateau_patience: int        # 误差平台期耐心
    freeze_ratio: float          # 冻结阈值比例

    # === 变异基因 ===
    mutation_rate: float         # 数值参数变异幅度
    structure_mutation_prob: float  # 结构变异概率
}

LayerGene {
    operator: str                # "linear" | "conv1d" | "conv2d" | ...
    in_features: int             # 输入维度（自动推断）
    out_features: int            # 输出维度
    activation: str              # "tanh" | "relu" | "gelu" | "none"
    params: dict                 # 算子特有参数
}
```

### 3.2 生成模型构建

基因组 → 生成模型是确定性映射：

```python
def build_generative_model(genome: Genome) -> nn.Module:
    layers = []
    for gene in genome.layers:
        layer = OPERATOR_REGISTRY[gene.operator].build(
            gene.in_features, gene.out_features, **gene.params
        )
        layers.append(layer)
        if gene.activation != "none":
            layers.append(ACTIVATION_REGISTRY[gene.activation]())
    return nn.Sequential(*layers)
```

### 3.3 变异机制

**数值变异**（每次分裂必发生）：
```python
child.genome.lr = parent.genome.lr * (1 + randn() * mutation_rate)
child.genome.pi_bandwidth = clamp(
    parent.genome.pi_bandwidth + randint(-2, 2), min=2
)
# ... 所有数值参数类似处理
```

**结构变异**（以 `structure_mutation_prob` 概率发生）：
- 替换算子：随机选一层，换成另一种算子
- 增加层：在随机位置插入一层（初始为恒等映射）
- 删除层：随机移除一层（仅在 depth > 1 时）
- 调整宽度：改变某层的输出维度
- 从算子库导入：用预设算子或归档算子替换

结构变异后权重随机初始化；数值变异后权重从母体复制+扰动。

### 3.4 种子基因组

```python
SEED_GENOME = Genome(
    layers=[LayerGene("linear", "auto", 32, "tanh")],
    pi_bandwidth=8,
    lr=1e-3,
    inference_steps=5,
    inference_alpha=0.1,
    plateau_patience=50,
    freeze_ratio=0.3,
    mutation_rate=0.1,
    structure_mutation_prob=0.1,
)
```

---

## 四、标准预测编码 — 推理与学习

### 4.1 单 Cell 的 PC 循环

```
推理阶段（快时间尺度）— 每次输入都执行:
  μ ← 初始化（零 / top_down_prior / 上次缓存）
  for t in range(inference_steps):
      prediction = W(μ)
      ε = observation - prediction
      μ ← μ - α · ∂ε²/∂μ
  输出: 收敛后的 μ 和 ε

学习阶段（慢时间尺度）— 仅 ACTIVE 状态:
  ΔW = -lr · ε ⊗ ∂prediction/∂W    # 局部 Hebbian

元学习阶段（可选）:
  meta_W 根据 ε 趋势调整 genome
```

### 4.2 推理梯度

**方式 a — 解析梯度（推荐）**：

对 Linear (prediction = W·μ + b)：
```
μ ← μ + α · Wᵀ · ε
```

每种算子注册时附带其解析推理梯度函数。

**方式 b — 自动微分（fallback）**：

对复杂组合模型，用 `torch.autograd.grad` 计算 ε 对 μ 的梯度。注意：autograd 仅用于推理（计算 μ 梯度），不用于学习（W 更新仍是局部 Hebbian）。

### 4.3 多层生成模型的局部学习

每层独立计算局部误差和局部更新：
```
Layer N:   εₙ = μₙ₋₁ - Wₙ(μₙ)
           ΔWₙ = -lr · εₙ · μₙᵀ
```

### 4.4 冻结后的行为

- ACTIVE：推理 ✓ + 学习 ✓ + 元学习 ✓
- FROZEN：推理 ✓ + 学习 ✗ + 元学习 ✗
- 冻结 = "知识固化但仍能思考"，可被挑战者替换

### 4.5 PI 通信

- 每个 Cell 的 μ 有 `genome.width` 维
- 与邻居通信时只传输 μ 的前 `genome.pi_bandwidth` 维
- 差值部分是 Cell 的"私有表征"
- 对应硬件上不同层级的物理带宽约束

---

## 五、层级生长机制

### 5.1 三种生长信号

**EXPAND（横向扩展）**：
- 触发：μ 的时间方差持续高于阈值
- 含义：信息太多太杂，一个 Cell 处理不了
- 动作：分裂出同级 peer，分担输入空间

**DEEPEN（纵向加深）**：
- 触发：ε 平台期（不再下降但仍较高）
- 含义：生成模型结构不够表达
- 动作：分裂出 child，在 μ 空间做更精细建模

**COORDINATE（协调涌现）**：
- 触发：多个 peer Cell 的 μ 出现稳定相关性
- 含义：这群 Cell 之间有规律可抽取
- 动作：涌现上层 parent Cell，以 peer 们的 μ 为输入

### 5.2 自底向上生长过程

```
阶段 0: 种子 Cell，接收低分辨率全量输入
阶段 1: EXPAND → 两个 Cell，各负责输入的不同区域
阶段 2: 继续 EXPAND → 多个 Cell 覆盖输入空间，分辨率提升
阶段 3: COORDINATE → 上层协调者涌现
阶段 4: 递归 → 更高层级继续涌现
```

### 5.3 协调者的 PC 循环

```
协调者的 observation = concat([child.μ[:π] for child in children])
协调者的 prediction = W_coord(μ_coord)

自底向上: 子 Cell 的 μ[:π] 汇报给协调者
自顶向下: 协调者的 prediction 作为子 Cell 推理的初始 μ (top-down prior)
```

### 5.4 分辨率提升

```
初始: 种子 Cell 看 downsample(input, factor=N)
扩展后: 每个 Cell 看更小但更精细的区域
最终: 每个 Cell 看原始分辨率的一小块

规律: 每个 Cell 看到的数据量大致恒定，
     集体覆盖的空间分辨率随扩展提升
```

### 5.5 生长约束

- FM 余额必须充足才能分裂
- 总节点数可选设上限
- 同级 peer ≥ 3 才考虑涌现协调者
- 淘汰机制回收 FM 持续为负的 Cell

---

## 六、评分与竞争系统

### 6.1 FM 重定义

```
FM_i = ΔPredictionQuality_i / Energy_i

Energy = W.param_count × genome.width × genome.inference_steps
```

推理步数进入能量公式——驱动系统演化出高效推理。

### 6.2 三维评价

| 维度 | 度量 | 用途 |
|------|------|------|
| FM（功能贡献）| 预测误差下降量 / 能量 | 资源分配、分裂权限 |
| SI（结构健全度）| 冗余覆盖率 × 推理稳定性 | 淘汰决策 |
| AP（适应潜力）| 新数据上的误差下降速率 | 环境漂移时的保留决策 |

### 6.3 竞争场景

- **同级 peer 竞争**：FM 排名淘汰，SI/AP 保护有结构价值或高潜力的 Cell
- **算子竞争**：分裂变异出不同结构，FM 自然选出最适合的算子
- **冻结者 vs 挑战者**：环境漂移时挑战者替换过时的冻结者

### 6.4 淘汰与回收

```
FM > 0                        → KEEP
FM ≤ 0 但 SI 高               → KEEP_REDUNDANCY
FM ≤ 0 但 AP 高               → KEEP_POTENTIAL
FM < 0 持续 N 步且 SI/AP 低   → RECYCLE
```

回收时：解除连接，子 Cell 重新挂载，FM 余额归还，冻结过的 genome 归档。

---

## 七、元学习系统

### 7.1 定位

元学习是 Cell 的可选能力层——学习如何学习。通过 `config.meta_enabled` 开关控制。

### 7.2 输入信号

```
MetaSignals {
    ε_mean, ε_trend, ε_variance     # 误差动力学
    convergence_steps, μ_change_rate  # 推理效率
    fm_current, fm_trend, energy      # 资源效率
    peer_fm_rank, peer_count          # 竞争压力
}
```

### 7.3 输出（基因组调整）

元学习只调整连续参数（lr、inference_steps、inference_alpha、mutation_rate 等），不改变离散结构。结构变化只在分裂时通过基因组变异发生。

### 7.4 元学习的学习规则

预测编码的递归应用：
```
时刻 t: 产生调整，预测 "调整后 ε 应下降 δ_predicted"
时刻 t+k: 观察 δ_actual，元预测误差 = δ_actual - δ_predicted
更新: Δmeta_W = -meta_lr · 元预测误差 · signalsᵀ
```

### 7.5 四个时间尺度

| 尺度 | 操作 | 频率 |
|------|------|------|
| 快 | 推理（μ 调整）| 每次输入 |
| 中 | 学习（W 调整）| 每次输入后 |
| 慢 | 元学习（genome 调整）| 每 M 步 |
| 极慢 | 演化（genome 变异）| 分裂时 |

### 7.6 安全约束

- 单次调整不超过当前值的 20%
- 硬边界约束（PARAM_CONSTRAINTS）
- 回滚机制：连续恶化 → 恢复调整前状态 + 降低 meta_lr

### 7.7 关闭时的行为

`meta_enabled=False` 时：元学习器不创建，genome 参数在 Cell 生命周期内仅由分裂变异改变。纯达尔文演化，可作为对照。

---

## 八、通用输入接口与数据适应

### 8.1 统一输入格式

```python
class ObservationFrame:
    raw: torch.Tensor    # 1D 浮点向量，任意长度
    timestamp: int       # 时间戳
```

系统不知道数据类型。外部适配器（在系统边界）将图像/音频/传感器数据转为统一格式。

### 8.2 感受器（Receptor）

```python
class Receptor:
    offset: int      # 在 observation 中的起始位置
    length: int      # 提取长度
    stride: int      # 采样步长（stride>1 = 降分辨率）

    def extract(self, obs: ObservationFrame) -> torch.Tensor:
        indices = range(self.offset,
                       min(self.offset + self.length * self.stride, len(obs.raw)),
                       self.stride)
        return obs.raw[list(indices)]
```

感受器参数全部可演化。种子 Cell 的感受器覆盖全量输入但大步长（低分辨率），分裂时子代感受器覆盖子区域但步长减小（高分辨率）。

### 8.3 数据结构自发现

不同数据类型在 1D 展平后有不同统计结构，PC 的预测误差自动反映差异：
- 图像（空间局部性）→ 局部细分涌现
- 音频（时间局部性）→ 短窗口切分涌现
- 传感器（维度独立）→ 按通道分裂涌现

### 8.4 语义输出

无分类头，分类是预测的副产品：
```
训练: observation = [数据区域 | 标签 one-hot]
推理: observation = [数据区域 | 掩码零值]
分类 = argmax(prediction[标签区域])
```

---

## 九、连接与通信

### 9.1 Link 结构

```python
class Link:
    W_ab: nn.Module        # A 预测 B 的 μ
    W_ba: nn.Module        # B 预测 A 的 μ
    genome: LinkGenome {
        bandwidth: int     # 通信带宽
        coupling: float    # 耦合强度（初始小，可演化）
        operator: str      # 预测头算子类型
    }
    flow_ab: deque         # A→B 误差流量历史
    flow_ba: deque         # B→A 误差流量历史
    fm_balance: float      # Link 自身的 FM
```

Link 不区分横向/纵向——统一机制，语义由层级关系隐式决定。

### 9.2 通信协议

```
A 发送 μ_a[:bandwidth] → B
B 预测 A: pred_ba = W_ba(μ_b_public)
预测误差: ε_ba = μ_a_public - pred_ba
融合: μ_a += coupling · ε_ab, μ_b += coupling · ε_ba
```

通信量自适应：环境稳定 → ε 小 → 几乎不传；环境突变 → ε 大 → 大量交换。

### 9.3 连接生命周期

- **诞生**：分裂时自动建立；协调者涌现时建立
- **淘汰**：fm_balance < 0 持续 N 步 + 双向零流量 → 断开
- **新建**：协调者发现两个无连接 Cell 的 μ 相关性高 → 建立直连

### 9.4 拓扑涌现

不预设拓扑。连接完全由数据驱动：
- 分裂建立近邻连接
- 相关性高的远距离 Cell 可建立长程连接
- 图像数据上可能涌现类似 2D 网格的拓扑——但这是结果，不是假定

### 9.5 带宽约束

- 同级 peer：`min(A.pi_bandwidth, B.pi_bandwidth)` 全带宽
- parent-child：同上
- 长程连接：带宽减半（长距离传输成本高）

连接成本计入 FM：`link_fm = (benefit_a + benefit_b) / link_energy`

---

## 十、系统运行循环

### 10.1 单步六阶段

```
Phase 1: 感受 — 叶子 Cell 通过 Receptor 提取视野
Phase 2: 自底向上推理 — 叶子→根，逐层推理+peer交换
Phase 3: 自顶向下修正 — 根→叶子，prior 下发+微调
Phase 4: 学习 — 所有 ACTIVE Cell/Link 局部更新
Phase 5: 元学习 — 每 M 步调整 genome（可选）
Phase 6: 结构决策 — 生长/冻结/淘汰
```

### 10.2 并行性

可并行：同级 Cell 推理、同级 Link 交换、所有 Cell/Link 学习
必须串行：自底向上 vs 自顶向下、结构决策（需全局 FM）

### 10.3 计算复杂度

```
每步: O(N × S × P + E × D)
N=Cell数, S=推理步数, P=W参数量, E=Link数, D=μ维度
vs 旧架构 O(N × P): 新增 ×S 推理迭代开销
FM 把 inference_steps 纳入能量 → 演化压力驱动 S 最小化
```

---

## 十一、算子库与知识传承

### 11.1 双重角色

- **预设算子**：人工注入的先验（Linear, Conv, Attention...），作为基因库的"成熟基因"
- **归档算子**：系统运行中冻结 Cell 自动存入的 genome + W 快照

### 11.2 算子注册表

```python
OPERATOR_REGISTRY = {
    "linear": OperatorEntry(builder=nn.Linear, inference_grad=..., ...),
    "conv1d": OperatorEntry(builder=nn.Conv1d, inference_grad=..., ...),
    "conv2d": OperatorEntry(builder=nn.Conv2d, inference_grad=..., ...),
    "attention": OperatorEntry(builder=SelfAttention, inference_grad=..., ...),
}
```

新算子只需注册，系统自动纳入变异候选，FM 竞争决定使用。

### 11.3 三种基因来源

分裂时子代基因来自：
- **母体变异**（60%）：复制+扰动
- **预设算子**（20%）：结构变异时从注册表选择
- **归档算子**（20%）：复用冻结知识，加速收敛

比例本身可演化。

### 11.4 知识传承循环

```
Cell 成熟 → 冻结 → genome+W 归档
           ↓
环境变化 → 新 Cell 分裂 → 从归档复用知识
           ↓
旧知识在新环境中加速适应
```

算子库定期淘汰低价值归档，保持容量上限。

---

## 十二、配置与可演化参数

### 12.1 三层分类

| 层级 | 说明 | 可演化 | 例 |
|------|------|--------|---|
| 物理常量 | 硬件限制 | 否 | 软件阶段无 |
| 系统配置 | 搜索空间边界 | 否 | max_cells, meta_enabled |
| 可演化参数 | 基因组参数 | 是 | lr, pi_bandwidth, inference_steps |

### 12.2 系统配置

```python
class SystemConfig:
    meta_enabled: bool = True
    archive_enabled: bool = True
    max_cells: int = 1000
    max_depth: int = 10
    max_inference_steps: int = 50
    min_pi_bandwidth: int = 2
    max_pi_bandwidth: int = 256
    recycle_patience: int = 100
    coordinate_check_interval: int = 50
    library_max_size: int = 500
    available_operators: list[str] = ["linear", "conv1d", "conv2d", "attention"]
```

### 12.3 参数演化路径

```
路径 A: 分裂变异（始终启用）
路径 B: 元学习调整（meta_enabled=True 时）
路径 C: 冻结锁定（冻结时）
```

所有参数经 PARAM_CONSTRAINTS 验证合法性。

### 12.4 持久化

保存完整系统状态：所有 Cell（genome + W + μ + 状态）、拓扑关系、Link 状态、算子库、全局步数。恢复后从断点继续演化。

---

## 十三、迁移路径与测试策略

### 13.1 现有代码处置

| 文件 | 处置 | 理由 |
|------|------|------|
| cell.py | 重写 | encoder-decoder → 标准 PC |
| link.py | 重写 | 新增 Link genome、生命周期 |
| tissue.py | 删除 | 层级结构替代网格 |
| tiler.py | 删除 | Receptor 替代 AutoTiler |
| config.py | 重写 | SEIAConfig → SystemConfig + SeedGenome |
| adversarial_encoder.py | 归档 | 作为算子库预设算子 |
| serializer.py | 保留 | 时间序列适配器 |
| library.py | 重写 | 新算子库 + 归档 |
| data.py | 保留 | 数据加载 |

### 13.2 新文件结构

```
src/
├── cell.py              # 标准 PC Cell
├── genome.py            # Genome + LayerGene + 变异
├── link.py              # Link（双向预测通道）
├── receptor.py          # Receptor（可演化感受器）
├── meta.py              # MetaLearner（可关闭）
├── system.py            # System（运行循环+结构决策）
├── library.py           # OperatorLibrary
├── evaluation.py        # FM + SI + AP
├── config.py            # SystemConfig + SeedGenome
├── operators/           # 算子注册
│   ├── __init__.py      # OPERATOR_REGISTRY
│   ├── linear.py
│   ├── conv.py
│   └── attention.py
├── adapters/            # 数据适配器
│   ├── image.py
│   ├── sequence.py
│   └── sensor.py
└── data.py
```

### 13.3 分阶段实现

| Phase | 目标 | 核心文件 | 成功标准 |
|-------|------|---------|---------|
| A | 核心重建 | cell.py, genome.py, config.py, operators/linear.py | PC 推理收敛 + 学习降误差 + 解析梯度正确 |
| B | 连接与层级 | link.py, receptor.py, system.py | Link 交换改善预测 + 协调者涌现 |
| C | 演化与竞争 | evaluation.py, library.py, operators/conv.py | 算子竞争合理 + FM 淘汰正常 |
| D | 元学习 | meta.py | meta=True 优于 False + 安全约束有效 |
| E | 端到端验证 | adapters/, 实验脚本 | MNIST ≥80% + CIFAR-10 >21% + 跨域自适应 |

### 13.4 端到端成功标准

- MNIST ≥ 80%（不低于旧架构太多）
- CIFAR-10 > 21%（突破旧天花板）
- 跨域切换后系统自恢复
- meta=True vs False 有可量化差异

---

## 附录：与 principles.md 的映射

| 原则 | 本设计的对应 |
|------|------------|
| 本体发生（道生一） | 种子 Cell 开始，分裂演化 |
| 身份即过程 | Cell 的 genome/W/μ 持续变化 |
| 预测编码 | 标准 PC 作为核心学习机制 |
| 学习机制开放性 | 算子注册表允许不同学习结构共存 |
| 误差即信号 | EXPAND/DEEPEN/COORDINATE 三信号 |
| 参数固化 | FROZEN 状态 = W 不变但 μ 仍推理 |
| 多维评价 | FM + SI + AP |
| 治理自相似性 | 每层 Cell 相同的 predict→compare→adapt |
| 存在即连接 | Link 机制，无全局 ID |
| 带宽即先验 | pi_bandwidth 约束通信 |
| 持续演化律 | 完整持久化，永不归零 |
| 观测者即园丁 | 适配器选择数据，不直接操纵结构 |
