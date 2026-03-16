# 《自演化智能架构：技术设计规格》 (v5.0)
# Self-Evolving Intelligence Architecture (SEIA)

> **定位**：本文档是《自演化智能架构：总体原则手册 v5.0》的工程补充。手册定义"为什么"，本文档定义"是什么"和"怎么做"。
>
> **原则**：凡手册已定义的哲学原则，本文档不重复。本文档仅记录已经过讨论确认的技术设计决策，以及明确标注为"不预设、观察涌现"的留白区域。
>
> **版本说明**：
> - v5.0 架构重设计：标准预测编码 + 混合进化 + 层级 Cell 结构。废弃 encoder-decoder、Tile/Tissue 网格。
> - v4.1 及之前版本见 `docs/archive/spec-v4.1.md`。

---

## 第一章：设计决策总表

| # | 问题 | 决策 |
|---|------|------|
| 1 | 自演化范围 | A+B+C 全层级：计算结构 + 拓扑组织 + 资源分配 |
| 2 | 竞争机制 | 混合进化：分裂时子代可变异出不同结构，与预设算子共存竞争 |
| 3 | 组织架构 | 纯层级 Cell 结构，分形自相似 |
| 4 | 生长方向 | 自底向上：种子→横向扩展→上层协调者涌现 |
| 5 | 初始输入 | 渐进全量：先看低分辨率全貌，分裂后逐步提升分辨率 |
| 6 | 学习机制 | 标准预测编码：迭代推理调整激活 + 局部权重更新 |
| 7 | 参数策略 | 所有参数可演化（有初始值），冻结后才不变 |
| 8 | 元学习 | 带元学习但可通过配置关闭，形成对照实验 |
| 9 | 结构搜索策略 | 发育规则参数化：搜索生长规则而非结构本身（NDP/LNDP 2024） |
| 10 | 结构决策信号 | 自由能 = 预测误差改善 - MDL 复杂度代价（奥卡姆剃刀） |
| 11 | 饱和管理 | 稳态可塑性管长期稳定 + 激活函数可演化（种子 none，DEEPEN 引入非线性） |
| 12 | 表征分化 | 侧向抑制（除法归一化）：推理后执行，驱动同层 Cell 自动分化 |

---

## 第二章：Cell 架构

### 2.1 核心结构

基于标准预测编码定义 Cell：

```
Cell {
    # === 计算核心（标准预测编码）===
    pc_layers: list[PCLayer]     # 分层 PC 单元栈（每层持有 Wₙ, μₙ, εₙ）
    # 对外接口: cell.mu → 最高层 μ, cell.epsilon → 最底层 ε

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
    state: ACTIVE | FROZEN | MARKED | BUFFERED  # 生命周期状态

    # === 冻结休眠相关 ===
    frozen_error_baseline: float | None  # 冻结时的误差均值基线
    _last_awake_step: int = 0            # 最近一次唤醒的全局 step（容量压力回收排序用）
}
```

### 2.2 关键设计点

- 知识存在 W（生成模型）中，推理时调整 μ（激活状态）
- 所有参数通过 genome 描述，均可演化
- 冻结 = W 不变，μ 仅做单步响应（休眠旁听）；当输入匹配时选择性唤醒参与侧向抑制
- 层级关系（parent/children/peers）自组织，无外部管理者

---

## 第三章：基因组与生成模型

### 3.1 基因组结构

```
Genome {
    # === 结构基因 ===
    layers: list[LayerGene]      # 生成模型的层级描述
    width: int                   # μ 的维度（= 生成模型输入维度）

    # === 通信基因 ===
    pi_bandwidth: int            # 与邻居的通信带宽（≤ width）

    # === 学习基因 ===
    lr: float                    # 权重学习率
    inference_steps: int         # 推理迭代步数
    inference_alpha: float       # 推理步长

    # === 变异基因 ===
    mutation_rate: float         # 数值参数变异幅度

    # === 发育基因（可演化的生长规则）===
    developmental: DevelopmentalGene  # 详见 §3.6
}

DevelopmentalGene {
    # === 生长规则 ===
    expand_threshold: float = 0.5       # 误差方差阈值触发 EXPAND
    expand_direction: str = "width"     # "width" | "depth"
    expand_aggression: float = 0.3      # 过度生产因子（子代数 = max(1, round(aggression * 3))）
    expand_gain_estimate: float = 1.0   # EXPAND 预期收益估计系数
    struct_mutation_rate: float = 0.1   # 结构变异概率

    # === 冻结规则 ===
    freeze_patience: int = 50           # 稳定步数阈值
    freeze_error_ratio: float = 0.1     # 误差方差/均值比阈值
    freeze_fm_min: float = 0.01         # 冻结所需最低 FM，低于则触发分化压力
    wake_ratio: float = 1.3             # 唤醒阈值：ε < baseline × wake_ratio 时唤醒

    # === 回收规则 ===
    recycle_fm_threshold: float = 0.0   # FM 标记阈值
    recycle_buffer_steps: int = 30      # 标记后缓冲期

    # === 稳态可塑性（详见 §4.6）===
    homeo_tau: float = 50.0             # 稳态时间常数
    homeo_target: float = 0.3           # 目标活动水平

    # === 侧向抑制（详见 §10.1.2）===
    lateral_inhibition_strength: float = 0.5

    # === 复杂度惩罚（详见 §6.1）===
    complexity_alpha: float = 0.01      # MDL 复杂度权重
}

LayerGene {
    operator: str                # "linear" | "conv1d" | "conv2d" | ...
    in_features: int             # 输入维度（自动推断）
    out_features: int            # 输出维度
    activation: str              # "tanh" | "relu" | "gelu" | "none"
    params: dict                 # 算子特有参数
    adversarial: bool = False    # 对抗双路径修饰符（详见下方）
    adv_lr_scale: float = 0.1    # W⁻ 学习率 = lr × adv_lr_scale
}

**对抗双路径修饰符**：当 `adversarial=True` 时，该层自动拆分为 W⁺（半宽度，Hebbian）+ W⁻（半宽度，spectral norm，anti-Hebbian）。构建时由 AdversarialWrapper 包装底层算子。参数量守恒（两路各半宽度），FM 竞争公平。对抗是架构层面的结构模式，与算子类型正交——任何注册算子均可被包装。种子不启用，通过 `toggle_adversarial` 结构变异涌现。
```

### 3.2 维度推断规则

生成模型 W 的输入是 μ（genome.width 维），输出必须等于 observation 维度（obs_dim）。obs_dim 的确定规则：
```
叶子 Cell: obs_dim = receptor.output_dim（= receptor.length）
协调者 Cell: obs_dim = sum(child.pi_bandwidth for child in children)
DEEPEN child: obs_dim = mother.pi_bandwidth
```

维度链推断规则：

```
单层: layers[0].in_features = genome.width
      layers[0].out_features = obs_dim  # 自动设置

多层: layers[0].in_features = genome.width
      layers[i].in_features = layers[i-1].out_features  # 链式推断
      layers[-1].out_features = obs_dim     # 最后一层匹配 observation
```

分裂时 observation 维度改变（Receptor 视野调整），需重建生成模型最后一层。其他层的权重可从母体复制。

### 3.3 生成模型构建

基因组 → 生成模型是确定性映射：

```python
def build_generative_model(genome: Genome, obs_dim: int) -> nn.Module:
    layers = []
    # 强制最后一层输出匹配 observation 维度
    genome.layers[-1].out_features = obs_dim
    # 链式推断 in_features
    genome.layers[0].in_features = genome.width
    for i in range(1, len(genome.layers)):
        genome.layers[i].in_features = genome.layers[i-1].out_features
    # 构建
    for gene in genome.layers:
        if gene.adversarial:
            half = gene.out_features // 2
            other = gene.out_features - half
            pos = OPERATOR_REGISTRY[gene.operator].build(gene.in_features, half, **gene.params)
            neg = OPERATOR_REGISTRY[gene.operator].build(gene.in_features, other, **gene.params)
            layer = AdversarialWrapper(pos, neg, adv_lr_scale=gene.adv_lr_scale)
        else:
            # 原有构建逻辑...
            layer = OPERATOR_REGISTRY[gene.operator].build(
                gene.in_features, gene.out_features, **gene.params
            )
        layers.append(layer)
        if gene.activation != "none":
            layers.append(ACTIVATION_REGISTRY[gene.activation]())
    return nn.Sequential(*layers)
```

### 3.4 变异机制

**数值变异**（每次分裂必发生）：
```python
child.genome.lr = parent.genome.lr * (1 + randn() * mutation_rate)
child.genome.pi_bandwidth = clamp(
    parent.genome.pi_bandwidth + randint(-2, 2), min=2
)
# ... 所有数值参数类似处理
```

**结构变异**（以 `developmental.struct_mutation_rate` 概率发生，EXPAND 分裂时触发）：
- 替换算子：随机选一层，换成另一种算子
- 增加层：在随机位置插入一层（初始为恒等映射）
- 删除层：随机移除一层（仅在 depth > 1 时）
- 调整宽度：改变某层的输出维度
- 从算子库导入：用预设算子或归档算子替换
- toggle_adversarial：随机选一层，翻转 adversarial 标志（结构变异后权重随机初始化）
- change_activation：随机选一层，换成另一种激活函数（tanh/relu/gelu/none）

**权重继承规则**：
- 数值变异 → 权重从母体复制+扰动（最底层 pc_layers[-1] 按 receptor 重叠区域复制，其他层完整复制）
- 结构变异 → 权重随机初始化（层数/算子改变后维度不匹配）
- `mutate_structure` 返回标志 `structure_changed`，决定走哪条路径

### 3.5 种子基因组

```python
SEED_GENOME = Genome(
    layers=[LayerGene("linear", "auto", 32, "none")],  # 单层不需要非线性
    width=32,
    pi_bandwidth=8,
    lr=1e-3,
    inference_steps=5,
    inference_alpha=0.1,
    mutation_rate=0.1,
    developmental=DevelopmentalGene(),  # 全部使用默认值
)
```

### 3.6 发育基因详述

发育基因编码"生长规则"而非"结构本身"——搜索空间从"所有可能拓扑"压缩到"十几个实数参数"（参见 NDP/LNDP 2024, devlog/step35-research.md §一）。

EXPAND 分裂时，子代继承母体的发育基因 + 数值变异。子代可能演化出比母体更激进（低 expand_threshold）或更保守（高 freeze_patience）的生长策略，由 FM 竞争自然选择。

PARAM_CONSTRAINTS 范围约束：
```
expand_threshold:    [0.01, 5.0]
expand_aggression:   [0.1,  2.0]    # 上限 → 最多 6 个子代
expand_gain_estimate:[0.1, 10.0]
struct_mutation_rate:[0.0,  0.5]
freeze_patience:     [10,  200]
freeze_error_ratio:  [0.01, 0.5]
freeze_fm_min:       [0.0,  0.5]
wake_ratio:          [0.5,  3.0]
recycle_fm_threshold:[-1.0, 0.5]
recycle_buffer_steps:[0,   100]
homeo_tau:           [10.0, 200.0]
homeo_target:        [0.05, 0.8]
lateral_inhibition_strength: [0.0, 0.8]
complexity_alpha:    [0.0,  1.0]
```

---

## 第四章：标准预测编码 — 推理与学习

### 4.1 单 Cell 的 PC 循环

```
推理阶段（快时间尺度）— 每次输入都执行:
  μ ← 初始化（零 / top_down_prior / 上次缓存）
  for t in range(inference_steps):
      prediction = W(μ)
      ε = observation - prediction
      μ ← μ - α · ∂L/∂μ             # L = ½||ε||²，梯度下降
  输出: 收敛后的 μ 和 ε

学习阶段（慢时间尺度）— 仅 ACTIVE 状态:
  ΔW = lr · ε · μᵀ                  # 局部 Hebbian，正号使误差减小

元学习阶段（可选）:
  meta_W 根据 ε 趋势调整 genome
```

**数学推导**（以 Linear 为例）：

损失 L = ½||ε||² = ½||observation - W·μ||²

推理梯度：∂L/∂μ = -Wᵀε，所以 μ ← μ - α·(-Wᵀε) = μ + α·Wᵀε ✓

学习梯度：∂L/∂W = -ε·μᵀ，所以 W ← W - lr·(-ε·μᵀ) = W + lr·ε·μᵀ ✓

符号约定：ε = observation - prediction，当预测偏小时 ε > 0，更新使 W 增大以产生更大的预测。

### 4.2 推理梯度

**方式 a — 解析梯度（推荐）**：

对 Linear (prediction = W·μ + b)：
```
μ ← μ + α · Wᵀ · ε       # 来自 ∂(½||ε||²)/∂μ = -Wᵀε
```

对 Conv1d：使用转置卷积计算 ∂L/∂μ。每种算子注册时附带其解析推理梯度函数。

**方式 b — 自动微分（fallback）**：

对复杂组合模型，用 `torch.autograd.grad` 计算 L 对 μ 的梯度：
```python
μ.requires_grad_(True)
L = 0.5 * ((observation - W(μ)) ** 2).sum()
μ_grad = torch.autograd.grad(L, μ)[0]
μ = (μ - α * μ_grad).detach()    # 梯度下降最小化 L
```
注意：autograd 仅用于推理（计算 μ 梯度），不用于学习（W 更新仍是局部 Hebbian）。
对抗层（AdversarialWrapper）始终使用 autograd fallback，因为 W 不是原始算子的直接实例。

### 4.3 多层生成模型的局部学习

每层独立计算局部误差和局部更新（标准分层 PC）：
```
层级约定: μ₀ = observation（固定，不更新）, μ₁ = 第一层表征, ..., μₙ = 最高层表征
生成方向: 高层 → 低层，Wₙ 从 μₙ 预测 μₙ₋₁

Layer n 的局部误差: εₙ = μₙ₋₁ - Wₙ(μₙ)     # 对下层的预测偏差
Layer n 的权重更新: ΔWₙ = lr · εₙ · μₙᵀ      # Hebbian: 后突触误差 × 前突触活动
Layer n 的激活更新: μₙ ← μₙ + α · (Wₙᵀ · εₙ - εₙ₊₁)  # 平衡上下两层误差
  # 推导: μₙ 出现在两个误差中:
  #   εₙ = μₙ₋₁ - Wₙ(μₙ)  → ∂Lₙ/∂μₙ = -Wₙᵀ·εₙ （通过 Wₙ）
  #   εₙ₊₁ = μₙ - Wₙ₊₁(μₙ₊₁) → ∂Lₙ₊₁/∂μₙ = εₙ₊₁ （直接出现，无 W 因子）
  # 梯度下降: μₙ ← μₙ - α·(∂Lₙ/∂μₙ + ∂Lₙ₊₁/∂μₙ) = μₙ + α·(Wₙᵀ·εₙ - εₙ₊₁)

边界条件:
  底层 μ₀ = observation，固定不更新（由感受器提供，是外部事实）
  顶层 μₙ 无上层误差: μₙ ← μₙ + α · Wₙᵀ · εₙ  （无 εₙ₊₁ 项）
  若未来引入先验 prior: μₙ ← μₙ + α · (Wₙᵀ · εₙ - λ · (μₙ - prior))
```

对非线性层（Conv, Attention），`Wₙᵀ · εₙ` 替换为对应算子的转置操作或 autograd fallback。

**对抗层学习规则**（adversarial=True 时）：
εₙ 分裂为 εₙ_pos（前 half_pos 维）和 εₙ_neg（后 half_neg 维）：
ΔW⁺ = +lr · outer(εₙ_pos, μₙ)               # Hebbian
ΔW⁻ = -lr · adv_lr_scale · outer(εₙ_neg, μₙ)  # anti-Hebbian
推理阶段两路合作（标准 PC），学习阶段方向相反。

**与 §10.1.1 层级推理的关系**：本节的分层 PC 公式同时用于推理和学习：
- **推理阶段（Phase 2）**：Cell 之间的迭代由 System 协调（§10.1.1），Cell 内部的逐层 μₙ 迭代由 PCLayer 执行
- **学习阶段（Phase 3）**：Cell 内部的逐层 Hebbian 更新 ΔWₙ = lr · εₙ · μₙᵀ 由 PCLayer 执行
- 两者都是局部操作，推理更新 μ，学习更新 W

### 4.4 冻结后的行为（休眠与选择性唤醒）

| 状态 | Jacobi 推理 | 单步 ε+μ | W 学习 | FM 计算 | 侧向抑制 | 可 EXPAND |
|------|:---:|:---:|:---:|:---:|:---:|:---:|
| ACTIVE | Yes | — | Yes | Yes | Yes | Yes |
| FROZEN（休眠） | No | Yes | No | Yes | No | Yes |
| FROZEN（唤醒） | No | Yes | No | Yes | Yes | Yes |
| MARKED | Yes | — | Yes | Yes | Yes | No |
| BUFFERED | Yes | — | No | No | No | No |

**FROZEN 休眠态**（默认）：不参与 Jacobi 迭代和 link exchange，每步仅做一次前向计算 ε + 单步 μ 更新（保持响应性），W 不变。冻结时断开所有 peer link。

**FROZEN 唤醒态**（逐步判定）：当 `ε.norm() < frozen_error_baseline × wake_ratio` 时，该步 μ 对侧向抑制可见，与 ACTIVE cell 通过 receptor 重叠自动竞争（无需 link）。ε 升高则下一步自动回到休眠。`wake_ratio` 在 DevelopmentalGene 中可演化（默认 1.3），可通过 SystemConfig.wake_ratio_override 固定（调试用）。

MARKED = 给恢复机会。BUFFERED = 确认退场。详见 §6.4。

### 4.5 稳态可塑性

每个 PCLayer 维护慢时间尺度缩放因子 `gain`，管理激活函数饱和（参见 devlog/step35-research.md §2.5 突触缩放）：

```
gain: float = 1.0          # 初始值，纳入持久化
τ = developmental.homeo_tau
target = developmental.homeo_target

# 每步更新（监控 predict 输出，确保反馈环闭合）
activity = mean(|predict()|)      # 注意: 监控输出而非 mu
factor = clamp(1 + (target - activity) / τ, 0.9, 1.1)  # 单步变化 ≤ 10%
gain = clamp(gain * factor, 0.01, 10.0)                  # 防缩零/爆炸

# predict 时
prediction = activation_fn(gain * W @ mu)
```

gain 不参与梯度计算，是纯稳态调节。τ >> 学习率时间尺度（约慢 50 倍），不干扰正常 PC 学习。输出饱和时 activity↑ → gain↓ → 输出回到线性区。gain 纳入 checkpoint 持久化。

### 4.6 PI 通信

- 每个 Cell 的 μ 有 `genome.width` 维
- 与邻居通信时只传输 μ 的前 `genome.pi_bandwidth` 维
- 差值部分是 Cell 的"私有表征"
- 对应硬件上不同层级的物理带宽约束

---

## 第五章：层级生长机制

### 5.1 三种生长信号

**EXPAND（横向扩展）**：
- 触发：**收敛后 ε** 的时间方差持续高于阈值（非 μ 方差，排除推理未收敛的混淆）
- 含义：信息太多太杂，一个 Cell 处理不了
- 动作：分裂出同级 peer，分担输入空间
- 阈值：自适应 Z·σ 策略（替代硬编码阈值）：
  - **Warmup 期**：Cell 创建后，当 error_history 积累 ≥ 20 步时开始每步收集最近 20 步的误差方差样本
  - **Warmup 结束条件**（同时满足）：(1) 已收集 ≥ `expand_warmup_min`（默认 50）个方差样本；(2) 最近 10 个方差样本的 CV（std/mean）< 0.2；(3) fallback: 方差均值 < 1e-6 时直接认为趋稳
  - **基线计算**：warmup 结束时，baseline_mean = mean(方差样本)，baseline_std = std(方差样本)
  - **触发判定**：recent_variance > baseline_mean + Z · baseline_std（Z = `expand_z_threshold`，默认 2.0）
  - Warmup 期间不触发 EXPAND；每个 Cell 根据自身误差历史独立建立基线
- 感受器下限保护：分裂前检查 `receptor.length >= 2 * min_receptor_length`，确保分裂后每个子代的感受野仍能承载有意义的特征。`min_receptor_length` 默认自适应：`max(obs_dim // 16, 4)`，可手动覆盖
- **分化压力触发**（补充路径）：当 Cell 满足冻结平台期条件（低方差持续 ≥ freeze_patience 步）但 FM < `freeze_fm_min`（默认 0.01）且误差相对初始基线降幅 < 20% 时，视为"停滞"而非"收敛"。停滞 Cell 不冻结，转而触发 EXPAND（绕过自适应方差阈值）。若因 receptor 太小或 max_cells 已满而无法扩张，则降级冻结。初始基线取 warmup 完成时 error_history 前 10 步的均值

**DEEPEN（纵向加深）**：
- 触发：stagnant cell 无法 EXPAND（receptor 太小）且 depth < max_depth
- 含义：生成模型结构不够表达，需要更深的层级
- 动作：创建 parent cell 观察 child 的 μ[:pi_bandwidth]，形成 PC 层级
- parent 基因组从 child `mutate_numeric` 变异，无 receptor
- 深度限制：`_get_depth(cell) < config.max_depth`，沿 `.parent` 链计数
- 生命周期：child 被回收时自动清理孤儿 parent

**COORDINATE（协调涌现）**：
- 触发：多个 peer Cell 的 μ 出现稳定相关性（详见 §5.5 检测算法）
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

自底向上: 子 Cell 的 μ[:π] 汇报给协调者（作为协调者的 observation）
自顶向下: 协调者的 ε 通过 parent-child Link 传递梯度信号给子 Cell
  （体现在 §10.1.1 的 top_down 项：每推理步持续施加，非仅初始化）
```

**top-down 信号形式**：标准 PC 中，top-down 信号是持续的梯度项（见 §4.3 的 εₙ₊₁ 项，无 W 因子——因为 μₙ 在 εₙ₊₁ 中直接出现），在每个推理步中作用于子 Cell 的 μ 更新。这不同于仅在推理开始时设置初始 μ 的方案——持续 top-down 是标准 PC 的核心特征。

### 5.4 分辨率提升

```
初始: 种子 Cell 看 downsample(input, factor=N)
扩展后: 每个 Cell 看更小但更精细的区域
最终: 每个 Cell 看原始分辨率的一小块

规律: 每个 Cell 看到的数据量大致恒定，
     集体覆盖的空间分辨率随扩展提升
```

### 5.5 COORDINATE 检测算法

协调者涌现是系统从扁平结构长出层级的唯一途径，定义清晰的检测算法：

**检测频率**：每 `coordinate_check_interval`（默认 50）步执行一次。

**检测范围**：只检查无 parent 的 peer 群（已有协调者的不重复创建）。

**相关性度量**：使用 μ 的滑动窗口余弦相似度均值：
```
对 peer 群 G 中每对 (i, j):
  sim_ij = mean([cosine(μ_i^t, μ_j^t) for t in recent_window])
群相关性 = mean([sim_ij for all pairs (i,j) in G])
```

**稳定性判定**：群相关性在最近 K 次检测中持续高于阈值 τ_coord：
```
触发条件: correlation > τ_coord 持续 K 次检测
τ_coord: 自适应，warmup 期统计基线 + Z·σ（同 EXPAND 阈值策略）
K: 默认 3（即 150 步的稳定期）
```

**分组算法**：对满足条件的 peer 群，使用贪心聚类：
```
1. 计算两两相似度矩阵
2. 找出相似度 > τ_coord 的连通分量
3. 每个连通分量（≥ 3 个 Cell）产生一个协调者
4. 连通分量 < 3 个 Cell 的不创建协调者
```

**协调者初始化**：
```
coordinator.genome.width = median([c.genome.width for c in group])
coordinator.genome.layers = [LayerGene("linear",
    coordinator.genome.width,                     # in_features = μ 维度（W 从 μ 生成预测）
    sum(c.genome.pi_bandwidth for c in group),   # out_features = observation 维度
    "tanh")]
coordinator.receptor = None  # 协调者无感受器，输入来自子 Cell
```

### 5.6 EXPAND 决策与感受器分配

**EXPAND 决策（自由能评估）**：
```
# 替代单纯误差方差阈值
expected_gain = current_error_variance * developmental.expand_gain_estimate
expected_cost = developmental.complexity_alpha * log(estimated_new_params)
触发条件: expected_gain > expected_cost 且 len(cells) + n_children <= max_cells
```

**定向生长（GNG 式）**：分裂点按误差空间分布引导，而非固定中点二分：
```
error_profile = [mean_error_at(pos) for pos in receptor.range]
weights = softmax(error_profile)
split_point = weighted_sum(positions, weights)  # 误差密集区域获得更多 Cell
```

**过度生产**：
```
n_children = max(1, round(developmental.expand_aggression * 3))  # 1-6
n_children = min(n_children, max_cells - len(cells))
```

**感受器分配算法 `allocate_receptors`**：
```
# 按误差累积分布切割为 n_children+1 份（母体 + N 子代）
cumulative = cumsum(error_profile) / sum(error_profile)
boundaries = [searchsorted(cumulative, i/(n_children+1)) for i in 1..n_children]

# 子代感受野有小幅重叠（overlap_margin），自然形成竞争区
overlap_margin = max(1, length // (n_children * 4))

# 母体保留第一个区间，子代各取一个区间 ± overlap_margin
```

子代间允许小幅重叠以形成竞争区（§6.3）。母体 + 所有子代的并集 ≥ 原母体感受野。

**退化行为**：n_children=1, overlap=0 时等价于现有均匀二分。

**约束**：stride ≥ 1，length=1 时不再 EXPAND，感受器下限保护（§5.1）。

### 5.7 DEEPEN 分裂的数据流方向

DEEPEN 分裂产出的 child 是母体之上的更高层抽象——child 以母体的 μ 作为 observation：
```
PC 层级关系:
  child（更高层、更抽象） → 预测 → mother（更低层、更具体）

数据流: observation → [母体推理→μ_mother] → [child 以 μ_mother 为 observation→μ_child]
child.observation = μ_mother[:mother.pi_bandwidth]
child.W: μ_child → 预测 μ_mother[:pi_bandwidth]  # 生成方向: 高→低
child.ε = μ_mother[:pi_bandwidth] - child.W(μ_child)
```

**命名说明**：此处 "child" 是代码中的命名（由母体分裂产生），不是 PC 层级中的"下级"。在 PC 层级意义上，child 实际是母体的上层。母体分裂后成为 `child.children[0]`，child 成为 `mother.parent`。

与 COORDINATE 的区别：
- DEEPEN：单个母体纵向加深，child 是母体表征空间的上层抽象
- COORDINATE：多个 peer 横向汇聚，parent 是群体活动模式的抽象
- 两者的 PC 数据流方向一致（高层 μ 预测低层 μ），但触发条件和规模不同
- DEEPEN 的 child 只有一个 children（母体）；COORDINATE 的 parent 有多个 children

### 5.8 生长约束

- FM 余额必须充足才能分裂
- 总节点数可选设上限
- 同级 peer ≥ 3 才考虑涌现协调者
- 淘汰机制回收 FM 持续为负的 Cell

---

## 第六章：评分与竞争系统

### 6.1 自由能 FM

FM 基于自由能原理重新定义——结构决策同时考虑准确度和模型复杂度（MDL/奥卡姆剃刀）：

```
raw_fm = (accuracy_gain - complexity_cost) / inference_steps

accuracy_gain = mean(ε_history[前半]) - mean(ε_history[后半])
complexity_cost = α * log(param_count)    # MDL 描述长度近似
α = developmental.complexity_alpha

新生 Cell（error_history < 4）: FM = 0，warmup 期不参与竞争排名
```

**与旧 FM 的区别**：旧公式 `delta / (param_count * inference_steps)` 将 param_count 视为线性运行成本。新公式将 param_count 以 log 形式移入复杂度惩罚项——更符合 MDL 理论（模型复杂度的信息论代价是对数量级的）。α=0 时退化为 `accuracy_gain / inference_steps`。

raw_fm 用于所有生命周期决策（FREEZE/MARKED/RECYCLE）。竞争区排名（§6.3）仅加速淘汰，不修改 raw_fm 数值。

### 6.2 三维评价

| 维度 | 度量 | 用途 |
|------|------|------|
| FM（功能贡献）| 预测误差下降量 / 能量 | 资源分配、分裂权限 |
| SI（结构健全度）| 冗余覆盖率 × 推理稳定性 | 淘汰决策 |
| AP（适应潜力）| 新数据上的误差下降速率 | 环境漂移时的保留决策 |

**SI 计算**：
```
SI = coverage × stability

coverage = overlap_pixels_with_any_peer / receptor.length
  # 该 Cell 感受野被其他 peer 覆盖的比例，高覆盖 = 可安全淘汰
  # 无 peer 时 coverage = 0（不可淘汰）

stability = 1 / (1 + mean(mu_change_history[-20:]))
  # mu_change = ||mu_after - mu_before||，在每步推理结束后记录
  # 稳定 Cell 的 mu 变化小 → stability 接近 1
```

**AP 计算**：
```
AP = -slope(error_history[-window:])
  # 最近 window 步误差的线性回归斜率取负
  # 正值 = 误差在下降 = 高适应潜力
  # window 默认 20
  # 注：当前复用训练误差历史，未来可引入 hold-out 样本评估泛化 AP
```

### 6.3 竞争区与竞争场景

**竞争区定义**：感受野重叠度超过阈值的 Cell 构成竞争群组：
```
def find_competition_group(cell, all_cells, overlap_threshold=0.3):
    return [c for c in all_cells if c is not cell
            and receptor_overlap(cell, c) > overlap_threshold]
```

过度生产（§5.6）的子代感受野与母体/兄弟有重叠 → 自然形成竞争区 → FM 竞争 → 修剪。竞争区同时作为侧向抑制（§10.1.2）的作用域。

**竞争场景**：
- **竞争区内排名**：raw_fm 排名最末且 < 0 的 Cell 加速淘汰（_negative_fm_steps 额外 +1）
- **算子竞争**：分裂变异出不同结构，FM 自然选出最适合的算子
- **冻结者 vs 挑战者**：容量压力时最久未唤醒的冻结者优先回收，为新挑战者腾出空间

### 6.4 淘汰与回收

**状态转移**：
```
ACTIVE  → FROZEN    : fm >= freeze_fm_min + 误差平台期持续 freeze_patience 步（或 fm < freeze_fm_min 但误差降幅 ≥ 20%）
ACTIVE  → EXPAND    : 误差平台期 + fm < freeze_fm_min + 误差降幅 < 20%（分化压力）
ACTIVE  → MARKED    : raw_fm < recycle_fm_threshold 持续 recycle_patience 步
FROZEN  → MARKED    : 容量压力回收（len(cells) > max_cells × 0.8 时，按 _last_awake_step 升序标记）
MARKED  → ACTIVE    : raw_fm 恢复 > 0（取消标记，_negative_fm_steps 清零）
MARKED  → BUFFERED  : 标记后 recycle_buffer_steps 步仍未恢复
BUFFERED → RECYCLED : 缓冲期结束
```

**冻结时操作**：冻结时断开所有 peer link（休眠 cell 不需要连接），唤醒时通过 receptor 重叠自动参与侧向抑制竞争（无需重建 link）。

**容量压力回收**（替代旧漂移检测）：FROZEN cell 休眠时不消耗推理算力，仅占内存。只在 cells 数量超过 max_cells × 80% 时，按 `_last_awake_step` 升序（最久未唤醒）标记为 MARKED。资源不紧张时永不丢弃冻结知识——"持续演化永不重置"。

**竞争加速**：竞争区（§6.3）内排名最末且 raw_fm < 0 的 Cell，`_negative_fm_steps` 额外 +1，加速进入 MARKED。

**SI/AP 保护**（仅 ACTIVE → MARKED 判定时生效）：
```
FM ≤ 0 但 SI > si_threshold（默认 0.3）    → 保护，不标记
FM ≤ 0 但 AP > ap_threshold（默认 0.01）   → 保护，不标记
```

**RECYCLED 回收操作**：
1. 解除 link_endpoints 中相关 Link 引用
2. 子 Cell 重新挂载为无 parent 状态
3. 冻结过的 genome 归档到算子库（预留）
4. 从 cells 集合中移除

---

## 第七章：元学习系统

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
更新: Δmeta_W = +meta_lr · 元预测误差 · signalsᵀ   # 正号，与 §4.1 PC 约定一致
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

## 第八章：通用输入接口与数据适应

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

    @property
    def output_dim(self) -> int:
        return self.length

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

## 第九章：连接与通信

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
Step 1 — 双向发送公开部分:
  A 发送 μ_a_pub = μ_a[:bandwidth]
  B 发送 μ_b_pub = μ_b[:bandwidth]

Step 2 — 双向预测:
  A 预测 B: pred_ab = W_ab(μ_a_pub)
  B 预测 A: pred_ba = W_ba(μ_b_pub)

Step 3 — 双向误差:
  ε_ab = μ_b_pub - pred_ab    # A 对 B 的预测误差（A 未知的 B 的信息）
  ε_ba = μ_a_pub - pred_ba    # B 对 A 的预测误差（B 未知的 A 的信息）

Step 4 — 双向融合（仅修改公开维度）:
  bw = link.genome.bandwidth
  μ_a[:bw] += coupling · ε_ba  # A 的公开部分用 B 对 A 的预测误差修正
  μ_b[:bw] += coupling · ε_ab  # B 的公开部分用 A 对 B 的预测误差修正
  # 注: ε_ba 维度 = bw = μ[:bw] 维度，严格对齐
  # μ 的私有部分 μ[bw:] 不受 Link 影响
```

通信量自适应：环境稳定 → 互相预测准确 → ε 小 → 几乎不传；环境突变 → ε 大 → 大量交换。

**推理与学习的分离**：

Link 的操作在 System.step() 中分两阶段调用：
- **Phase 2C（推理）**：`exchange(mu_a, mu_b)` — 双向预测 + 误差修正 μ，不更新 W_ab/W_ba 权重
- **Phase 3（学习）**：`learn(mu_a, mu_b, lr)` — 仅更新 W_ab/W_ba 权重（Hebbian），不修改 μ

```
learn(mu_a, mu_b, lr):
    pred_ab = W_ab(mu_a)
    pred_ba = W_ba(mu_b)
    eps_ab = mu_b - pred_ab
    eps_ba = mu_a - pred_ba
    ΔW_ab = lr · eps_ab · mu_aᵀ
    ΔW_ba = lr · eps_ba · mu_bᵀ
```

### 9.3 连接生命周期

- **诞生**：分裂时自动建立；协调者涌现时建立
- **淘汰**：fm_balance < 0 持续 N 步 + 双向零流量 → 进入确认期（2N 步） → 确认期内未恢复才断开。连接稳定性偏好：断开的确认期 = 2× 建立后的 warmup 期（对应 principles §7 "物理连接具有强稳定性偏好"）
- **新建**：协调者发现两个无连接 Cell 的 μ 相关性高 → 建立直连

### 9.4 拓扑涌现

不预设拓扑。连接完全由数据驱动：
- 分裂建立近邻连接
- 相关性高的远距离 Cell 可建立长程连接
- 图像数据上可能涌现类似 2D 网格的拓扑——但这是结果，不是假定

### 9.5 带宽约束

Link 创建时，`link.genome.bandwidth` 初始化为：
- 同级 peer：`min(A.pi_bandwidth, B.pi_bandwidth)`
- parent-child：`min(parent.pi_bandwidth, child.pi_bandwidth)`
- 长程连接：`min(A.pi_bandwidth, B.pi_bandwidth) // 2`（长距离成本高）

**不变式**：`link.genome.bandwidth <= min(A.pi_bandwidth, B.pi_bandwidth)` 始终成立。Link bandwidth 可通过变异演化，但 clamp 到不超过两端 Cell 的 pi_bandwidth（确保不读入私有维度）。当端点 Cell 的 pi_bandwidth 因演化缩小时，Link bandwidth 同步 clamp。

连接成本计入 FM：`link_fm = (benefit_a + benefit_b) / link_energy`

---

## 第十章：系统运行循环

### 10.1 单步五阶段

```
Phase 1+2(FROZEN): 休眠处理 — FROZEN cell 感受 + dormant_step（ε 计算 + 单步 μ 更新）
Phase 1+2(ACTIVE): 层级推理（同步迭代）— 仅 ACTIVE cell 参与 Jacobi/Autonomous
Phase 2.5: 侧向抑制 — ACTIVE cell + 唤醒的 FROZEN cell 共同参与竞争
Phase 3: 学习 — 仅 ACTIVE Cell/Link 局部更新
Phase 4: 元学习 — 每 M 步调整 genome（可选）
Phase 5: 结构决策 — 生长/冻结/淘汰
```

### 10.1.1 Phase 2 层级推理的详细说明

系统支持两种推理模式，通过 `config.inference_mode` 切换：

**模式 A: Jacobi（默认，确定性）**

与 Rao & Ballard 一致：所有层级同步迭代推理，μ_old 快照保证顺序无关。

```
for t in range(max_inference_steps):
    # 快照所有 Cell 的最高层 μ（Jacobi 语义）
    μ_old = {cell: cell.mu.clone() for cell in all_cells}
    # 注: Jacobi 快照仅覆盖 Cell 对外可见的最高层 μ。
    # 内部 PCLayer 中间层 μ 不快照——对其他 Cell 不可见，不影响顺序无关性。

    # --- Phase A: 设置 observation + 计算所有 ε ---
    for cell in all_cells:
        if cell.receptor is not None:  # 叶子 Cell
            cell._observation = cell.receptor.extract(obs)
        elif cell.children:  # 协调者 Cell
            cell._observation = concat([μ_old[c][:π] for c in cell.children])
        cell.compute_all_epsilons()  # 内部 PCLayer 逐层计算 εₙ

    # --- Phase B: 更新所有 μ ---
    for cell in all_cells:
        top_down = None
        if cell.parent:
            parent = cell.parent
            bw = cell.genome.pi_bandwidth
            offset_i = parent.child_offset(cell)
            top_down = zeros(cell.genome.width)
            top_down[:bw] = parent.epsilon[offset_i : offset_i + bw]
        cell.mu = μ_old[cell]  # 恢复为快照值
        cell.update_all_mus(top_down=top_down)  # 内部 PCLayer 逐层更新 μₙ

    # --- Phase C: 同级 peer Link 交换（读 μ_old，顺序无关）---
    for link, cell_a, cell_b in link_endpoints:
        bw = link.genome.bandwidth
        mu_a_new, mu_b_new = link.exchange(μ_old[cell_a], μ_old[cell_b])
        cell_a.mu[:bw] = mu_a_new[:bw]
        cell_b.mu[:bw] = mu_b_new[:bw]

    # 收敛判定
    max_change = max(||cell.mu - μ_old[cell]|| for cell in all_cells)
    if max_change < convergence_threshold:
        break
```

**模式 B: Autonomous（异步，硬件友好）**

每个 Cell 独立运行完整推理循环（`cell.infer()`），无全局同步屏障。面向可重构芯片场景——每个 Cell 是独立处理单元，Link 是点对点通信。

```
# 每个 Cell 独立推理
for cell in all_cells:
    if cell.receptor is not None:  # 叶子 Cell
        cell.infer(obs, steps=cell.genome.inference_steps)
    elif cell.children:  # 协调者 Cell
        child_obs = concat([c.public_mu() for c in cell.children])
        cell.infer(observation=child_obs, steps=cell.genome.inference_steps)

# 推理后一次 peer 交换（用当前 μ，非快照）
for link, cell_a, cell_b in link_endpoints:
    bw = link.genome.bandwidth
    mu_a_new, mu_b_new = link.exchange(cell_a.mu, cell_b.mu)
    cell_a.mu[:bw] = mu_a_new[:bw]
    cell_b.mu[:bw] = mu_b_new[:bw]
```

**Cell 单步原语**：Cell 提供两个单步原语供 Jacobi 模式调用：
- `compute_all_epsilons()` — 内部 PCLayer 逐层计算 εₙ = μₙ₋₁ - Wₙ(μₙ)
- `update_all_mus(top_down)` — 内部 PCLayer 逐层更新 μₙ ← μₙ + α·(Wₙᵀ·εₙ - εₙ₊₁)

Autonomous 模式使用 `cell.infer()` 完整循环（内部调用同一对原语）。两种模式共享相同的 PCLayer 逐层计算逻辑。

**对比实验价值**：同一数据、同一 SEED_GENOME，切换 `inference_mode` 即可对比收敛速度和精度。若结果接近 → 验证异步迭代收敛，为后续芯片设计提供数据支撑。

**per-Cell 推理步数**：Jacobi 模式全局循环上限为 `config.max_inference_steps`（默认 50）。每个 Cell 在前 `cell.genome.inference_steps` 步参与 μ 更新，之后标记为已收敛（μ 不再变化，但 ε 仍计算以供 parent 使用）。`genome.inference_steps` 进入 FM 能量公式（§6.1），演化压力驱动其最小化。

**child_offset 操作定义**：`parent.child_offset(cell_i) = sum(children[j].pi_bandwidth for j < i)`，即 cell_i 在 parent.observation 拼接向量中的起始偏移。

这是标准 PC 的同步推理方案——信息同时自底向上和自顶向下流动，在全局收敛时所有层级的 μ 和 ε 同时稳定。

### 10.1.2 侧向抑制（推理后处理）

Jacobi 推理收敛后，对竞争区（感受野重叠的 Cell 集合，§6.3）内的 Cell 执行除法归一化：

```
def apply_lateral_inhibition(competition_group):
    if len(competition_group) <= 1:
        return
    activities = [norm(cell.mu) for cell in competition_group]
    total = sum(activities) + 1e-8
    for cell, act in zip(competition_group, activities):
        suppression = act / total
        s = cell.genome.developmental.lateral_inhibition_strength
        scale = max(0.3, (1 - s) + s * suppression)  # 下限防过度压缩
        cell.mu *= scale
```

**设计要点**：在推理循环**之后**执行，不干扰 PC 迭代收敛。只缩放 mu 幅度，保持方向。s=0 时无影响（退化为现有行为）。驱动同层 Cell 自动分化出不同表征——活跃的保持，不活跃的被抑制（参见皮层柱自组织，devlog/step35-research.md §2.3）。

### 10.2 并行性

可并行：同级 Cell 推理（同一推理步内）、同级 Link 交换、所有 Cell/Link 学习
必须串行：推理步之间（t 到 t+1）、结构决策（需全局 FM）

### 10.3 计算复杂度

```
每步: O(N × S × P + E × D)
N=Cell数, S=推理步数, P=W参数量, E=Link数, D=μ维度
vs 旧架构 O(N × P): 新增 ×S 推理迭代开销
FM 把 inference_steps 纳入能量 → 演化压力驱动 S 最小化
```

---

## 第十一章：算子库与知识传承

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

## 第十二章：配置与可演化参数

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
    min_pi_bandwidth: int = 2
    max_pi_bandwidth: int = 256
    recycle_patience: int = 100
    coordinate_check_interval: int = 50
    library_max_size: int = 500
    available_operators: list[str] = ["linear", "conv1d", "conv2d", "attention"]

    # === 推理控制 ===
    inference_mode: str = "jacobi"          # "jacobi" | "autonomous"（见 §10.1.1）
    max_inference_steps: int = 50           # 全局推理步数上限（jacobi 模式）
    convergence_threshold: float = 1e-3     # 收敛判定阈值

    # === EXPAND 自适应阈值（见 §5.1）===
    expand_warmup_min: int = 50             # warmup 最少方差样本数
    expand_z_threshold: float = 2.0         # Z 值（越大越保守）
    min_receptor_length: int = 0            # 感受器下限（0=自适应: max(obs_dim//16, 4)）

    # === 淘汰阈值（见 §6.4）===
    si_threshold: float = 0.3              # SI 保护阈值
    ap_threshold: float = 0.01             # AP 保护阈值

    # === 设备 ===
    device: str = "auto"                   # "auto" | "cuda" | "cpu"
```

### 12.3 参数演化路径

```
路径 A: 分裂变异（始终启用）
路径 B: 元学习调整（meta_enabled=True 时）
路径 C: 冻结锁定（冻结时）
```

所有参数经 PARAM_CONSTRAINTS 验证合法性。PARAM_CONSTRAINTS 包含（部分）：
```python
PARAM_CONSTRAINTS = {
    "lr": {"min": 1e-6, "max": 1.0},
    "inference_steps": {"min": 1, "max": 50},
    "inference_alpha": {"min": 1e-4, "max": 1.0},
    "pi_bandwidth": {"min": 2, "max": 256},
    "adv_lr_scale": {"min": 0.01, "max": 1.0},
    # ... 其他参数
}
```

### 12.4 持久化

保存完整系统状态：所有 Cell（genome + W + μ + 状态）、拓扑关系、Link 状态、算子库、全局步数。恢复后从断点继续演化。

---

## 附录 A：与 principles.md 的映射

| 原则 | 本设计的对应 | 状态 |
|------|------------|------|
| **第一章 本体论** | | |
| 本体发生（道生一） | 种子 Cell 开始，分裂演化 | 直接映射 |
| 身份即过程 | Cell 的 genome/W/μ 持续变化 | 直接映射 |
| 系统与环境 | ObservationFrame 统一环境接口，适配器在边界 | 直接映射 |
| 路径依赖 | 种子随机初始化+初始数据不可逆影响演化轨迹 | 直接映射 |
| **第二章 生成论** | | |
| 初始状态（种子） | 单 Cell + SeedGenome，最小功能单元 | 直接映射 |
| 结构分裂 | EXPAND/DEEPEN/COORDINATE 三信号 | 直接映射 |
| 三元演化律 | 不强制涌现，但竞争机制允许对立子代自然出现 | 留白观察 |
| 治理自相似性 | 每层 Cell 相同的 predict→compare→adapt | 直接映射 |
| 持续演化律 | 完整持久化，永不归零 | 直接映射 |
| 遗忘即代谢 | 容量压力回收：最久未唤醒优先回收，知识归档 | 直接映射 |
| 规则可演化性 | 元学习调整学习规则参数，基因组变异改变结构 | 直接映射 |
| 有限性与终结 | Cell 可终结，知识通过算子库传递给后继者 | 直接映射 |
| **第三章 认识论** | | |
| 预测编码 | 标准 PC 作为核心学习机制 | 直接映射 |
| 学习机制开放性 | 算子注册表允许不同结构共存竞争 | 直接映射 |
| 误差即信号 | 预测误差三重角色（学习/生长/路由） | 直接映射 |
| 不确定性原则 | 冻结/分裂判定区分认知不确定性 vs 环境随机性 | 近似实现 |
| 学习即压缩 | FM 分母含能量，驱动更精简结构；冻结=高效压缩 | 直接映射 |
| **第四章 代谢论** | | |
| 参数固化 | FROZEN 状态 = W 不变，休眠旁听 + 选择性唤醒（§4.4） | 直接映射 |
| 可塑性连续谱 | 初期沿用二值（ACTIVE/FROZEN），未来引入 plasticity ∈ [0,1] | 待补充 |
| 回收原则 | 三维评价（FM+SI+AP）决定回收，渐进确认期 | 直接映射 |
| 临界性原则 | FM 竞争平衡有序（冻结）与混沌（变异），元学习调节 | 间接映射 |
| **第五章 价值论** | | |
| 多维评价 | FM + SI + AP | 直接映射 |
| 能量守恒 | Energy 公式约束每个计算的代价 | 直接映射 |
| **第六章 治理论** | | |
| 多层治理 | 层级 Cell 结构，每层自治 | 直接映射 |
| 饥荒协议 | 设计留白，沿用 v4.1 §18 | 待实现 |
| **第七章 拓扑论** | | |
| 存在即连接 | Link 机制，无全局 ID，纯信号感知 | 直接映射 |
| 连接稳定性偏好 | Link 断开确认期 = 2× 建立 warmup（不对称保护） | 直接映射 |
| 带宽即先验 | pi_bandwidth 约束通信 | 直接映射 |
| 涌现条件与代价 | COORDINATE 需 ≥3 peer + 稳定相关性 + FM 成本 | 直接映射 |
| 降级方案原则 | 预设算子作为涌现失败时的 fallback 基因 | 直接映射 |
| **第八章 观测者准则** | | |
| 观测者即园丁 | 适配器选择数据，不直接操纵结构 | 直接映射 |
