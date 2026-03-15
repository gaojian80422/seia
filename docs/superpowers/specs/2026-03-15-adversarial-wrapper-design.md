# 对抗双路径结构修饰符 — 设计规格

## 背景

### 实验结论

通过 4 组对照实验（MNIST/FashionMNIST × BP/PC，含 Transformer 扩展），验证了一个确定性结论：

**双路径对抗架构（W⁺ 梯度下降 + W⁻ 梯度上升 + spectral norm）增强鲁棒性，这是架构层面的效果，与算子类型和训练方式无关。**

- 参数量等量对比，对抗版本在 FGSM/PGD 攻击、高斯噪声、随机遮挡下均更稳定
- 纯预测编码版本（完全无 BP）同样有效，说明对抗机制与优化算法解耦
- Transformer 扩展同样有效，说明对抗机制与算子类型解耦

### 设计目标

将此实验结论吸收到 SEIA v2 架构中，作为一种**可演化的结构修饰符**——不是默认启用，而是通过分裂变异涌现，由 FM 竞争自然选择。

### 设计原则

- **正交性**：对抗是架构模式，不是算子类型，应与算子正交
- **种子最小化**：种子不启用对抗，对抗通过变异涌现
- **参数量守恒**：对抗层与非对抗层参数量相同，FM 竞争公平
- **PC 兼容**：推理阶段合作（标准 PC），学习阶段对抗（W⁻ anti-Hebbian）
- **哲学映射**：对抗双路径是 principles "一生二"的自然体现——W⁺/W⁻ 为对立的"二"，拼接合并为"三"（中道），整体作为新的"一"对外呈现

---

## 数据结构

### LayerGene 扩展

```
LayerGene {
    operator: str                          # "linear" | "conv1d" | ... (不变)
    out_features: int                      # (不变)
    activation: str = "tanh"               # (不变)
    in_features: Optional[int] = None      # (不变，自动推断)
    params: dict = {}                      # (不变)

    # 新增：对抗结构修饰符
    adversarial: bool = False              # 是否启用对抗双路径
    adv_lr_scale: float = 0.1              # W⁻ 学习率 = lr × adv_lr_scale
}
```

- `adversarial` 默认 False，种子不启用
- `adv_lr_scale` 可演化，范围 [0.01, 1.0]，加入 PARAM_CONSTRAINTS

### AdversarialWrapper

```python
class AdversarialWrapper(nn.Module):
    """
    包装任意算子，拆分为 W⁺ (Hebbian) + W⁻ (anti-Hebbian + spectral norm)。

    对抗是架构层面的结构模式，与底层算子类型正交。
    任何注册算子均可被此 wrapper 包装。

    本设计拟增入 spec §3.1 LayerGene.adversarial
    """

    def __init__(self, base_pos: nn.Module, base_neg: nn.Module,
                 adv_lr_scale: float = 0.1):
        super().__init__()
        self.W_pos = base_pos                        # 正向路径: Hebbian
        self.W_neg = spectral_norm(base_neg)         # 负向路径: anti-Hebbian + 谱归一化
        self.adv_lr_scale = adv_lr_scale             # 存储在 wrapper 内，PCLayer 无需引用 gene
        self.is_adversarial = True
        # 显式记录每条路径的输出维度，避免隐含假设
        self.half_pos = base_pos.out_features        # W⁺ 输出维度
        self.half_neg = base_neg.out_features        # W⁻ 输出维度（奇数时与 half_pos 差 1）

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        return torch.cat([h_pos, h_neg], dim=-1)
        # 输出维度 = half_pos + half_neg = LayerGene.out_features
        # 下游层的 in_features 自动匹配

    def learn(self, epsilon: torch.Tensor, mu: torch.Tensor, lr: float):
        """
        对抗学习: W⁺ Hebbian + W⁻ anti-Hebbian。

        epsilon 和 mu 均为 1D 张量（与现有 PCLayer 一致，无 batch 维度）。
        epsilon 自然分裂为两部分，分别对应 W⁺ 和 W⁻ 的预测误差。

        本设计拟增入 spec §4.3 对抗层学习规则
        """
        eps_pos = epsilon[:self.half_pos]     # W⁺ 预测的误差
        eps_neg = epsilon[self.half_pos:]     # W⁻ 预测的误差

        with torch.no_grad():
            # W⁺: 标准 Hebbian (ΔW = +lr · ε · μᵀ)
            self.W_pos.weight.data += lr * torch.outer(eps_pos, mu)

            # W⁻: anti-Hebbian (ΔW = -adv_lr · ε · μᵀ)
            adv_lr = lr * self.adv_lr_scale
            dW_neg = torch.outer(eps_neg, mu)
            if hasattr(self.W_neg, 'weight_orig'):
                # spectral_norm 下真实权重存在 weight_orig 中
                self.W_neg.weight_orig.data -= adv_lr * dW_neg
            else:
                self.W_neg.weight.data -= adv_lr * dW_neg
```

**参数量守恒**：

```
非对抗: Linear(in, out)           → params = in × out + out(bias)
对抗:   Linear(in, half) × 2      → params = in × out + out(bias)  (相同)
其中 half = out // 2, other = out - half
```

**维度说明**：`half_pos` 和 `half_neg` 显式存储，在 `out_features` 为奇数时
`half_pos = out_features // 2`，`half_neg = out_features - half_pos`，拼接后仍等于 `out_features`。

---

## 构建流程

### build_generative_model 变更

现有 `build_generative_model` 返回 `list[PCLayer]`（非 `nn.Sequential`），变更后保持一致：

```python
def build_generative_model(genome: Genome, obs_dim: int) -> list[PCLayer]:
    # ... 维度推断逻辑不变（操作副本，不修改传入 genome）...

    for gene in genes:
        if gene.adversarial:
            half = gene.out_features // 2
            other = gene.out_features - half  # 处理奇数 out_features
            entry = OPERATOR_REGISTRY[gene.operator]
            pos = entry.build(in_features=gene.in_features,
                              out_features=half, **gene.params)
            neg = entry.build(in_features=gene.in_features,
                              out_features=other, **gene.params)
            W = AdversarialWrapper(pos, neg, adv_lr_scale=gene.adv_lr_scale)
        else:
            entry = OPERATOR_REGISTRY[gene.operator]
            W = entry.build(in_features=gene.in_features,
                            out_features=gene.out_features, **gene.params)

        activation_fn = None
        if gene.activation != "none" and gene.activation in activation_map:
            activation_fn = activation_map[gene.activation]()

        pc_layers.append(PCLayer(
            W=W,
            activation_fn=activation_fn,
            in_features=gene.in_features,
            out_features=gene.out_features,  # 对外维度不变
            operator_name=gene.operator,
        ))
    return pc_layers
```

**维度链推断规则不变**：对抗层的 `out_features` 仍等于 LayerGene 声明值（两半拼接），下游层的 `in_features` 自动匹配。

**activation 位置说明**：activation 应用在 AdversarialWrapper 的拼接输出之后（由 PCLayer 管理，与非对抗层一致）。对逐元素 activation（tanh/relu/gelu），`act(cat[a, b]) = cat[act(a), act(b)]`，因此在拼接前后应用等价。当前设计选择拼接后统一应用，与 PCLayer 现有逻辑一致。

---

## PC 推理与学习规则

### 推理阶段（合作）

两路共同最小化预测误差，与标准 PC 一致：

```
prediction = [W⁺(μₙ); W⁻(μₙ)]         # 拼接输出
εₙ = μₙ₋₁ - prediction                  # 标准 PC 误差

推理梯度:
μₙ ← μₙ + α · [W⁺ᵀ · εₙ_pos + W⁻ᵀ · εₙ_neg]
```

推理时不区分 W⁺/W⁻，等价于标准 Wₙᵀ · εₙ（W 内部拆成了两块而已）。

**推理梯度策略**：AdversarialWrapper 是标准 `nn.Module`，其 `forward` 可微分。PCLayer 的 `inference_grad` 方法对 `operator_name` 不在 OPERATOR_REGISTRY 中或有 `activation_fn` 的情况使用 autograd fallback（spec §4.2b）。对抗层始终走 autograd fallback 路径——因为 `self.W` 是 AdversarialWrapper 而非注册算子的直接实例，`inference_grad` 中 `self.operator_name in OPERATOR_REGISTRY` 仍为 True，但 `entry.inference_grad(self.W, ...)` 接收的 W 不是原始算子。

因此需要调整 `inference_grad` 的分流逻辑：

```python
def inference_grad(self, epsilon_above=None):
    # 对抗层或有 activation 时 → autograd fallback
    if (self.activation_fn is not None
            or getattr(self.W, 'is_adversarial', False)):
        # autograd fallback — spec §4.2b
        mu_req = self.mu.detach().requires_grad_(True)
        pred = self.W(mu_req)
        if self.activation_fn is not None:
            pred = self.activation_fn(pred)
        L = 0.5 * ((self._mu_below - pred) ** 2).sum()
        grad = torch.autograd.grad(L, mu_req)[0]
        bottom_up = -grad
    elif self.operator_name in OPERATOR_REGISTRY:
        # 解析梯度 — spec §4.2a
        entry = OPERATOR_REGISTRY[self.operator_name]
        bottom_up = entry.inference_grad(self.W, self.mu, self.epsilon)
    else:
        # 通用 autograd fallback
        # ... 同上 ...

    if epsilon_above is None:
        return bottom_up
    return bottom_up - epsilon_above
```

### 学习阶段（对抗）

εₙ 自然分裂为 W⁺ 和 W⁻ 对应的两部分：

```
εₙ_pos = εₙ[:half_pos]                  # W⁺ 预测的误差
εₙ_neg = εₙ[half_pos:]                  # W⁻ 预测的误差

ΔW⁺ = +lr · outer(εₙ_pos, μₙ)          # Hebbian: 减小误差
ΔW⁻ = -lr · adv_lr_scale · outer(εₙ_neg, μₙ)  # anti-Hebbian: 增大误差
```

### PCLayer 适配

PCLayer 的 learn 方法通过检查 `is_adversarial` 属性分流。
`adv_lr_scale` 存储在 AdversarialWrapper 内部，PCLayer 无需持有 gene 引用：

```python
def learn(self, lr: float):
    """Hebbian 权重更新 — spec §4.3"""
    if getattr(self.W, 'is_adversarial', False):
        # 对抗层: 委托给 wrapper 处理 W⁺ Hebbian / W⁻ anti-Hebbian
        self.W.learn(self.epsilon, self.mu, lr)
    elif isinstance(self.W, nn.Linear):
        with torch.no_grad():
            self.W.weight.data += lr * torch.outer(self.epsilon, self.mu)
    # 非 Linear 算子后续通过 OPERATOR_REGISTRY 扩展学习方法
```

### 冻结行为

与标准 Cell 一致：
- ACTIVE: 推理（两路合作）✓ + 学习（W⁺ Hebbian / W⁻ anti-Hebbian）✓
- FROZEN: 推理（两路合作）✓ + 学习 ✗

---

## 变异机制

### 新增结构变异类型

在现有结构变异列表中新增 `toggle_adversarial`：

```
结构变异（以 structure_mutation_prob 概率发生）:
  - 替换算子 (replace)
  - 增加层 (add)
  - 删除层 (remove)
  - toggle_adversarial（新增）: 随机选一层，翻转 adversarial 标志
```

**toggle_adversarial 行为**:

```
False → True:
  - 将 W 按输出维度（out_features / out_channels）拆分:
    W⁺ = W 的前半部分, W⁻ = W 的后半部分
  - W⁻ 加 spectral norm
  - adv_lr_scale 初始化为 0.1 + 变异噪声
  - 拆分维度规则:
    Linear: weight 形状 (out, in) → 按 dim=0 拆分
    Conv: weight 形状 (out_ch, in_ch, ...) → 按 dim=0 拆分
    其他算子: 统一按输出维度拆分

True → False:
  - 从 W⁻ 获取原始权重: 使用 weight_orig（spectral_norm 下的真实权重）
  - 拼接: W = cat[W⁺.weight, W⁻.weight_orig], 沿输出维度 dim=0
  - 移除 spectral norm
  - adv_lr_scale 保留但不生效
```

### 数值变异

```python
# 每次分裂时（仅当 adversarial=True 时有意义）
child.adv_lr_scale = clamp_param(
    "adv_lr_scale",
    parent.adv_lr_scale * (1 + gauss(0, mutation_rate))
)
```

---

## 种子基因组

不启用对抗，保持最小化：

```python
SEED_GENOME = Genome(
    layers=[LayerGene(operator="linear", out_features=32, activation="tanh",
                      adversarial=False, adv_lr_scale=0.1)],
    width=32,
    pi_bandwidth=8,
)
```

对抗结构只通过分裂变异涌现，FM 竞争决定其存亡。

---

## spec.md 变更清单

| 章节 | 变更内容 |
|------|---------|
| §3.1 基因组结构 | LayerGene 新增 `adversarial: bool`, `adv_lr_scale: float` |
| §3.3 生成模型构建 | 新增 AdversarialWrapper 包装逻辑 |
| §3.4 变异机制 | 新增 `toggle_adversarial` 变异类型 |
| §4.2 推理梯度 | 对抗层分流至 autograd fallback |
| §4.3 多层局部学习 | 新增对抗层的 Hebbian/anti-Hebbian 分流规则 |
| §12.2 系统配置 | PARAM_CONSTRAINTS 新增 `adv_lr_scale` 范围 [0.01, 1.0] |

---

## 旧代码处理

| 文件 | 动作 |
|------|------|
| `experiments/adversarial_unit_mnist.py` | → `experiments/archive/` |
| `experiments/adversarial_unit_fashion_mnist.py` | → `experiments/archive/` |
| `experiments/adversarial_vs_transformer_mnist.py` | → `experiments/archive/` |
| `experiments/pc_vs_advpc_mnist.py` | → `experiments/archive/` |
| `docs/adversarial_unit.md` | 新 spec 变更就绪后删除 |
| `devlog/methodology.md` | 新增洞见: 双路径对抗是架构级效果 |
| `src/__pycache__/adversarial_encoder.cpython-310.pyc` | 删除 |
