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

---

## 数据结构

### LayerGene 扩展

```
LayerGene {
    operator: str                    # "linear" | "conv1d" | ... (不变)
    in_features: int                 # (不变)
    out_features: int                # (不变)
    activation: str                  # (不变)
    params: dict                     # (不变)

    # 新增：对抗结构修饰符
    adversarial: bool = False        # 是否启用对抗双路径
    adv_lr_scale: float = 0.1        # W⁻ 学习率 = lr × adv_lr_scale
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

    详见 spec §3.1 LayerGene.adversarial
    """

    def __init__(self, base_pos: nn.Module, base_neg: nn.Module):
        super().__init__()
        self.W_pos = base_pos                        # 正向路径: Hebbian
        self.W_neg = spectral_norm(base_neg)         # 负向路径: anti-Hebbian + 谱归一化
        self.is_adversarial = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        return torch.cat([h_pos, h_neg], dim=-1)
        # 输出维度 = out_features（两半拼接），下游层无需调整

    def learn(self, epsilon: torch.Tensor, mu: torch.Tensor,
              lr: float, adv_lr_scale: float):
        """
        对抗学习: W⁺ Hebbian + W⁻ anti-Hebbian。

        epsilon 自然分裂为两部分，分别对应 W⁺ 和 W⁻ 的预测误差。

        详见 spec §4.3 对抗层学习规则
        """
        B = mu.size(0)
        half = self.W_pos.out_features  # W⁺ 输出维度

        eps_pos = epsilon[:, :half]     # W⁺ 预测的误差
        eps_neg = epsilon[:, half:]     # W⁻ 预测的误差

        # W⁺: 标准 Hebbian (ΔW = +lr · ε · μᵀ)
        dW_pos = eps_pos.t() @ mu / B
        self.W_pos.weight.data += lr * dW_pos

        # W⁻: anti-Hebbian (ΔW = -adv_lr · ε · μᵀ)
        adv_lr = lr * adv_lr_scale
        dW_neg = eps_neg.t() @ mu / B
        if hasattr(self.W_neg, 'weight_orig'):
            self.W_neg.weight_orig.data -= adv_lr * dW_neg
        else:
            self.W_neg.weight.data -= adv_lr * dW_neg
```

**参数量守恒**：

```
非对抗: Linear(in, out)           → params = in × out
对抗:   Linear(in, out//2) × 2    → params = in × out (相同)
```

---

## 构建流程

### build_generative_model 变更

```python
def build_generative_model(genome: Genome, obs_dim: int) -> nn.Module:
    layers = []
    # ... 维度推断逻辑不变 ...

    for gene in genome.layers:
        if gene.adversarial:
            half = gene.out_features // 2
            other = gene.out_features - half  # 处理奇数 out_features
            pos = OPERATOR_REGISTRY[gene.operator].build(
                gene.in_features, half, **gene.params)
            neg = OPERATOR_REGISTRY[gene.operator].build(
                gene.in_features, other, **gene.params)
            layer = AdversarialWrapper(pos, neg)
        else:
            layer = OPERATOR_REGISTRY[gene.operator].build(
                gene.in_features, gene.out_features, **gene.params)
        layers.append(layer)
        if gene.activation != "none":
            layers.append(ACTIVATION_REGISTRY[gene.activation]())
    return nn.Sequential(*layers)
```

维度链推断规则不变——对抗层的输出维度仍为 `out_features`（两半拼接），下游层的 `in_features` 自动匹配。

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

### 学习阶段（对抗）

εₙ 自然分裂为 W⁺ 和 W⁻ 对应的两部分：

```
εₙ_pos = εₙ[:half]                      # W⁺ 预测的误差
εₙ_neg = εₙ[half:]                      # W⁻ 预测的误差

ΔW⁺ = +lr · εₙ_pos · μₙᵀ               # Hebbian: 减小误差
ΔW⁻ = -lr · adv_lr_scale · εₙ_neg · μₙᵀ # anti-Hebbian: 增大误差
```

### PCLayer 适配

PCLayer 的 learn 方法通过检查 `is_adversarial` 属性分流：

```python
def learn(self, lr):
    if getattr(self.W, 'is_adversarial', False):
        self.W.learn(self.epsilon, self.mu, lr, self.gene.adv_lr_scale)
    else:
        # 标准 Hebbian，不变
        self.W.weight.data += lr * self.epsilon @ self.mu.t() / B
```

### 冻结行为

与标准 Cell 一致：
- ACTIVE: 推理（两路合作）✓ + 学习（W⁺ Hebbian / W⁻ anti-Hebbian）✓
- FROZEN: 推理（两路合作）✓ + 学习 ✗

---

## 变异机制

### 新增结构变异类型

在 §3.4 结构变异列表中新增 `toggle_adversarial`：

```
结构变异（以 structure_mutation_prob 概率发生）:
  - 替换算子
  - 增加层
  - 删除层
  - 调整宽度
  - 从算子库导入
  - toggle_adversarial（新增）: 随机选一层，翻转 adversarial 标志
```

**toggle_adversarial 行为**:

```
False → True:
  - 单层权重 W 拆分为 W⁺ (前半行) + W⁻ (后半行)
  - W⁻ 加 spectral norm
  - adv_lr_scale 初始化为 0.1 + 变异噪声

True → False:
  - W⁺/W⁻ 拼接回单层权重
  - spectral norm 移除
  - adv_lr_scale 保留但不生效
```

### 数值变异

```python
# 每次分裂时（仅当 adversarial=True 时有意义）
child.adv_lr_scale = clamp(
    parent.adv_lr_scale * (1 + randn() * mutation_rate),
    min=0.01, max=1.0
)
```

---

## 种子基因组

不启用对抗，保持最小化：

```python
SEED_GENOME = Genome(
    layers=[LayerGene("linear", "auto", 32, "tanh",
                      adversarial=False, adv_lr_scale=0.1)],
    width=32,
    # ... 其余不变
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
