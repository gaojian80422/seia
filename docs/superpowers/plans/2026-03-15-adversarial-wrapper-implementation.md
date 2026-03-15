# 对抗双路径结构修饰符 实施计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将实验验证的双路径对抗架构作为可演化结构修饰符集成到 SEIA v2 架构中。

**Architecture:** 在 LayerGene 中新增 `adversarial` 布尔基因和 `adv_lr_scale` 参数。构建时用 AdversarialWrapper 包装任意算子，拆分为 W⁺(Hebbian) + W⁻(anti-Hebbian + spectral norm)。推理合作，学习对抗。通过 `toggle_adversarial` 结构变异涌现，FM 竞争自然选择。

**Tech Stack:** Python 3.10+, PyTorch 2.7.1, pytest

**设计规格:** `docs/superpowers/specs/2026-03-15-adversarial-wrapper-design.md`

---

## 文件结构

| 文件 | 操作 | 职责 |
|------|------|------|
| `src/adversarial.py` | 新建 | AdversarialWrapper 类 |
| `tests/test_adversarial.py` | 新建 | AdversarialWrapper 单元测试 |
| `src/genome.py` | 修改 | LayerGene 扩展 + build 适配 + 变异扩展 |
| `src/pc_layer.py` | 修改 | learn() + inference_grad() 对抗分流 |
| `src/config.py` | 修改 | PARAM_CONSTRAINTS 新增 adv_lr_scale |
| `tests/test_genome.py` | 修改 | 对抗 LayerGene / build / 变异测试 |
| `tests/test_pc_layer.py` | 修改 | 对抗 PCLayer 学习/推理测试 |
| `docs/spec.md` | 修改 | §3.1, §3.3, §3.4, §4.2, §4.3, §12.2 |
| `devlog/methodology.md` | 修改 | 新增洞见 #27 |
| `experiments/adversarial_*.py` | 移动 | → `experiments/archive/` |
| `docs/adversarial_unit.md` | 删除 | 被新 spec 取代 |

---

## Chunk 1: AdversarialWrapper 核心

### Task 1: AdversarialWrapper 实现

**Files:**
- Create: `src/adversarial.py`
- Create: `tests/test_adversarial.py`

- [ ] **Step 1: 写失败测试 — forward 输出维度**

在 `tests/test_adversarial.py` 中：

```python
"""测试 AdversarialWrapper — 设计规格 adversarial-wrapper-design.md"""
import torch
import torch.nn as nn
import pytest
from src.adversarial import AdversarialWrapper


class TestAdversarialWrapperCreation:
    def test_creation(self):
        """wrapper 创建后属性正确"""
        pos = nn.Linear(8, 4)
        neg = nn.Linear(8, 4)
        w = AdversarialWrapper(pos, neg, adv_lr_scale=0.1)
        assert w.is_adversarial is True
        assert w.half_pos == 4
        assert w.half_neg == 4
        assert w.adv_lr_scale == 0.1

    def test_creation_odd_features(self):
        """奇数 out_features: half_pos + half_neg = 总维度"""
        pos = nn.Linear(8, 3)
        neg = nn.Linear(8, 4)
        w = AdversarialWrapper(pos, neg)
        assert w.half_pos == 3
        assert w.half_neg == 4


class TestAdversarialWrapperForward:
    def test_forward_shape(self):
        """forward 输出维度 = half_pos + half_neg"""
        pos = nn.Linear(8, 4)
        neg = nn.Linear(8, 4)
        w = AdversarialWrapper(pos, neg)
        x = torch.randn(8)
        out = w(x)
        assert out.shape == (8,)  # 4 + 4

    def test_forward_is_concat(self):
        """forward = cat[W⁺(x), W⁻(x)]"""
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg)
        x = torch.randn(8)
        out = w(x)
        expected = torch.cat([pos(x), w.W_neg(x)])
        assert torch.allclose(out, expected)

    def test_spectral_norm_applied(self):
        """W⁻ 应被 spectral norm 包装"""
        pos = nn.Linear(8, 4)
        neg = nn.Linear(8, 4)
        w = AdversarialWrapper(pos, neg)
        assert hasattr(w.W_neg, 'weight_orig')
```

- [ ] **Step 2: 运行测试确认失败**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_adversarial.py -v'
```
预期: FAIL — `ModuleNotFoundError: No module named 'src.adversarial'`

- [ ] **Step 3: 实现 AdversarialWrapper**

创建 `src/adversarial.py`：

```python
"""对抗双路径结构修饰符 — 设计规格 adversarial-wrapper-design.md"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class AdversarialWrapper(nn.Module):
    """包装任意算子，拆分为 W⁺ (Hebbian) + W⁻ (anti-Hebbian + spectral norm)。

    对抗是架构层面的结构模式，与底层算子类型正交。
    推理阶段两路合作（标准 PC），学习阶段 W⁺ Hebbian / W⁻ anti-Hebbian。
    """

    def __init__(self, base_pos: nn.Module, base_neg: nn.Module,
                 adv_lr_scale: float = 0.1):
        super().__init__()
        self.W_pos = base_pos
        self.W_neg = spectral_norm(base_neg)
        self.adv_lr_scale = adv_lr_scale
        self.is_adversarial = True
        self.half_pos = base_pos.out_features
        self.half_neg = base_neg.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        return torch.cat([h_pos, h_neg], dim=-1)

    def learn(self, epsilon: torch.Tensor, mu: torch.Tensor, lr: float):
        """对抗学习: W⁺ Hebbian + W⁻ anti-Hebbian (1D 张量，无 batch)"""
        eps_pos = epsilon[:self.half_pos]
        eps_neg = epsilon[self.half_pos:]

        with torch.no_grad():
            # W⁺: Hebbian
            self.W_pos.weight.data += lr * torch.outer(eps_pos, mu)

            # W⁻: anti-Hebbian
            adv_lr = lr * self.adv_lr_scale
            dW_neg = torch.outer(eps_neg, mu)
            if hasattr(self.W_neg, 'weight_orig'):
                self.W_neg.weight_orig.data -= adv_lr * dW_neg
            else:
                self.W_neg.weight.data -= adv_lr * dW_neg
```

- [ ] **Step 4: 运行测试确认通过**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_adversarial.py -v'
```
预期: 5 passed

- [ ] **Step 5: 写失败测试 — learn 行为**

在 `tests/test_adversarial.py` 追加：

```python
class TestAdversarialWrapperLearn:
    def test_learn_pos_hebbian(self):
        """W⁺ 应 Hebbian 更新: ΔW = +lr · outer(ε_pos, μ)"""
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg, adv_lr_scale=0.1)
        mu = torch.randn(8)
        epsilon = torch.randn(8)  # 前 4 给 pos，后 4 给 neg
        w_before = pos.weight.data.clone()
        w.learn(epsilon, mu, lr=0.01)
        expected = w_before + 0.01 * torch.outer(epsilon[:4], mu)
        assert torch.allclose(pos.weight.data, expected)

    def test_learn_neg_anti_hebbian(self):
        """W⁻ 应 anti-Hebbian 更新: ΔW = -adv_lr · outer(ε_neg, μ)"""
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg, adv_lr_scale=0.5)
        mu = torch.randn(8)
        epsilon = torch.randn(8)
        # spectral norm 下权重在 weight_orig 中
        w_before = w.W_neg.weight_orig.data.clone()
        w.learn(epsilon, mu, lr=0.01)
        expected = w_before - 0.005 * torch.outer(epsilon[4:], mu)
        assert torch.allclose(w.W_neg.weight_orig.data, expected)

    def test_learn_no_autograd(self):
        """learn 不依赖 autograd"""
        pos = nn.Linear(8, 4)
        neg = nn.Linear(8, 4)
        w = AdversarialWrapper(pos, neg)
        mu = torch.randn(8)
        epsilon = torch.randn(8)
        prev = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        try:
            w.learn(epsilon, mu, lr=0.01)
        finally:
            torch.set_grad_enabled(prev)
```

- [ ] **Step 6: 运行测试确认通过**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_adversarial.py -v'
```
预期: 8 passed

- [ ] **Step 7: 提交**

```bash
git add src/adversarial.py tests/test_adversarial.py
git commit -m "feat: 实现 AdversarialWrapper 核心（forward + learn）"
```

---

## Chunk 2: LayerGene + config + build 适配

### Task 2: LayerGene 扩展 + PARAM_CONSTRAINTS

**Files:**
- Modify: `src/genome.py:16-24` (LayerGene dataclass)
- Modify: `src/config.py:36-46` (PARAM_CONSTRAINTS)
- Modify: `tests/test_genome.py:9-17` (LayerGene tests)

- [ ] **Step 1: 写失败测试 — LayerGene 新字段**

在 `tests/test_genome.py` 的 `TestLayerGene` 类中追加：

```python
    def test_adversarial_defaults(self):
        """adversarial 默认 False, adv_lr_scale 默认 0.1"""
        g = LayerGene(operator="linear", out_features=32)
        assert g.adversarial is False
        assert g.adv_lr_scale == 0.1

    def test_adversarial_explicit(self):
        g = LayerGene(operator="linear", out_features=32,
                      adversarial=True, adv_lr_scale=0.3)
        assert g.adversarial is True
        assert g.adv_lr_scale == 0.3
```

- [ ] **Step 2: 运行测试确认失败**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestLayerGene -v'
```
预期: FAIL — `TypeError: __init__() got an unexpected keyword argument 'adversarial'`

- [ ] **Step 3: 修改 LayerGene 和 PARAM_CONSTRAINTS**

在 `src/genome.py` 的 `LayerGene` dataclass 中新增两个字段：

```python
@dataclass
class LayerGene:
    """单层生成模型基因 — spec §3.1"""
    operator: str
    out_features: int
    activation: str = "tanh"
    in_features: Optional[int] = None
    params: dict = field(default_factory=dict)
    adversarial: bool = False           # 对抗双路径修饰符
    adv_lr_scale: float = 0.1           # W⁻ 学习率缩放
```

在 `src/config.py` 的 `PARAM_CONSTRAINTS` 中新增：

```python
    "adv_lr_scale": {"min": 0.01, "max": 1.0},
```

- [ ] **Step 4: 运行测试确认通过**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestLayerGene tests/test_config.py -v'
```
预期: PASS

- [ ] **Step 5: 提交**

```bash
git add src/genome.py src/config.py tests/test_genome.py
git commit -m "feat: LayerGene 新增 adversarial/adv_lr_scale + PARAM_CONSTRAINTS"
```

### Task 3: build_generative_model 适配

**Files:**
- Modify: `src/genome.py:49-81` (build_generative_model)
- Modify: `tests/test_genome.py:33-68` (TestBuildGenerativeModel)

- [ ] **Step 1: 写失败测试 — 对抗层构建**

在 `tests/test_genome.py` 的 `TestBuildGenerativeModel` 类中追加：

```python
    def test_adversarial_single_layer(self):
        """adversarial=True 时构建 AdversarialWrapper"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[LayerGene("linear", out_features=32, activation="tanh",
                              adversarial=True, adv_lr_scale=0.2)],
            width=16, pi_bandwidth=8,
        )
        pc_layers = build_generative_model(genome, obs_dim=32)
        assert len(pc_layers) == 1
        assert isinstance(pc_layers[0].W, AdversarialWrapper)
        assert pc_layers[0].W.half_pos == 16  # 32 // 2
        assert pc_layers[0].W.half_neg == 16
        assert pc_layers[0].W.adv_lr_scale == 0.2
        # 维度对外不变
        assert pc_layers[0].in_features == 16
        assert pc_layers[0].out_features == 32

    def test_adversarial_predict_works(self):
        """对抗层 predict 可正常工作"""
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True)],
            width=8, pi_bandwidth=4,
        )
        pc_layers = build_generative_model(genome, obs_dim=16)
        pc_layers[0].mu = torch.randn(8)
        pred = pc_layers[0].predict()
        assert pred.shape == (16,)

    def test_adversarial_odd_out_features(self):
        """奇数 out_features 正确处理"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[LayerGene("linear", out_features=17, activation="none",
                              adversarial=True)],
            width=8, pi_bandwidth=4,
        )
        pc_layers = build_generative_model(genome, obs_dim=17)
        w = pc_layers[0].W
        assert isinstance(w, AdversarialWrapper)
        assert w.half_pos + w.half_neg == 17

    def test_mixed_adversarial_layers(self):
        """多层混合: 一层对抗，一层正常"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh",
                          adversarial=True),
                LayerGene("linear", out_features=16, activation="none",
                          adversarial=False),
            ],
            width=32, pi_bandwidth=8,
        )
        pc_layers = build_generative_model(genome, obs_dim=16)
        assert isinstance(pc_layers[0].W, AdversarialWrapper)
        assert isinstance(pc_layers[1].W, nn.Linear)
        # 维度链正确: 32→64→16
        assert pc_layers[0].in_features == 32
        assert pc_layers[0].out_features == 64
        assert pc_layers[1].in_features == 64
        assert pc_layers[1].out_features == 16
```

- [ ] **Step 2: 运行测试确认失败**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestBuildGenerativeModel::test_adversarial_single_layer -v'
```
预期: FAIL — W 是 nn.Linear 而非 AdversarialWrapper

- [ ] **Step 3: 修改 build_generative_model**

在 `src/genome.py` 的 `build_generative_model` 中，在 import 区域加入：
```python
from src.adversarial import AdversarialWrapper
```

替换构建循环中的 W 构建逻辑：

```python
    for gene in genes:
        entry = OPERATOR_REGISTRY[gene.operator]
        if gene.adversarial:
            half = gene.out_features // 2
            other = gene.out_features - half
            pos = entry.build(in_features=gene.in_features,
                              out_features=half, **gene.params)
            neg = entry.build(in_features=gene.in_features,
                              out_features=other, **gene.params)
            W = AdversarialWrapper(pos, neg, adv_lr_scale=gene.adv_lr_scale)
        else:
            W = entry.build(
                in_features=gene.in_features,
                out_features=gene.out_features,
                **gene.params,
            )
        activation_fn = None
        if gene.activation != "none" and gene.activation in activation_map:
            activation_fn = activation_map[gene.activation]()
        pc_layers.append(PCLayer(
            W=W,
            activation_fn=activation_fn,
            in_features=gene.in_features,
            out_features=gene.out_features,
            operator_name=gene.operator,
        ))
```

- [ ] **Step 4: 运行全量 genome 测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py -v'
```
预期: 全部 PASS（含新旧测试）

- [ ] **Step 5: 提交**

```bash
git add src/genome.py tests/test_genome.py
git commit -m "feat: build_generative_model 支持对抗层构建"
```

---

## Chunk 3: PCLayer 适配

### Task 4: PCLayer learn + inference_grad

**Files:**
- Modify: `src/pc_layer.py:43-71` (inference_grad + learn)
- Modify: `tests/test_pc_layer.py` (新增对抗测试)

- [ ] **Step 1: 写失败测试 — 对抗 learn**

在 `tests/test_pc_layer.py` 追加：

```python
from src.adversarial import AdversarialWrapper


class TestPCLayerAdversarialLearn:
    def _make_adversarial_layer(self):
        """创建一个含 AdversarialWrapper 的 PCLayer"""
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg, adv_lr_scale=0.5)
        return PCLayer(W=w, activation_fn=None, in_features=8,
                       out_features=8, operator_name="linear")

    def test_adversarial_learn_delegates(self):
        """对抗层 learn 委托给 AdversarialWrapper"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        w_pos_before = layer.W.W_pos.weight.data.clone()
        w_neg_before = layer.W.W_neg.weight_orig.data.clone()
        layer.learn(lr=0.01)
        # W⁺ 应改变 (Hebbian)
        assert not torch.allclose(layer.W.W_pos.weight.data, w_pos_before)
        # W⁻ 应改变 (anti-Hebbian)
        assert not torch.allclose(layer.W.W_neg.weight_orig.data, w_neg_before)

    def test_adversarial_learn_directions(self):
        """W⁺ Hebbian 方向, W⁻ anti-Hebbian 方向"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.ones(8)
        # 构造已知 epsilon
        layer.epsilon = torch.ones(8)
        w_pos_before = layer.W.W_pos.weight.data.clone()
        w_neg_before = layer.W.W_neg.weight_orig.data.clone()
        layer.learn(lr=0.01)
        # W⁺: += lr * outer(eps_pos, mu) → 权重增大
        delta_pos = layer.W.W_pos.weight.data - w_pos_before
        assert (delta_pos > 0).all()
        # W⁻: -= adv_lr * outer(eps_neg, mu) → 权重减小
        delta_neg = layer.W.W_neg.weight_orig.data - w_neg_before
        assert (delta_neg < 0).all()
```

- [ ] **Step 2: 运行测试确认失败**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_pc_layer.py::TestPCLayerAdversarialLearn -v'
```
预期: FAIL — 对抗层走 isinstance(self.W, nn.Linear) 分支，不会调用 wrapper.learn

- [ ] **Step 3: 修改 PCLayer.learn**

在 `src/pc_layer.py` 中替换 `learn` 方法：

```python
    def learn(self, lr: float):
        """Hebbian 权重更新: ΔW = lr · ε · μᵀ — spec §4.3"""
        if getattr(self.W, 'is_adversarial', False):
            self.W.learn(self.epsilon, self.mu, lr)
        elif isinstance(self.W, nn.Linear):
            with torch.no_grad():
                self.W.weight.data += lr * torch.outer(self.epsilon, self.mu)
        # 非 Linear 算子后续通过 OPERATOR_REGISTRY 扩展学习方法
```

- [ ] **Step 4: 运行 learn 测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_pc_layer.py::TestPCLayerAdversarialLearn tests/test_pc_layer.py::TestPCLayerLearn -v'
```
预期: 全部 PASS（对抗 + 原有测试）

- [ ] **Step 5: 写失败测试 — 对抗 inference_grad**

在 `tests/test_pc_layer.py` 追加：

```python
class TestPCLayerAdversarialInferenceGrad:
    def _make_adversarial_layer(self, with_activation=False):
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg)
        act = nn.Tanh() if with_activation else None
        return PCLayer(W=w, activation_fn=act, in_features=8,
                       out_features=8, operator_name="linear")

    def test_adversarial_inference_grad_shape(self):
        """对抗层推理梯度形状正确"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        assert grad.shape == (8,)

    def test_adversarial_inference_grad_reduces_error(self):
        """沿推理梯度方向移动应减小预测误差"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        old_err = layer.epsilon.norm()
        grad = layer.inference_grad()
        layer.mu = layer.mu + 0.01 * grad
        layer.compute_epsilon(mu_below)
        assert layer.epsilon.norm() < old_err

    def test_adversarial_with_activation(self):
        """对抗层 + activation 走 autograd fallback"""
        layer = self._make_adversarial_layer(with_activation=True)
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        assert grad.shape == (8,)
```

- [ ] **Step 6: 运行测试（预期 shape 测试可能已通过 autograd fallback）**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_pc_layer.py::TestPCLayerAdversarialInferenceGrad -v'
```

如果 `test_adversarial_inference_grad_shape` 失败（因为无 activation 时走解析梯度分支，但 W 是 AdversarialWrapper 不是 nn.Linear）→ 需要修改 `inference_grad` 分流。

- [ ] **Step 7: 修改 PCLayer.inference_grad（如需要）**

在 `src/pc_layer.py` 中修改 `inference_grad`，在条件判断中增加对抗层检查：

```python
    def inference_grad(self, epsilon_above: torch.Tensor | None = None) -> torch.Tensor:
        """推理梯度: Wᵀε - ε_above — spec §4.3"""
        # 对抗层始终走 autograd fallback
        use_analytic = (self.activation_fn is None
                        and not getattr(self.W, 'is_adversarial', False)
                        and self.operator_name in OPERATOR_REGISTRY)
        if use_analytic:
            entry = OPERATOR_REGISTRY[self.operator_name]
            bottom_up = entry.inference_grad(self.W, self.mu, self.epsilon)
        else:
            mu_req = self.mu.detach().requires_grad_(True)
            pred = self.W(mu_req)
            if self.activation_fn is not None:
                pred = self.activation_fn(pred)
            L = 0.5 * ((self._mu_below - pred) ** 2).sum()
            grad = torch.autograd.grad(L, mu_req)[0]
            bottom_up = -grad

        if epsilon_above is None:
            return bottom_up
        return bottom_up - epsilon_above
```

- [ ] **Step 8: 运行全量 PCLayer 测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_pc_layer.py -v'
```
预期: 全部 PASS（含新旧测试）

- [ ] **Step 9: 提交**

```bash
git add src/pc_layer.py tests/test_pc_layer.py
git commit -m "feat: PCLayer 对抗层 learn/inference_grad 适配"
```

---

## Chunk 4: 变异机制扩展

### Task 5: toggle_adversarial + 数值变异

**Files:**
- Modify: `src/genome.py:84-139` (mutate_numeric + mutate_structure)
- Modify: `tests/test_genome.py:70-98` (TestMutation)

- [ ] **Step 1: 写失败测试 — 数值变异 adv_lr_scale**

在 `tests/test_genome.py` 的 `TestMutation` 类中追加：

```python
    def test_numeric_mutation_adv_lr_scale(self):
        """adv_lr_scale 在数值变异中被调整"""
        parent = copy.deepcopy(SEED_GENOME)
        parent.layers[0].adversarial = True
        parent.layers[0].adv_lr_scale = 0.1
        changed = False
        for _ in range(50):
            child = mutate_numeric(parent)
            if child.layers[0].adv_lr_scale != parent.layers[0].adv_lr_scale:
                changed = True
                break
        assert changed

    def test_numeric_mutation_adv_lr_scale_clamped(self):
        """adv_lr_scale 应在 [0.01, 1.0] 范围内"""
        parent = copy.deepcopy(SEED_GENOME)
        parent.layers[0].adversarial = True
        parent.layers[0].adv_lr_scale = 0.5
        for _ in range(100):
            child = mutate_numeric(parent)
            assert 0.01 <= child.layers[0].adv_lr_scale <= 1.0
```

- [ ] **Step 2: 运行测试确认失败**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestMutation::test_numeric_mutation_adv_lr_scale -v'
```
预期: FAIL — adv_lr_scale 不变

- [ ] **Step 3: 修改 mutate_numeric**

在 `src/genome.py` 的 `mutate_numeric` 函数末尾（`return child` 之前）追加：

```python
    # 对抗参数变异
    for layer in child.layers:
        if layer.adversarial:
            layer.adv_lr_scale = clamp_param(
                "adv_lr_scale",
                layer.adv_lr_scale * (1 + random.gauss(0, mr)),
            )
```

- [ ] **Step 4: 运行数值变异测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestMutation::test_numeric_mutation_adv_lr_scale tests/test_genome.py::TestMutation::test_numeric_mutation_adv_lr_scale_clamped -v'
```
预期: PASS

- [ ] **Step 5: 写失败测试 — toggle_adversarial 结构变异**

在 `tests/test_genome.py` 的 `TestMutation` 类中追加：

```python
    def test_structure_mutation_toggle_adversarial(self):
        """toggle_adversarial 应翻转 adversarial 标志"""
        parent = copy.deepcopy(SEED_GENOME)
        assert parent.layers[0].adversarial is False
        toggled = False
        for _ in range(50):
            child = mutate_structure(parent, force=True)
            if child.layers[0].adversarial is True:
                toggled = True
                break
        assert toggled, "50 次结构变异未产生 toggle_adversarial"

    def test_structure_mutation_toggle_back(self):
        """adversarial=True 时可被 toggle 回 False"""
        parent = copy.deepcopy(SEED_GENOME)
        parent.layers[0].adversarial = True
        parent.layers[0].adv_lr_scale = 0.2
        toggled_back = False
        for _ in range(50):
            child = mutate_structure(parent, force=True)
            if child.layers[0].adversarial is False:
                toggled_back = True
                break
        assert toggled_back, "50 次结构变异未将 adversarial toggle 回 False"
```

- [ ] **Step 6: 运行测试确认失败**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestMutation::test_structure_mutation_toggle_adversarial -v'
```
预期: FAIL — action 列表中没有 toggle_adversarial

- [ ] **Step 7: 修改 mutate_structure**

在 `src/genome.py` 的 `mutate_structure` 中，将 action 选择列表扩展：

```python
    action = random.choice(["replace", "add", "remove", "toggle_adversarial"])
```

并在 `elif action == "remove"` 之后追加：

```python
    elif action == "toggle_adversarial":
        idx = random.randrange(len(child.layers))
        child.layers[idx].adversarial = not child.layers[idx].adversarial
        if child.layers[idx].adversarial:
            # False → True: 初始化 adv_lr_scale 带变异噪声
            child.layers[idx].adv_lr_scale = clamp_param(
                "adv_lr_scale",
                0.1 * (1 + random.gauss(0, 0.1)),
            )
```

> **注意**：`toggle_adversarial` 作为结构变异，权重随机初始化（spec §3.4："结构变异后权重随机初始化"）。设计规格中描述的权重迁移（W 拆分/拼接）是未来的优化方向，当前阶段不实现——基因组变异后模型由 `build_generative_model` 重建，权重自然随机初始化。

> **概率影响**：action 列表从 3 项变为 4 项，每种结构变异概率从 33% 降至 25%。这是可接受的——toggle_adversarial 与其他变异等概率竞争。

- [ ] **Step 8: 运行全量变异测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_genome.py::TestMutation -v'
```
预期: 全部 PASS

- [ ] **Step 9: 运行全量测试套件确保无回归**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/ -v'
```
预期: 全部 PASS（94+ 测试）

- [ ] **Step 10: 提交**

```bash
git add src/genome.py tests/test_genome.py
git commit -m "feat: 变异机制新增 toggle_adversarial + adv_lr_scale 数值变异"
```

---

## Chunk 5: 集成测试 + 文档更新 + 旧代码清理

### Task 6: Cell 集成测试

**Files:**
- Modify: `tests/test_cell.py` (追加对抗 Cell 测试)

- [ ] **Step 1: 写集成测试**

在 `tests/test_cell.py` 追加：

```python
class TestCellAdversarial:
    def test_cell_with_adversarial_genome(self):
        """对抗 genome 的 Cell 可正常推理+学习"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True, adv_lr_scale=0.1)],
            width=8, pi_bandwidth=4,
        )
        receptor = Receptor(offset=0, length=16, stride=1)
        cell = Cell(genome=genome, receptor=receptor)
        assert isinstance(cell.pc_layers[0].W, AdversarialWrapper)
        # 推理
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell.infer(obs=obs)
        assert cell.epsilon.shape == (16,)
        # 学习（不应抛异常）
        cell.learn()

    def test_adversarial_cell_error_decreases(self):
        """对抗 Cell 多次推理+学习后误差应下降"""
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True, adv_lr_scale=0.1)],
            width=8, pi_bandwidth=4, lr=0.01,
        )
        receptor = Receptor(offset=0, length=16, stride=1)
        cell = Cell(genome=genome, receptor=receptor)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        # 首次
        cell.infer(obs=obs)
        first_error = cell.epsilon.norm().item()
        # 训练 50 步
        for _ in range(50):
            cell.infer(obs=obs)
            cell.learn()
        cell.infer(obs=obs)
        final_error = cell.epsilon.norm().item()
        assert final_error < first_error

    def test_adversarial_frozen_cell(self):
        """冻结的对抗 Cell: 推理正常，学习跳过"""
        from src.cell import CellState
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True, adv_lr_scale=0.1)],
            width=8, pi_bandwidth=4,
        )
        receptor = Receptor(offset=0, length=16, stride=1)
        cell = Cell(genome=genome, receptor=receptor)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell.infer(obs=obs)
        cell.state = CellState.FROZEN
        # 推理仍正常
        cell.infer(obs=obs)
        assert cell.epsilon.shape == (16,)
        # 学习跳过: 权重不变
        w_before = cell.pc_layers[0].W.W_pos.weight.data.clone()
        cell.learn()
        assert torch.allclose(cell.pc_layers[0].W.W_pos.weight.data, w_before)
```

- [ ] **Step 2: 运行集成测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_cell.py::TestCellAdversarial -v'
```
预期: PASS

- [ ] **Step 3: 运行全量测试确保无回归**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/ -v'
```
预期: 全部 PASS

- [ ] **Step 4: 提交**

```bash
git add tests/test_cell.py
git commit -m "test: 对抗 Cell 集成测试（推理+学习+误差下降）"
```

### Task 7: 旧代码归档清理

**Files:**
- Move: `experiments/adversarial_unit_mnist.py` → `experiments/archive/`
- Move: `experiments/adversarial_unit_fashion_mnist.py` → `experiments/archive/`
- Move: `experiments/adversarial_vs_transformer_mnist.py` → `experiments/archive/`
- Move: `experiments/pc_vs_advpc_mnist.py` → `experiments/archive/`
- Delete: `docs/adversarial_unit.md`
- Delete: `src/__pycache__/adversarial_encoder.cpython-310.pyc`

- [ ] **Step 1: 归档实验文件**

```bash
mkdir -p experiments/archive
git mv experiments/adversarial_unit_mnist.py experiments/archive/
git mv experiments/adversarial_unit_fashion_mnist.py experiments/archive/
git mv experiments/adversarial_vs_transformer_mnist.py experiments/archive/
git mv experiments/pc_vs_advpc_mnist.py experiments/archive/
```

- [ ] **Step 2: 删除旧文档和缓存**

```bash
git rm docs/adversarial_unit.md
rm -f src/__pycache__/adversarial_encoder.cpython-310.pyc
```

- [ ] **Step 3: 提交**

```bash
git commit -m "chore: 归档对抗实验代码，删除旧文档和缓存"
```

注: `git mv` 和 `git rm` 已自动暂存变更，直接 commit 即可。

### Task 8: methodology + spec 更新

**Files:**
- Modify: `devlog/methodology.md`
- Modify: `docs/spec.md`

- [ ] **Step 1: 更新 methodology.md**

在 `devlog/methodology.md` 末尾追加：

```
27. **双路径对抗是架构级效果**：W⁺(梯度下降) + W⁻(梯度上升 + spectral norm) 增强鲁棒性，与算子类型（Linear/Transformer）和训练方式（BP/PC）无关。作为可演化结构修饰符集成，通过分裂变异涌现，FM 竞争自然选择。
```

- [ ] **Step 2: 更新 spec.md §3.1 LayerGene**

在 `docs/spec.md` 的 LayerGene 定义中，`params: dict` 之后追加：

```
    adversarial: bool = False    # 对抗双路径修饰符（详见下方）
    adv_lr_scale: float = 0.1    # W⁻ 学习率 = lr × adv_lr_scale
```

在 LayerGene 定义块之后追加说明段落：

```
**对抗双路径修饰符**：当 `adversarial=True` 时，该层自动拆分为 W⁺（半宽度，Hebbian）+ W⁻（半宽度，spectral norm，anti-Hebbian）。构建时由 AdversarialWrapper 包装底层算子。参数量守恒（两路各半宽度），FM 竞争公平。对抗是架构层面的结构模式，与算子类型正交——任何注册算子均可被包装。种子不启用，通过 `toggle_adversarial` 结构变异涌现。
```

- [ ] **Step 3: 更新 spec.md §3.3 生成模型构建**

在 `build_generative_model` 伪代码中，构建循环内插入对抗层判断：

```python
    for gene in genome.layers:
        if gene.adversarial:
            half = gene.out_features // 2
            other = gene.out_features - half
            pos = OPERATOR_REGISTRY[gene.operator].build(gene.in_features, half, **gene.params)
            neg = OPERATOR_REGISTRY[gene.operator].build(gene.in_features, other, **gene.params)
            layer = AdversarialWrapper(pos, neg, adv_lr_scale=gene.adv_lr_scale)
        else:
            layer = OPERATOR_REGISTRY[gene.operator].build(...)
```

- [ ] **Step 4: 更新 spec.md §3.4 变异机制**

在结构变异列表中追加：
```
- toggle_adversarial：随机选一层，翻转 adversarial 标志
```

- [ ] **Step 5: 更新 spec.md §4.2 推理梯度**

在方式 b（autograd fallback）说明中补充：
```
对抗层（AdversarialWrapper）始终使用 autograd fallback，因为 W 不是原始算子实例。
```

- [ ] **Step 6: 更新 spec.md §4.3 多层局部学习**

在权重更新公式之后追加对抗层学习规则：

```
对抗层学习规则（adversarial=True 时）：
  εₙ 分裂为 εₙ_pos（前 half_pos 维）和 εₙ_neg（后 half_neg 维）：
  ΔW⁺ = +lr · outer(εₙ_pos, μₙ)               # Hebbian
  ΔW⁻ = -lr · adv_lr_scale · outer(εₙ_neg, μₙ)  # anti-Hebbian
  推理阶段两路合作（标准 PC），学习阶段方向相反。
```

- [ ] **Step 7: 更新 spec.md §12.2 系统配置**

在 PARAM_CONSTRAINTS 注释中或 SystemConfig 之后补充：
```
adv_lr_scale 范围 [0.01, 1.0]（加入 PARAM_CONSTRAINTS）
```

- [ ] **Step 8: 更新 spec.md §3.5 种子基因组**

在种子基因组定义中加注释说明对抗默认关闭：

```python
SEED_GENOME = Genome(
    layers=[LayerGene("linear", "auto", 32, "tanh")],  # adversarial=False（默认）
    ...
)
```

- [ ] **Step 9: 提交**

```bash
git add devlog/methodology.md docs/spec.md
git commit -m "docs: spec.md 更新对抗双路径 + methodology 新增洞见 #27"
```

### Task 9: 最终验证

- [ ] **Step 1: 运行全量测试**

```bash
bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/ -v'
```
预期: 全部 PASS

- [ ] **Step 2: 推送**

```bash
git push
```
