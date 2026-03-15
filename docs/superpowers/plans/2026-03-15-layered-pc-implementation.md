# 分层 PC + 双模式推理 + 自适应 EXPAND 实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 Cell 从单体 W 重构为显式 PCLayer 栈，实现 Jacobi/Autonomous 双模式推理，集成 Link 到 System.step()，并将硬编码 EXPAND 阈值替换为自适应 Z·σ。

**Architecture:** 每个 Cell 持有 list[PCLayer]，每层独立维护 Wₙ, μₙ, εₙ。推理和学习按层操作（标准 Rao & Ballard PC）。System 通过可配置的 Jacobi（同步 μ 快照）或 Autonomous（独立推理循环）模式协调 Cell。EXPAND 使用逐 Cell 自适应 warmup 建立方差基线。

**Tech Stack:** Python 3.10+, PyTorch 2.7.1

**Run command prefix:** `bash -c 'source /root/gaojian/seia_env/enable && <cmd>'`

**Spec reference:** `docs/spec.md` v5.0（§2.1, §4.3, §5.1, §9.2, §10.1.1, §12.2 已更新）

---

## 文件结构总览

### 新增文件

| 文件 | 职责 |
|------|------|
| `src/pc_layer.py` | PCLayer 类 — 分层 PC 基本单元（~60 行） |
| `tests/test_pc_layer.py` | PCLayer 测试（~10 个测试） |

### 修改文件

| 文件 | 变更 |
|------|------|
| `src/genome.py:49-71` | `build_generative_model()` 返回 `list[PCLayer]` |
| `src/config.py:6-27` | 新增 `inference_mode`, `expand_warmup_min`, `expand_z_threshold` |
| `src/cell.py` | 整体重写：W→pc_layers，mu/epsilon 改 property，重写 infer/learn/predict |
| `src/link.py` | 新增 `learn()` 方法 |
| `src/system.py` | 整体重写：双模式推理 + Link 集成 + 自适应 EXPAND |
| `src/__init__.py` | 导出 PCLayer |
| `tests/test_genome.py:33-59` | 适配 list[PCLayer] 返回类型 |
| `tests/test_cell.py` | 适配 W→pc_layers 访问方式 |
| `tests/test_system.py` | 适配 EXPAND 逻辑 + 新增双模式/Link 测试 |
| `tests/test_link.py` | 新增 `learn()` 测试 |
| `tests/test_integration.py` | 适配 W→pc_layers 访问 |
| `experiments/step30_v2_mnist.py` | 适配新 API |

### 不变文件

`src/receptor.py`, `src/evaluation.py`, `src/meta.py`, `src/library.py`, `src/data.py`, `src/adapters/`, `src/operators/`, 以及其他未列出的测试文件。

### 依赖链

```
Task 1 (PCLayer) → Task 2 (genome+config) → Task 3 (cell) → Task 5 (system)
                                              Task 4 (link) ↗       ↓
                                                              Task 6 (integration)
```

---

## Chunk 1: Foundations

### Task 1: PCLayer — 分层 PC 基本单元

**Files:**
- Create: `src/pc_layer.py`
- Create: `tests/test_pc_layer.py`

- [ ] **Step 1: 编写 PCLayer 测试**

```python
# tests/test_pc_layer.py
"""测试 PCLayer — spec §4.3"""
import torch
import pytest
import torch.nn as nn
from src.pc_layer import PCLayer
import src.operators.linear  # noqa: F401


class TestPCLayerCreation:
    def test_creation(self):
        """PCLayer 创建后形状正确"""
        W = nn.Linear(32, 16, bias=True)
        layer = PCLayer(W=W, activation_fn=None, in_features=32,
                        out_features=16, operator_name="linear")
        assert layer.mu.shape == (32,)
        assert layer.epsilon.shape == (16,)
        assert layer.in_features == 32
        assert layer.out_features == 16

    def test_creation_with_activation(self):
        W = nn.Linear(32, 64, bias=True)
        layer = PCLayer(W=W, activation_fn=nn.Tanh(), in_features=32,
                        out_features=64, operator_name="linear")
        assert layer.activation_fn is not None


class TestPCLayerPredict:
    def test_predict_no_activation(self):
        """predict() 无激活 = W(μ)"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        pred = layer.predict()
        assert pred.shape == (4,)
        assert torch.allclose(pred, W(layer.mu))

    def test_predict_with_activation(self):
        """predict() 含激活 = activation(W(μ))"""
        W = nn.Linear(8, 4, bias=False)
        act = nn.Tanh()
        layer = PCLayer(W=W, activation_fn=act, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        pred = layer.predict()
        assert torch.allclose(pred, act(W(layer.mu)))


class TestPCLayerEpsilon:
    def test_compute_epsilon(self):
        """ε = mu_below - predict()"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        expected = mu_below - W(layer.mu)
        assert torch.allclose(layer.epsilon, expected)


class TestPCLayerInferenceGrad:
    def test_linear_no_activation_analytic(self):
        """Linear 无激活使用解析梯度 Wᵀε — spec §4.2a"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        expected = W.weight.T @ layer.epsilon
        assert torch.allclose(grad, expected)

    def test_with_activation_autograd(self):
        """含激活使用 autograd fallback — spec §4.2b"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=nn.Tanh(), in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        assert grad.shape == (8,)
        # 沿 grad 方向移动应减小误差
        new_mu = layer.mu + 0.01 * grad
        old_err = layer.epsilon.norm()
        layer.mu = new_mu
        layer.compute_epsilon(mu_below)
        assert layer.epsilon.norm() < old_err

    def test_with_epsilon_above(self):
        """带 epsilon_above: 返回 Wᵀε - ε_above"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        epsilon_above = torch.randn(8)
        grad = layer.inference_grad(epsilon_above=epsilon_above)
        expected = W.weight.T @ layer.epsilon - epsilon_above
        assert torch.allclose(grad, expected)


class TestPCLayerLearn:
    def test_hebbian_update(self):
        """ΔW = lr · ε · μᵀ — spec §4.3"""
        W = nn.Linear(8, 4, bias=True)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        w_before = W.weight.data.clone()
        layer.learn(lr=0.01)
        expected = w_before + 0.01 * torch.outer(layer.epsilon, layer.mu)
        assert torch.allclose(W.weight.data, expected)

    def test_learn_no_autograd(self):
        """Linear 学习不使用 autograd — 解决 issue #21"""
        W = nn.Linear(8, 4, bias=True)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        prev = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        try:
            layer.learn(lr=0.01)  # 不应抛异常
        finally:
            torch.set_grad_enabled(prev)

    def test_multi_layer_local_epsilon(self):
        """多层时各层 ε 独立计算"""
        W0 = nn.Linear(8, 16, bias=False)
        W1 = nn.Linear(16, 4, bias=False)
        layer0 = PCLayer(W=W0, activation_fn=None, in_features=8,
                         out_features=16, operator_name="linear")
        layer1 = PCLayer(W=W1, activation_fn=None, in_features=16,
                         out_features=4, operator_name="linear")
        layer0.mu = torch.randn(8)
        layer1.mu = torch.randn(16)
        obs = torch.randn(4)
        layer0.compute_epsilon(layer1.mu)
        layer1.compute_epsilon(obs)
        assert layer0.epsilon.shape == (16,)
        assert layer1.epsilon.shape == (4,)
        expected0 = layer1.mu - W0(layer0.mu)
        expected1 = obs - W1(layer1.mu)
        assert torch.allclose(layer0.epsilon, expected0)
        assert torch.allclose(layer1.epsilon, expected1)
```

- [ ] **Step 2: 运行测试确认全部失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_pc_layer.py -v'`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.pc_layer'`

- [ ] **Step 3: 实现 PCLayer**

```python
# src/pc_layer.py
"""分层预测编码单元 — spec §4.3"""
from __future__ import annotations
import torch
import torch.nn as nn
from src.operators import OPERATOR_REGISTRY


class PCLayer:
    """单层预测编码单元 — spec §4.3

    持有: W (权重), μ (激活), ε (局部误差)
    生成方向: 高层→低层, W 从 μ 预测 mu_below

    索引约定: Cell.pc_layers[0] = 最高层 (mu = Cell.mu)，
    pc_layers[-1] = 最底层 (epsilon = 观测级误差)。
    注意这与 spec 编号相反（spec layer 1 = 最靠近观测）。
    """

    def __init__(self, W: nn.Module, activation_fn: nn.Module | None,
                 in_features: int, out_features: int, operator_name: str):
        self.W = W
        self.activation_fn = activation_fn
        self.in_features = in_features
        self.out_features = out_features
        self.operator_name = operator_name
        self.mu = torch.zeros(in_features)
        self.epsilon = torch.zeros(out_features)
        self._mu_below: torch.Tensor | None = None

    def predict(self) -> torch.Tensor:
        """生成预测: activation(W(μ))"""
        out = self.W(self.mu)
        if self.activation_fn is not None:
            out = self.activation_fn(out)
        return out

    def compute_epsilon(self, mu_below: torch.Tensor):
        """计算局部误差 ε = mu_below - predict()"""
        self._mu_below = mu_below
        self.epsilon = mu_below - self.predict()

    def inference_grad(self, epsilon_above: torch.Tensor | None = None) -> torch.Tensor:
        """推理梯度: Wᵀε - ε_above — spec §4.3

        前置条件: 必须先调用 compute_epsilon()
        无激活 + 已注册算子 → 解析梯度（spec §4.2a）
        其他 → autograd fallback（spec §4.2b）
        """
        if self.activation_fn is None and self.operator_name in OPERATOR_REGISTRY:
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

    def learn(self, lr: float):
        """Hebbian 权重更新: ΔW = lr · ε · μᵀ — spec §4.3"""
        if isinstance(self.W, nn.Linear):
            with torch.no_grad():
                self.W.weight.data += lr * torch.outer(self.epsilon, self.mu)
        # 非 Linear 算子后续通过 OPERATOR_REGISTRY 扩展学习方法
```

- [ ] **Step 4: 运行测试确认全部通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_pc_layer.py -v'`
Expected: 11 tests PASS

- [ ] **Step 5: 运行全量测试确认无回归**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`
Expected: 82 tests PASS (71 existing + 11 new)

- [ ] **Step 6: 提交**

```bash
git add src/pc_layer.py tests/test_pc_layer.py
git commit -m "feat: 添加 PCLayer 分层预测编码单元 — spec §4.3"
```

---

### Task 2: Genome + Config 适配

**Files:**
- Modify: `src/genome.py:49-71` — `build_generative_model` 返回 `list[PCLayer]`
- Modify: `src/config.py:6-27` — 新增 3 个字段
- Modify: `tests/test_genome.py:33-59` — 适配返回类型

- [ ] **Step 1: 修改 test_genome.py 的 TestBuildGenerativeModel**

```python
# tests/test_genome.py — 替换 class TestBuildGenerativeModel 整体
class TestBuildGenerativeModel:
    def test_single_layer_linear(self):
        genome = copy.deepcopy(SEED_GENOME)
        pc_layers = build_generative_model(genome, obs_dim=16)
        assert isinstance(pc_layers, list)
        assert len(pc_layers) == 1
        assert pc_layers[0].in_features == 32  # genome.width
        assert pc_layers[0].out_features == 16  # obs_dim
        # 验证 predict 可工作
        pc_layers[0].mu = torch.randn(32)
        pred = pc_layers[0].predict()
        assert pred.shape == (16,)

    def test_multi_layer(self):
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8,
        )
        pc_layers = build_generative_model(genome, obs_dim=16)
        assert len(pc_layers) == 2
        assert pc_layers[0].in_features == 32
        assert pc_layers[0].out_features == 64
        assert pc_layers[0].activation_fn is not None  # tanh
        assert pc_layers[1].in_features == 64
        assert pc_layers[1].out_features == 16
        assert pc_layers[1].activation_fn is None  # none

    def test_obs_dim_override(self):
        """最后一层 out_features 被强制设为 obs_dim — spec §3.3"""
        genome = copy.deepcopy(SEED_GENOME)
        pc_layers = build_generative_model(genome, obs_dim=100)
        assert pc_layers[-1].out_features == 100
```

- [ ] **Step 2: 运行修改后的 test_genome.py 确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_genome.py::TestBuildGenerativeModel -v'`
Expected: FAIL — build_generative_model 仍返回 nn.Sequential

- [ ] **Step 3: 修改 build_generative_model 返回 list[PCLayer]**

将 `src/genome.py` 中的 `build_generative_model` 函数替换为：

```python
def build_generative_model(genome: Genome, obs_dim: int) -> list:
    """基因组 → PCLayer 列表（确定性映射）— spec §3.3"""
    from src.pc_layer import PCLayer
    # 维度推断 — spec §3.2
    genome.layers[-1].out_features = obs_dim
    genome.layers[0].in_features = genome.width
    for i in range(1, len(genome.layers)):
        genome.layers[i].in_features = genome.layers[i - 1].out_features
    # 构建 PCLayer 列表
    activation_map = {
        "tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU,
    }
    pc_layers = []
    for gene in genome.layers:
        entry = OPERATOR_REGISTRY[gene.operator]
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
    return pc_layers
```

- [ ] **Step 4: 修改 SystemConfig 添加新字段**

在 `src/config.py` 的 `SystemConfig` 中添加：

```python
    # 推理控制 — spec §10.1.1
    inference_mode: str = "jacobi"          # "jacobi" | "autonomous"
    # EXPAND 自适应阈值 — spec §5.1
    expand_warmup_min: int = 50             # warmup 最少方差样本数
    expand_z_threshold: float = 2.0         # Z 值
```

- [ ] **Step 5: 运行 test_genome.py 确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_genome.py -v'`
Expected: 10 tests PASS

- [ ] **Step 6: 运行 test_config.py 确认无回归**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_config.py -v'`
Expected: 3 tests PASS

注意: 此时 test_cell.py、test_system.py、test_integration.py 会失败（Cell 仍使用旧 W），这是预期行为。

- [ ] **Step 7: 提交**

```bash
git add src/genome.py src/config.py tests/test_genome.py
git commit -m "feat: build_generative_model 返回 list[PCLayer] + SystemConfig 新增推理/EXPAND 字段"
```

---

## Chunk 2: Core Refactoring

### Task 3: Cell 重构 — W → pc_layers

**Files:**
- Modify: `src/cell.py` — 整体重写
- Modify: `tests/test_cell.py` — 适配新 API

这是最大的变更。Cell 内部从 `self.W = nn.Sequential(...)` 改为 `self.pc_layers = list[PCLayer]`，mu/epsilon 改为 property，推理和学习都委托给 PCLayer。

- [ ] **Step 1: 修改 test_cell.py 适配新 API**

所有 `simple_cell.W[0]` 改为 `simple_cell.pc_layers[0].W`，`simple_cell.W(mu)` 改为 `simple_cell.predict()`。

```python
# tests/test_cell.py — 完整替换
"""测试标准 PC Cell — spec §2, §4"""
import torch
import pytest
from src.cell import Cell, CellState
from src.config import SystemConfig
from src.genome import SEED_GENOME, Genome, LayerGene
from src.receptor import Receptor, ObservationFrame
import copy


@pytest.fixture
def simple_cell():
    genome = copy.deepcopy(SEED_GENOME)
    receptor = Receptor(offset=0, length=16, stride=1)
    return Cell(genome=genome, receptor=receptor)


class TestCellCreation:
    def test_initial_state(self, simple_cell):
        assert simple_cell.state == CellState.ACTIVE
        assert simple_cell.mu.shape == (32,)  # genome.width
        assert simple_cell.parent is None
        assert len(simple_cell.children) == 0

    def test_pc_layers_built(self, simple_cell):
        """pc_layers 应从 genome 自动构建 — spec §2.1"""
        assert len(simple_cell.pc_layers) == 1
        pred = simple_cell.predict()
        assert pred.shape == (16,)  # receptor.output_dim


class TestInference:
    def test_single_step_updates_mu(self, simple_cell):
        """推理步应更新 μ — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        assert not torch.allclose(simple_cell.mu, mu_before)

    def test_inference_reduces_error(self, simple_cell):
        """多步推理应减小预测误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs, steps=1)
        err_1 = simple_cell.epsilon.norm().item()
        simple_cell.mu = torch.zeros(32)
        simple_cell.infer(obs, steps=20)
        err_20 = simple_cell.epsilon.norm().item()
        assert err_20 < err_1

    def test_inference_gradient_direction(self, simple_cell):
        """μ 更新方向应减小误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.mu = torch.zeros(32)
        simple_cell.infer(obs, steps=1)
        # 推理后误差应比零初始化时小
        err_after = simple_cell.epsilon.norm().item()
        simple_cell.mu = torch.zeros(32)
        observation = simple_cell.receptor.extract(obs)
        simple_cell._observation = observation
        simple_cell.compute_all_epsilons()
        err_before = simple_cell.epsilon.norm().item()
        assert err_after < err_before

    def test_compute_all_epsilons(self, simple_cell):
        """compute_all_epsilons 应设置所有层的 ε"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell._observation = simple_cell.receptor.extract(obs)
        simple_cell.compute_all_epsilons()
        assert simple_cell.epsilon.shape == (16,)
        assert simple_cell.epsilon.norm().item() > 0

    def test_update_all_mus(self, simple_cell):
        """update_all_mus 应更新所有层的 μ"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell._observation = simple_cell.receptor.extract(obs)
        simple_cell.compute_all_epsilons()
        mu_before = simple_cell.mu.clone()
        simple_cell.update_all_mus()
        assert not torch.allclose(simple_cell.mu, mu_before)


class TestLearning:
    def test_learn_updates_W(self, simple_cell):
        """学习应更新 W 权重 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs)
        w_before = simple_cell.pc_layers[0].W.weight.data.clone()
        simple_cell.learn()
        w_after = simple_cell.pc_layers[0].W.weight.data
        assert not torch.allclose(w_before, w_after)

    def test_learn_reduces_error_over_time(self, simple_cell):
        """重复学习应降低误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.ones(16) * 0.5, timestamp=0)
        errors = []
        for _ in range(50):
            simple_cell.infer(obs)
            errors.append(simple_cell.epsilon.norm().item())
            simple_cell.learn()
        assert errors[-1] < errors[0]

    def test_frozen_cell_no_learn(self, simple_cell):
        """冻结 Cell 不学习 — spec §4.4"""
        simple_cell.state = CellState.FROZEN
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs)
        w_before = simple_cell.pc_layers[0].W.weight.data.clone()
        simple_cell.learn()
        assert torch.allclose(w_before, simple_cell.pc_layers[0].W.weight.data)

    def test_frozen_cell_still_infers(self, simple_cell):
        """冻结 Cell 仍推理 — spec §4.4"""
        simple_cell.state = CellState.FROZEN
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        assert not torch.allclose(simple_cell.mu, mu_before)


class TestMultiLayerCell:
    def test_multi_layer_compute_all_epsilons(self):
        """多层 Cell 的 compute_all_epsilons 应设置所有层 ε"""
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell._observation = cell.receptor.extract(obs)
        cell.compute_all_epsilons()
        assert len(cell.pc_layers) == 2
        assert cell.pc_layers[0].epsilon.shape == (64,)
        assert cell.pc_layers[1].epsilon.shape == (16,)

    def test_multi_layer_update_all_mus(self):
        """多层 Cell 的 update_all_mus 应更新所有层 μ"""
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="none"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8, inference_alpha=0.1,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell._observation = cell.receptor.extract(obs)
        cell.compute_all_epsilons()
        mu0_before = cell.pc_layers[0].mu.clone()
        mu1_before = cell.pc_layers[1].mu.clone()
        cell.update_all_mus()
        assert not torch.allclose(cell.pc_layers[0].mu, mu0_before)
        assert not torch.allclose(cell.pc_layers[1].mu, mu1_before)


class TestPIBandwidth:
    def test_public_representation(self, simple_cell):
        """公开表征 = μ[:pi_bandwidth] — spec §4.5"""
        pub = simple_cell.public_mu()
        assert pub.shape == (8,)
        assert torch.allclose(pub, simple_cell.mu[:8])
```

- [ ] **Step 2: 运行 test_cell.py 确认失败（Cell 仍用旧 W）**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_cell.py -v'`
Expected: FAIL — Cell 无 pc_layers 属性

- [ ] **Step 3: 重写 cell.py**

```python
# src/cell.py — 完整替换
"""标准预测编码 Cell — spec §2, §4"""
from __future__ import annotations
from collections import deque
from enum import Enum, auto

import torch
import torch.nn as nn

from src.genome import Genome, build_generative_model, mutate_numeric, mutate_structure
from src.receptor import Receptor, ObservationFrame
from src.operators import OPERATOR_REGISTRY
import src.operators.linear  # noqa: F401


class CellState(Enum):
    ACTIVE = auto()
    FROZEN = auto()


class Cell:
    """标准 PC Cell — spec §2.1

    核心行为: predict→compare→adapt
    推理: 迭代调整各层 μₙ 最小化 ||μₙ₋₁ - Wₙ(μₙ)||²
    学习: ΔWₙ = lr · εₙ · μₙᵀ（逐层 Hebbian）
    """

    def __init__(self, genome: Genome, receptor: Receptor | None,
                 meta_learner=None):
        self.genome = genome
        self.receptor = receptor
        self.meta_learner = meta_learner

        # 计算核心 — spec §2.1: 分层 PC 单元栈
        obs_dim = receptor.output_dim if receptor else genome.width
        self.pc_layers = build_generative_model(genome, obs_dim)

        # 层级关系
        self.children: list[Cell] = []
        self.peers: list = []  # list[Link]
        self.parent: Cell | None = None

        # 自监控
        self.error_history: deque[float] = deque(maxlen=200)
        self.fm_balance: float = 0.0
        self.state = CellState.ACTIVE

        # EXPAND 自适应 warmup — spec §5.1
        self._warmup_variances: list[float] = []
        self._baseline_mean: float | None = None
        self._baseline_std: float | None = None
        self._warmup_done: bool = False

        # 内部缓存
        self._observation: torch.Tensor | None = None

    @property
    def mu(self) -> torch.Tensor:
        """最高层 μ — spec §2.1 对外接口"""
        return self.pc_layers[0].mu

    @mu.setter
    def mu(self, value: torch.Tensor):
        self.pc_layers[0].mu = value

    @property
    def epsilon(self) -> torch.Tensor:
        """最底层 ε（observation 级误差）— spec §2.1 对外接口"""
        return self.pc_layers[-1].epsilon

    def public_mu(self) -> torch.Tensor:
        """公开表征 μ[:pi_bandwidth] — spec §4.5"""
        return self.mu[:self.genome.pi_bandwidth]

    def compute_all_epsilons(self):
        """计算所有层的 εₙ — Jacobi Phase A 原语"""
        N = len(self.pc_layers)
        for i in range(N):
            if i < N - 1:
                mu_below = self.pc_layers[i + 1].mu
            else:
                mu_below = self._observation
            self.pc_layers[i].compute_epsilon(mu_below)

    def update_all_mus(self, top_down: torch.Tensor | None = None):
        """更新所有层的 μₙ — Jacobi Phase B 原语

        Args:
            top_down: 来自 parent Cell 的 top-down 信号（作用于最高层）
        """
        alpha = self.genome.inference_alpha
        N = len(self.pc_layers)
        for i in range(N):
            if i == 0:
                epsilon_above = top_down
            else:
                epsilon_above = self.pc_layers[i - 1].epsilon
            grad = self.pc_layers[i].inference_grad(epsilon_above)
            self.pc_layers[i].mu = (self.pc_layers[i].mu + alpha * grad).detach()

    def infer(self, obs: ObservationFrame | None = None,
              steps: int | None = None,
              observation: torch.Tensor | None = None,
              top_down: torch.Tensor | None = None):
        """完整推理循环 — spec §4.1

        Autonomous 模式和单 Cell 测试调用此方法。
        Jacobi 模式不调用此方法，由 System 调用单步原语。
        """
        if steps is None:
            steps = self.genome.inference_steps
        # 确定 observation
        if observation is not None:
            self._observation = observation
        elif obs is not None and self.receptor is not None:
            self._observation = self.receptor.extract(obs)
        elif self._observation is None:
            return
        for _ in range(steps):
            self.compute_all_epsilons()
            self.update_all_mus(top_down=top_down)

    def learn(self):
        """学习阶段: 每个 PCLayer 独立 Hebbian 更新 — spec §4.3"""
        if self.state == CellState.FROZEN:
            return
        if self._observation is None:
            return
        for layer in self.pc_layers:
            layer.learn(lr=self.genome.lr)

    def predict(self) -> torch.Tensor:
        """最底层的生成预测（对 observation 的预测）"""
        return self.pc_layers[-1].predict()

    def record_error(self):
        """记录误差到历史"""
        err = self.epsilon.norm().item()
        self.error_history.append(err)

    def _rebuild_pc_layers(self):
        """当 receptor 变化后重建 pc_layers — spec §5.6"""
        obs_dim = self.receptor.output_dim if self.receptor else self.genome.width
        return build_generative_model(self.genome, obs_dim)

    def child_offset(self, child: Cell) -> int:
        """child 在本 Cell observation 拼接中的起始偏移 — spec §10.1.1"""
        offset = 0
        for c in self.children:
            if c is child:
                return offset
            offset += c.genome.pi_bandwidth
        raise ValueError("child not found")
```

- [ ] **Step 4: 运行 test_cell.py 确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_cell.py -v'`
Expected: 14 tests PASS

- [ ] **Step 5: 运行 test_pc_layer.py + test_genome.py 确认无回归**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_pc_layer.py tests/test_genome.py tests/test_cell.py -v'`
Expected: 35 tests PASS (11+10+14)

- [ ] **Step 6: 提交**

```bash
git add src/cell.py tests/test_cell.py
git commit -m "refactor: Cell W→pc_layers 分层 PC 重构 — spec §2.1, §4.3"
```

---

### Task 4: Link 更新 — 分离 exchange/learn

**Files:**
- Modify: `src/link.py` — 新增 `learn()` 方法
- Modify: `tests/test_link.py` — 新增 `learn()` 测试

- [ ] **Step 1: 在 test_link.py 添加 learn() 测试**

在 `TestLinkLearning` 类末尾添加：

```python
    def test_learn_updates_weights(self):
        """learn() 仅更新权重不修改 μ — spec §9.2"""
        link = Link(LinkGenome(bandwidth=8, coupling=0.1))
        mu_a = torch.randn(32)
        mu_b = torch.randn(32)
        mu_a_orig = mu_a.clone()
        mu_b_orig = mu_b.clone()
        w_before = link.W_ab.weight.data.clone()
        link.learn(mu_a, mu_b, lr=0.01)
        # 权重应变化
        assert not torch.allclose(w_before, link.W_ab.weight.data)
        # μ 不应变化（learn 不修改 μ）
        assert torch.allclose(mu_a, mu_a_orig)
        assert torch.allclose(mu_b, mu_b_orig)

    def test_learn_no_autograd(self):
        """learn() 不使用 autograd 且确实更新权重"""
        link = Link(LinkGenome(bandwidth=8))
        mu_a = torch.randn(32)
        mu_b = torch.randn(32)
        w_before = link.W_ab.weight.data.clone()
        prev = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        try:
            link.learn(mu_a, mu_b)
        finally:
            torch.set_grad_enabled(prev)
        # 权重应已更新
        assert not torch.allclose(w_before, link.W_ab.weight.data)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_link.py::TestLinkLearning -v'`
Expected: FAIL — Link 无 `learn` 方法

- [ ] **Step 3: 在 link.py 添加 learn() 方法**

在 `Link` 类的 `exchange_and_learn` 方法之后添加：

```python
    def learn(self, mu_a: torch.Tensor, mu_b: torch.Tensor,
              lr: float = 0.001):
        """仅更新预测权重，不修改 μ — Phase 3 学习阶段

        与 exchange_and_learn 的区别: 不修改 mu，仅更新 W_ab/W_ba。
        System.step() Phase 2C 调用 exchange()，Phase 3 调用 learn()。
        """
        bw = self.genome.bandwidth
        mu_a_pub = mu_a[:bw]
        mu_b_pub = mu_b[:bw]
        with torch.no_grad():
            pred_ab = self.W_ab(mu_a_pub)
            pred_ba = self.W_ba(mu_b_pub)
            eps_ab = mu_b_pub - pred_ab
            eps_ba = mu_a_pub - pred_ba
            self.W_ab.weight.data += lr * torch.outer(eps_ab, mu_a_pub)
            self.W_ba.weight.data += lr * torch.outer(eps_ba, mu_b_pub)
```

- [ ] **Step 4: 运行 test_link.py 确认全部通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_link.py -v'`
Expected: 7 tests PASS (5 existing + 2 new)

- [ ] **Step 5: 提交**

```bash
git add src/link.py tests/test_link.py
git commit -m "feat: Link 新增 learn() 方法 — 分离 exchange/learn — spec §9.2"
```

---

## Chunk 3: System Integration

### Task 5: System 重构 — 双模式推理 + Link 集成 + 自适应 EXPAND

**Files:**
- Modify: `src/system.py` — 整体重写
- Modify: `tests/test_system.py` — 适配 + 新增测试

这是第二大变更。System.step() 重构为五阶段，推理支持 Jacobi/Autonomous 双模式，Link 集成到推理和学习阶段，EXPAND 改为自适应 Z·σ 阈值。

- [ ] **Step 1: 重写 test_system.py**

```python
# tests/test_system.py — 完整替换
"""测试 System 运行循环 — spec §10, §5"""
import torch
import pytest
from src.system import System
from src.config import SystemConfig
from src.receptor import ObservationFrame


class TestSystemCreation:
    def test_seed_system(self):
        """系统从种子 Cell 开始 — spec §5.2"""
        sys = System(obs_dim=16)
        assert len(sys.cells) == 1
        assert sys.step_count == 0

    def test_custom_config(self):
        cfg = SystemConfig(meta_enabled=False, max_cells=10)
        sys = System(obs_dim=16, config=cfg)
        assert sys.config.meta_enabled is False


class TestRunLoop:
    def test_single_step(self):
        """单步运行不崩溃 — spec §10.1"""
        sys = System(obs_dim=16)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert sys.step_count == 1

    def test_multi_step_reduces_error(self):
        """多步运行应降低预测误差"""
        sys = System(obs_dim=16)
        signal = torch.randn(16)
        errors = []
        for t in range(100):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
            root = sys.cells[0]
            errors.append(root.epsilon.norm().item())
        assert errors[-1] < errors[0]


class TestDualModeInference:
    def test_jacobi_mode(self):
        """Jacobi 模式基本运行 — spec §10.1.1"""
        cfg = SystemConfig(inference_mode="jacobi")
        sys = System(obs_dim=16, config=cfg)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert sys.step_count == 1

    def test_autonomous_mode(self):
        """Autonomous 模式基本运行 — spec §10.1.1"""
        cfg = SystemConfig(inference_mode="autonomous")
        sys = System(obs_dim=16, config=cfg)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert sys.step_count == 1

    def test_jacobi_autonomous_single_cell_consistent(self):
        """单 Cell 场景: Jacobi 与 Autonomous 结果一致"""
        import copy
        from src.genome import SEED_GENOME
        signal = torch.randn(16)

        # Jacobi
        cfg_j = SystemConfig(inference_mode="jacobi", max_inference_steps=5)
        sys_j = System(obs_dim=16, config=cfg_j)
        for t in range(50):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys_j.step(obs)
        err_j = sys_j.cells[0].epsilon.norm().item()

        # Autonomous
        cfg_a = SystemConfig(inference_mode="autonomous")
        sys_a = System(obs_dim=16, config=cfg_a)
        for t in range(50):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys_a.step(obs)
        err_a = sys_a.cells[0].epsilon.norm().item()

        # 两者误差量级应相近（不要求精确相等，因推理步数/模式不同）
        assert abs(err_j - err_a) / max(err_j, err_a, 1e-6) < 0.5


class TestLinkIntegration:
    def test_link_exchange_in_step(self):
        """Link exchange 在 step() 中生效 — spec §9.2"""
        cfg = SystemConfig(inference_mode="jacobi", max_cells=10,
                           expand_warmup_min=5, expand_z_threshold=0.5)
        sys = System(obs_dim=16, config=cfg)
        # 手动创建第二个 Cell 和 Link
        root = sys.cells[0]
        from src.cell import Cell
        from src.genome import mutate_numeric
        from src.link import Link, LinkGenome
        from src.receptor import Receptor
        child_genome = mutate_numeric(root.genome)
        child = Cell(genome=child_genome, receptor=Receptor(0, 8, 1))
        bw = min(root.genome.pi_bandwidth, child.genome.pi_bandwidth)
        link = Link(LinkGenome(bandwidth=bw))
        root.peers.append(link)
        child.peers.append(link)
        sys.cells.append(child)
        sys.link_endpoints.append((link, root, child))

        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        # Link 应有流量记录
        assert len(link.flow_ab) > 0 or len(link.flow_ba) > 0


class TestAdaptiveExpand:
    def test_no_expand_during_warmup(self):
        """Warmup 期间不触发 EXPAND — spec §5.1"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=50)
        sys = System(obs_dim=16, config=cfg)
        root = sys.cells[0]
        # 注入少量误差（不够 warmup）
        for i in range(30):
            root.error_history.append(1.0 + (i % 2) * 2.0)
        sys._structure_decisions()
        assert len(sys.cells) == 1, "Warmup 期间不应 EXPAND"

    def test_expand_after_warmup(self):
        """Warmup 完成后高方差应触发 EXPAND — spec §5.1"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=10,
                           expand_z_threshold=1.0)
        sys = System(obs_dim=16, config=cfg)
        root = sys.cells[0]
        # Phase 1: 低方差填充 warmup（30 步 = 20 步开始收集 + 10 个方差样本）
        for i in range(30):
            root.error_history.append(1.0)
            sys._structure_decisions()
        assert root._warmup_done, "低方差应完成 warmup"
        assert len(sys.cells) == 1, "低方差不应触发 EXPAND"

        # Phase 2: 注入高方差
        for i in range(25):
            err = 1.0 + (i % 2) * 10.0  # 高方差
            root.error_history.append(err)
            sys._structure_decisions()
        assert len(sys.cells) > 1, "高方差应触发 EXPAND"

    def test_expand_creates_link_endpoint(self):
        """EXPAND 应创建 Link 并记录 endpoint"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=5,
                           expand_z_threshold=0.5)
        sys = System(obs_dim=16, config=cfg)
        root = sys.cells[0]
        # 快速完成 warmup + 触发
        for i in range(25):
            root.error_history.append(1.0)
            sys._structure_decisions()
        for i in range(10):
            root.error_history.append(1.0 + (i % 2) * 20.0)
            sys._structure_decisions()
        if len(sys.cells) > 1:
            assert len(sys.link_endpoints) > 0
            link, cell_a, cell_b = sys.link_endpoints[0]
            assert cell_a is root

    def test_expand_no_crash_in_loop(self):
        """多步运行含自适应生长决策不崩溃"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=10,
                           expand_z_threshold=1.0)
        sys = System(obs_dim=16, config=cfg)
        for t in range(200):
            signal = torch.randn(16) * (1 + t % 2)
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        assert len(sys.cells) >= 1
```

- [ ] **Step 2: 运行 test_system.py 确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'`
Expected: FAIL — System 无新方法

- [ ] **Step 3: 重写 system.py**

```python
# src/system.py — 完整替换
"""系统运行循环 + 结构决策 — spec §10, §5"""
from __future__ import annotations

import torch

from src.cell import Cell, CellState
from src.config import SystemConfig
from src.genome import SEED_GENOME, mutate_numeric
from src.receptor import Receptor, ObservationFrame
from src.evaluation import compute_fm
from src.link import Link, LinkGenome


class System:
    """SEIA 系统 — 管理 Cell 集合的运行循环

    单步五阶段: 感受→推理→学习→元学习→结构决策 — spec §10.1
    推理支持 Jacobi（同步）和 Autonomous（异步）双模式 — spec §10.1.1
    """

    def __init__(self, obs_dim: int, config: SystemConfig | None = None,
                 seed_genome=None):
        import copy
        self.config = config or SystemConfig()
        self.obs_dim = obs_dim
        self.step_count = 0

        # 种子 Cell — spec §5.2
        genome = copy.deepcopy(seed_genome or SEED_GENOME)
        receptor = Receptor(offset=0, length=obs_dim, stride=1)
        seed = Cell(genome=genome, receptor=receptor)
        self.cells: list[Cell] = [seed]
        self.link_endpoints: list[tuple[Link, Cell, Cell]] = []

    def step(self, obs: ObservationFrame):
        """单步五阶段 — spec §10.1"""
        # Phase 2: 推理（含 Phase 1 感受）— spec §10.1.1
        if self.config.inference_mode == "jacobi":
            self._infer_jacobi(obs)
        else:
            self._infer_autonomous(obs)

        # Phase 3: 学习 — 所有 ACTIVE Cell + Link
        for cell in self.cells:
            if cell.state == CellState.ACTIVE:
                cell.learn()
            cell.record_error()
        for link, cell_a, cell_b in self.link_endpoints:
            link.learn(cell_a.mu, cell_b.mu, lr=cell_a.genome.lr)

        # Phase 4: 元学习（预留）

        # Phase 5: 结构决策
        self._structure_decisions()

        self.step_count += 1

    def _infer_jacobi(self, obs: ObservationFrame):
        """Jacobi 模式推理 — spec §10.1.1 模式 A

        μ_old 快照保证顺序无关。
        """
        # Phase 1: 叶子 Cell 感受
        for cell in self.cells:
            if cell.receptor is not None:
                cell._observation = cell.receptor.extract(obs)

        for t in range(self.config.max_inference_steps):
            # 快照所有 Cell 的最高层 μ
            mu_old = {id(cell): cell.mu.clone() for cell in self.cells}

            # Phase A: 协调者更新 observation + 所有 Cell 计算 ε
            for cell in self.cells:
                if cell.children:
                    cell._observation = torch.cat([
                        mu_old[id(c)][:c.genome.pi_bandwidth]
                        for c in cell.children
                    ])
                cell.compute_all_epsilons()

            # Phase B: 更新所有 μ
            for cell in self.cells:
                top_down = None
                if cell.parent is not None:
                    parent = cell.parent
                    bw = cell.genome.pi_bandwidth
                    offset = parent.child_offset(cell)
                    top_down = torch.zeros(cell.genome.width)
                    top_down[:bw] = parent.epsilon[offset:offset + bw]
                # 恢复为快照值再更新（Jacobi 语义）
                cell.mu = mu_old[id(cell)]
                cell.update_all_mus(top_down=top_down)

            # Phase C: Peer Link 交换
            for link, cell_a, cell_b in self.link_endpoints:
                bw = link.genome.bandwidth
                mu_a_new, mu_b_new = link.exchange(
                    mu_old[id(cell_a)], mu_old[id(cell_b)])
                cell_a.mu[:bw] = mu_a_new[:bw]
                cell_b.mu[:bw] = mu_b_new[:bw]

            # 收敛判定
            max_change = max(
                (cell.mu - mu_old[id(cell)]).norm().item()
                for cell in self.cells
            )
            if max_change < self.config.convergence_threshold:
                break

    def _infer_autonomous(self, obs: ObservationFrame):
        """Autonomous 模式推理 — spec §10.1.1 模式 B

        每个 Cell 独立运行完整推理循环，无全局同步。
        """
        for cell in self.cells:
            if cell.receptor is not None:
                cell.infer(obs, steps=cell.genome.inference_steps)
            elif cell.children:
                child_obs = torch.cat([
                    c.public_mu() for c in cell.children
                ])
                cell.infer(observation=child_obs,
                           steps=cell.genome.inference_steps)

        # 推理后一次 peer 交换
        for link, cell_a, cell_b in self.link_endpoints:
            bw = link.genome.bandwidth
            mu_a_new, mu_b_new = link.exchange(cell_a.mu, cell_b.mu)
            cell_a.mu[:bw] = mu_a_new[:bw]
            cell_b.mu[:bw] = mu_b_new[:bw]

    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5"""
        if len(self.cells) >= self.config.max_cells:
            return

        new_cells = []
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            if self._check_expand_adaptive(cell):
                if cell.receptor is not None and cell.receptor.length > 1:
                    child = self._expand(cell)
                    if child:
                        new_cells.append(child)

        self.cells.extend(new_cells)

    def _check_expand_adaptive(self, cell: Cell) -> bool:
        """自适应 EXPAND 阈值检查 — spec §5.1

        Warmup 期收集方差样本，建立基线后用 Z·σ 判定。
        """
        if len(cell.error_history) < 20:
            return False

        recent = list(cell.error_history)[-20:]
        variance = torch.tensor(recent).var().item()

        if not cell._warmup_done:
            cell._warmup_variances.append(variance)
            n = len(cell._warmup_variances)
            if n >= self.config.expand_warmup_min:
                cv_window = min(n, 10)  # 最多取 10 个样本
                recent_vars = cell._warmup_variances[-cv_window:]
                mean_v = sum(recent_vars) / len(recent_vars)
                if mean_v < 1e-6:
                    # Fallback: 数据极简单
                    cell._warmup_done = True
                else:
                    std_v = (sum((v - mean_v) ** 2
                                for v in recent_vars) / len(recent_vars)) ** 0.5
                    cv = std_v / mean_v if mean_v > 0 else float('inf')
                    if cv < 0.2:
                        cell._warmup_done = True
                if cell._warmup_done:
                    all_vars = cell._warmup_variances
                    cell._baseline_mean = sum(all_vars) / len(all_vars)
                    cell._baseline_std = (sum(
                        (v - cell._baseline_mean) ** 2
                        for v in all_vars) / len(all_vars)) ** 0.5
            return False

        # Warmup 完成 — 检查阈值
        threshold = (cell._baseline_mean +
                     self.config.expand_z_threshold * cell._baseline_std)
        return variance > threshold

    def _expand(self, cell: Cell) -> Cell | None:
        """EXPAND 分裂 — spec §5.1, §5.6"""
        if cell.receptor is None or cell.receptor.length <= 1:
            return None
        mother_receptor, child_receptor = cell.receptor.split()
        cell.receptor = mother_receptor
        cell.pc_layers = cell._rebuild_pc_layers()

        child_genome = mutate_numeric(cell.genome)
        child = Cell(genome=child_genome, receptor=child_receptor)

        # 建立 peer Link
        bw = min(cell.genome.pi_bandwidth, child.genome.pi_bandwidth)
        link = Link(LinkGenome(bandwidth=bw))
        cell.peers.append(link)
        child.peers.append(link)
        self.link_endpoints.append((link, cell, child))

        return child

    def predict(self) -> torch.Tensor:
        """获取 root Cell 的当前预测重建"""
        root = self.cells[0]
        return root.predict()
```

- [ ] **Step 4: 运行 test_system.py 确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'`
Expected: 12 tests PASS

- [ ] **Step 5: 运行全量测试（除 test_integration 外）**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v --ignore=tests/test_integration.py'`
Expected: ~70+ tests PASS

注意: test_integration.py 可能仍失败（W 访问方式变化），在 Task 6 处理。

- [ ] **Step 6: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "refactor: System 双模式推理 + Link 集成 + 自适应 EXPAND — spec §10.1.1, §5.1, §9.2"
```

---

### Task 6: Integration + 实验更新

**Files:**
- Modify: `src/__init__.py` — 导出 PCLayer
- Modify: `tests/test_integration.py` — 适配 W→pc_layers
- Modify: `experiments/step30_v2_mnist.py` — 适配新 API

- [ ] **Step 1: 修改 __init__.py 导出 PCLayer**

在 `src/__init__.py` 的导出列表中添加：

```python
from src.pc_layer import PCLayer
```

并在 `__all__` 中添加 `"PCLayer"`。

- [ ] **Step 2: 修改 test_integration.py 适配新 API**

```python
# tests/test_integration.py — 完整替换
"""Phase A 集成测试: 单 Cell PC 循环端到端验证"""
import torch
import pytest
from src.cell import Cell, CellState
from src.genome import SEED_GENOME, Genome, LayerGene
from src.receptor import Receptor, ObservationFrame
from src.config import SystemConfig
import copy


class TestSingleCellPCCycle:
    def test_learn_constant_signal(self):
        """单 Cell 学习恒定信号: 误差应收敛到零附近"""
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="none")],
            width=32, pi_bandwidth=8, lr=0.01, inference_steps=10,
            inference_alpha=0.1,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        signal = torch.randn(16)
        obs = ObservationFrame(raw=signal, timestamp=0)

        errors = []
        for step in range(200):
            cell.mu = torch.zeros(32)
            cell.infer(obs)
            cell.record_error()
            cell.learn()
            errors.append(cell.epsilon.norm().item())

        assert errors[-1] < errors[0] * 0.1

    def test_pc_inference_converges(self):
        """推理迭代应收敛（μ 变化量递减）"""
        genome = copy.deepcopy(SEED_GENOME)
        genome.inference_steps = 1
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)

        cell.mu = torch.zeros(32)
        changes = []
        for _ in range(30):
            mu_old = cell.mu.clone()
            cell.infer(obs, steps=1)
            changes.append((cell.mu - mu_old).norm().item())
        assert changes[-1] < changes[0]

    def test_multi_layer_cell(self):
        """多层生成模型 Cell 也能学习"""
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8, lr=0.005,
            inference_steps=15, inference_alpha=0.05,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        signal = torch.randn(16)
        obs = ObservationFrame(raw=signal, timestamp=0)

        errors = []
        for _ in range(300):
            cell.mu = torch.zeros(32)
            cell.infer(obs)
            cell.learn()
            errors.append(cell.epsilon.norm().item())
        assert errors[-1] < errors[0] * 0.5

    def test_genome_mutation_produces_working_cell(self):
        """变异后的基因组仍能构建可工作的 Cell"""
        from src.genome import mutate_numeric
        parent_genome = copy.deepcopy(SEED_GENOME)
        child_genome = mutate_numeric(parent_genome)
        cell = Cell(genome=child_genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell.infer(obs)
        cell.learn()
```

- [ ] **Step 3: 修改 experiments/step30_v2_mnist.py 适配新 API**

```python
# experiments/step30_v2_mnist.py — 完整替换
"""Step 30: SEIA v2 MNIST 端到端验证

成功标准:
- MNIST ≥ 80%

使用 MNISTGenerator 流式 API（step() 返回 input_frame, target_frame）。
MNISTGenerator 已处理帧构造（784 像素 + 10 one-hot = 794 维），
不需要 ImageAdapter。
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.system import System
from src.config import SystemConfig
from src.data import MNISTGenerator
from src.receptor import ObservationFrame


def run_experiment():
    config = SystemConfig(
        meta_enabled=False,
        max_cells=50,
        inference_mode="jacobi",
        expand_warmup_min=30,
        expand_z_threshold=2.0,
    )
    obs_dim = 794  # 784 pixels + 10 one-hot

    system = System(obs_dim=obs_dim, config=config)

    gen = MNISTGenerator(
        perception_width=784,
        semantic_width=10,
        block_size=100,
        train=True,
        data_root="/tmp/mnist",
        input_semantic_dropout=1.0,
    )

    # 训练
    print("=== 训练 ===")
    for epoch in range(5):
        correct = 0
        total = 0
        for i in range(1000):
            input_frame, target_frame = gen.step()
            obs = ObservationFrame(raw=target_frame, timestamp=epoch * 1000 + i)
            system.step(obs)

            root = system.cells[0]
            pred = root.predict()
            pred_label = pred[-10:].argmax().item()
            true_label = target_frame[-10:].argmax().item()
            if pred_label == true_label:
                correct += 1
            total += 1

        acc = correct / total * 100
        print(f"Epoch {epoch}: acc={acc:.1f}%, cells={len(system.cells)}")

    # 测试
    print("\n=== 测试 ===")
    test_gen = MNISTGenerator(
        perception_width=784,
        semantic_width=10,
        block_size=100,
        train=False,
        data_root="/tmp/mnist",
        input_semantic_dropout=1.0,
    )
    correct = 0
    total = 200
    for i in range(total):
        input_frame, target_frame = test_gen.step()
        obs = ObservationFrame(raw=input_frame, timestamp=10000 + i)
        root = system.cells[0]
        root.infer(obs, steps=20)
        pred = root.predict()
        pred_label = pred[-10:].argmax().item()
        true_label = target_frame[-10:].argmax().item()
        if pred_label == true_label:
            correct += 1

    acc = correct / total * 100
    print(f"测试准确率: {acc:.1f}%")
    print(f"目标: ≥80%")
    return acc


if __name__ == "__main__":
    run_experiment()
```

- [ ] **Step 4: 运行全量测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`
Expected: ~82+ tests PASS（71 旧测试适配 + 11 新 PCLayer + 新 system/link 测试）

- [ ] **Step 5: 提交**

```bash
git add src/__init__.py tests/test_integration.py experiments/step30_v2_mnist.py
git commit -m "chore: 适配 integration 测试 + MNIST 实验到 PCLayer 架构"
```

- [ ] **Step 6: 运行最终全量回归测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v --tb=short'`
Expected: ALL PASS

---

## 成功标准

1. 所有新旧测试通过（目标 ~87+ 测试）
2. 单层 Cell 行为与旧实现等价（test_learn_constant_signal 误差下降率不退化）
3. 多层 Cell 学习路径不使用 autograd（test_learn_no_autograd 通过）
4. Jacobi 和 Autonomous 单 Cell 场景结果相近（test_jacobi_autonomous_single_cell_consistent）
5. Link exchange 和 learn 分离工作（test_link_exchange_in_step + test_learn_updates_weights）
6. 自适应 EXPAND warmup→触发流程正确（test_expand_after_warmup）

## 已知简化

- **Per-Cell 推理步数限制**: 当前实现中所有 Cell 参与所有 Jacobi 迭代步。Spec 允许 per-Cell 提前收敛（genome.inference_steps 后停止），后续可优化。
- **Link 学习率**: 使用 cell_a.genome.lr，后续可改为独立配置或 MetaLearner 调控。
- **非 Linear 算子的 PCLayer.learn()**: 当前仅支持 nn.Linear 的 Hebbian 更新，非 Linear 算子可通过扩展 OPERATOR_REGISTRY 支持。
