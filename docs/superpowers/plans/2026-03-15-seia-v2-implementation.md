# SEIA v2 实现计划：标准预测编码 + 混合进化

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 SEIA 架构从 encoder-decoder + Tissue 网格重写为标准预测编码 + 层级 Cell + 混合进化，突破 CIFAR-10 ~21% 天花板。

**Architecture:** 标准 PC Cell（迭代推理 μ + Hebbian 学习 W）取代 encoder-decoder。Genome 描述所有可演化参数和结构。三种生长信号（EXPAND/DEEPEN/COORDINATE）实现自底向上层级涌现。混合进化：预设算子 + 自演化结构通过 FM 竞争。

**Tech Stack:** Python 3.10+, PyTorch 2.7.1, pytest

**Spec:** `docs/spec.md` (v5.0) — 12 章完整设计
**Design Doc:** `docs/superpowers/specs/2026-03-15-seia-v2-architecture-design.md` — 含迁移路径 §13

**运行环境:** `bash -c 'source /root/gaojian/seia_env/enable && <命令>'`

---

## 文件结构

### 归档（v1 代码移入 `src/v1_archive/`，测试移入 `tests/v1_archive/`）

| v1 文件 | 处置 |
|---------|------|
| `src/cell.py` | 归档 → `src/v1_archive/cell.py` |
| `src/tissue.py` | 归档 → `src/v1_archive/tissue.py` |
| `src/tiler.py` | 归档 → `src/v1_archive/tiler.py` |
| `src/link.py` | 归档 → `src/v1_archive/link.py` |
| `src/config.py` | 归档 → `src/v1_archive/config.py` |
| `src/library.py` | 归档 → `src/v1_archive/library.py` |
| `src/adversarial_encoder.py` | 归档 → `src/v1_archive/adversarial_encoder.py` |
| `src/serializer.py` | 归档 → `src/v1_archive/serializer.py` |
| `tests/test_*.py` (全部) | 归档 → `tests/v1_archive/` |

### 保留（不动）
| 文件 | 理由 |
|------|------|
| `src/data.py` | 数据生成器，v2 直接复用 |
| `src/__init__.py` | 重写公开 API |

### 新建（v2 架构）

```
src/
├── config.py              # SystemConfig + SeedGenome + PARAM_CONSTRAINTS
├── genome.py              # Genome + LayerGene + build_generative_model + 变异
├── receptor.py            # Receptor + ObservationFrame
├── cell.py                # 标准 PC Cell（推理+学习+冻结）
├── link.py                # Link（双向预测通道 + LinkGenome + 生命周期）
├── evaluation.py          # FM + SI + AP 三维评价
├── system.py              # System（运行循环 + 生长/冻结/淘汰决策）
├── library.py             # OperatorLibrary（预设+归档）
├── meta.py                # MetaLearner（可关闭）
├── operators/
│   ├── __init__.py        # OPERATOR_REGISTRY + OperatorEntry
│   ├── linear.py          # Linear 算子 + 解析推理梯度
│   ├── conv.py            # Conv1d/Conv2d 算子
│   └── attention.py       # SelfAttention 算子（Phase E）
├── adapters/
│   ├── __init__.py
│   ├── image.py           # 图像→1D 展平适配器
│   ├── sequence.py        # 时间序列适配器（复用 serializer 逻辑）
│   └── sensor.py          # 传感器数据适配器（后续扩展）
├── data.py                # 保留
├── __init__.py            # 重写
└── v1_archive/            # v1 代码归档
```

```
tests/
├── test_config.py
├── test_genome.py
├── test_operators.py
├── test_receptor.py
├── test_cell.py
├── test_link.py
├── test_evaluation.py
├── test_system.py
├── test_library.py
├── test_meta.py
├── test_adapters.py
├── test_integration.py
└── v1_archive/            # v1 测试归档
```

---

## Chunk 1: 归档 + 基础设施（Phase A 前置）

### Task 0: 归档 v1 代码

**Files:**
- Move: `src/*.py` (除 data.py, __init__.py) → `src/v1_archive/`
- Move: `tests/test_*.py` → `tests/v1_archive/`
- Create: `src/v1_archive/__init__.py` (空文件)
- Create: `tests/v1_archive/__init__.py` (空文件)
- Create: `src/operators/__init__.py`
- Create: `src/adapters/__init__.py`

- [ ] **Step 1: 创建归档目录**
```bash
mkdir -p src/v1_archive tests/v1_archive src/operators src/adapters
```

- [ ] **Step 2: 归档 v1 源码**
```bash
git mv src/cell.py src/v1_archive/
git mv src/tissue.py src/v1_archive/
git mv src/tiler.py src/v1_archive/
git mv src/link.py src/v1_archive/
git mv src/config.py src/v1_archive/
git mv src/library.py src/v1_archive/
git mv src/adversarial_encoder.py src/v1_archive/
git mv src/serializer.py src/v1_archive/
```

- [ ] **Step 3: 归档 v1 测试**
```bash
git mv tests/test_cell.py tests/v1_archive/
git mv tests/test_tissue.py tests/v1_archive/
git mv tests/test_link.py tests/v1_archive/
git mv tests/test_tiler.py tests/v1_archive/
git mv tests/test_data.py tests/v1_archive/
git mv tests/test_library.py tests/v1_archive/
git mv tests/test_adversarial_unit.py tests/v1_archive/
git mv tests/test_integration.py tests/v1_archive/
```

- [ ] **Step 4: 创建空 __init__ 文件**
```bash
touch src/v1_archive/__init__.py tests/v1_archive/__init__.py src/operators/__init__.py src/adapters/__init__.py
```

- [ ] **Step 5: 清空 src/__init__.py 为占位**

重写 `src/__init__.py`：
```python
"""SEIA v2 — 标准预测编码 + 混合进化架构"""
# 模块逐步在后续 Task 中注册
```

- [ ] **Step 6: 提交**
```bash
git add -A
git commit -m "归档 v1 代码：src/v1_archive/ + tests/v1_archive/"
```

---

### Task 1: SystemConfig + SeedGenome（spec §12, §3.5）

**Files:**
- Create: `src/config.py`
- Create: `tests/test_config.py`

- [ ] **Step 1: 写测试 — test_config.py**

```python
"""测试 SystemConfig 和 SeedGenome — spec §12, §3.5"""
import pytest
from src.config import SystemConfig, PARAM_CONSTRAINTS


class TestSystemConfig:
    def test_default_values(self):
        cfg = SystemConfig()
        assert cfg.meta_enabled is True
        assert cfg.max_cells == 1000
        assert cfg.max_depth == 10
        assert cfg.max_inference_steps == 50
        assert cfg.convergence_threshold == 1e-3
        assert cfg.coordinate_check_interval == 50
        assert "linear" in cfg.available_operators

    def test_custom_values(self):
        cfg = SystemConfig(meta_enabled=False, max_cells=500)
        assert cfg.meta_enabled is False
        assert cfg.max_cells == 500

    def test_param_constraints_have_bounds(self):
        for name, bounds in PARAM_CONSTRAINTS.items():
            assert "min" in bounds
            assert "max" in bounds
            assert bounds["min"] < bounds["max"]
```

- [ ] **Step 2: 运行测试确认失败**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_config.py -v'
```
预期：FAIL（模块不存在）

- [ ] **Step 3: 实现 config.py**

```python
"""系统配置与参数约束 — spec §12"""
from dataclasses import dataclass, field


@dataclass
class SystemConfig:
    """系统级配置（不可演化的搜索空间边界）— spec §12.2"""
    # 元学习开关
    meta_enabled: bool = True
    archive_enabled: bool = True
    # 规模约束
    max_cells: int = 1000
    max_depth: int = 10
    # 推理约束
    max_inference_steps: int = 50
    convergence_threshold: float = 1e-3
    # 带宽约束
    min_pi_bandwidth: int = 2
    max_pi_bandwidth: int = 256
    # 生命周期
    recycle_patience: int = 100
    coordinate_check_interval: int = 50
    # 算子库
    library_max_size: int = 500
    available_operators: list[str] = field(
        default_factory=lambda: ["linear", "conv1d", "conv2d", "attention"]
    )


# 可演化参数的合法范围 — spec §12.3
PARAM_CONSTRAINTS = {
    "lr": {"min": 1e-6, "max": 1.0},
    "inference_steps": {"min": 1, "max": 50},
    "inference_alpha": {"min": 1e-4, "max": 1.0},
    "pi_bandwidth": {"min": 2, "max": 256},
    "width": {"min": 2, "max": 1024},
    "plateau_patience": {"min": 5, "max": 500},
    "freeze_ratio": {"min": 0.01, "max": 0.99},
    "mutation_rate": {"min": 0.001, "max": 0.5},
    "structure_mutation_prob": {"min": 0.0, "max": 0.5},
}


def clamp_param(name: str, value: float) -> float:
    """将参数限制在合法范围内 — spec §12.3"""
    bounds = PARAM_CONSTRAINTS.get(name)
    if bounds is None:
        return value
    return max(bounds["min"], min(bounds["max"], value))
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_config.py -v'
```
预期：3 passed

- [ ] **Step 5: 提交**
```bash
git add src/config.py tests/test_config.py
git commit -m "Task 1: SystemConfig + PARAM_CONSTRAINTS — spec §12"
```

---

### Task 2: 算子注册表 + Linear 算子（spec §11.2, §4.2）

**Files:**
- Create: `src/operators/__init__.py` (重写，非空)
- Create: `src/operators/linear.py`
- Create: `tests/test_operators.py`

- [ ] **Step 1: 写测试 — test_operators.py**

```python
"""测试算子注册表和 Linear 算子 — spec §11.2, §4.2"""
import torch
import pytest
from src.operators import OPERATOR_REGISTRY, OperatorEntry
from src.operators.linear import LinearOperator


class TestOperatorRegistry:
    def test_linear_registered(self):
        assert "linear" in OPERATOR_REGISTRY

    def test_registry_entry_has_required_fields(self):
        entry = OPERATOR_REGISTRY["linear"]
        assert hasattr(entry, "build")
        assert hasattr(entry, "inference_grad")


class TestLinearOperator:
    def test_build(self):
        op = LinearOperator.build(in_features=32, out_features=16)
        assert op.weight.shape == (16, 32)

    def test_forward(self):
        op = LinearOperator.build(in_features=8, out_features=4)
        mu = torch.randn(8)
        pred = op(mu)
        assert pred.shape == (4,)

    def test_inference_grad_analytic(self):
        """解析推理梯度: ∂L/∂μ = -Wᵀε — spec §4.2a"""
        op = LinearOperator.build(in_features=8, out_features=4)
        mu = torch.randn(8)
        obs = torch.randn(4)
        pred = op(mu)
        epsilon = obs - pred
        grad = LinearOperator.inference_grad(op, mu, epsilon)
        # 解析梯度 = Wᵀε（正号，因为 ∂L/∂μ = -Wᵀε，取负得 Wᵀε）
        expected = op.weight.T @ epsilon
        assert torch.allclose(grad, expected, atol=1e-6)

    def test_inference_grad_matches_autograd(self):
        """解析梯度应与 autograd 一致 — spec §4.2b"""
        op = LinearOperator.build(in_features=8, out_features=4)
        mu = torch.randn(8, requires_grad=True)
        obs = torch.randn(4)
        pred = op(mu)
        epsilon = obs - pred
        L = 0.5 * (epsilon ** 2).sum()
        auto_grad = torch.autograd.grad(L, mu)[0]
        analytic = LinearOperator.inference_grad(op, mu.detach(), epsilon.detach())
        # 解析梯度 = Wᵀε = -∂L/∂μ
        assert torch.allclose(-auto_grad, analytic, atol=1e-5)
```

- [ ] **Step 2: 运行测试确认失败**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_operators.py -v'
```

- [ ] **Step 3: 实现 operators/__init__.py**

```python
"""算子注册表 — spec §11.2"""
from dataclasses import dataclass
from typing import Callable, Any
import torch.nn as nn


@dataclass
class OperatorEntry:
    """注册表条目：构建函数 + 推理梯度函数"""
    build: Callable[..., nn.Module]
    inference_grad: Callable  # (module, mu, epsilon) -> grad


# 全局注册表，新算子通过 register() 加入
OPERATOR_REGISTRY: dict[str, OperatorEntry] = {}


def register(name: str, entry: OperatorEntry):
    """注册算子到全局表"""
    OPERATOR_REGISTRY[name] = entry
```

- [ ] **Step 4: 实现 operators/linear.py**

```python
"""Linear 算子 + 解析推理梯度 — spec §4.2a, §11.2"""
import torch
import torch.nn as nn
from src.operators import OperatorEntry, register


class LinearOperator:
    """Linear 生成模型算子"""

    @staticmethod
    def build(in_features: int, out_features: int, **kwargs) -> nn.Linear:
        """构建 Linear 层"""
        return nn.Linear(in_features, out_features, bias=True)

    @staticmethod
    def inference_grad(module: nn.Linear, mu: torch.Tensor,
                       epsilon: torch.Tensor) -> torch.Tensor:
        """解析推理梯度: Wᵀε — spec §4.2a

        推导: L = ½||ε||², ε = obs - W·μ
        ∂L/∂μ = -Wᵀε，取负得梯度上升方向 = Wᵀε
        μ ← μ + α · Wᵀε 使 L 减小
        """
        return module.weight.T @ epsilon


# 自动注册
register("linear", OperatorEntry(
    build=LinearOperator.build,
    inference_grad=LinearOperator.inference_grad,
))
```

- [ ] **Step 5: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_operators.py -v'
```
预期：6 passed

- [ ] **Step 6: 提交**
```bash
git add src/operators/ tests/test_operators.py
git commit -m "Task 2: OPERATOR_REGISTRY + Linear 算子（解析推理梯度）— spec §11.2, §4.2"
```

---

### Task 3: Genome + 生成模型构建（spec §3）

**Files:**
- Create: `src/genome.py`
- Create: `tests/test_genome.py`

- [ ] **Step 1: 写测试 — test_genome.py**

```python
"""测试 Genome、LayerGene、生成模型构建和变异 — spec §3"""
import torch
import pytest
from src.genome import Genome, LayerGene, build_generative_model, SEED_GENOME
from src.genome import mutate_numeric, mutate_structure
import copy


class TestLayerGene:
    def test_creation(self):
        g = LayerGene(operator="linear", out_features=32, activation="tanh")
        assert g.operator == "linear"
        assert g.out_features == 32

    def test_default_in_features(self):
        g = LayerGene(operator="linear", out_features=32)
        assert g.in_features is None  # 自动推断


class TestGenome:
    def test_seed_genome(self):
        g = SEED_GENOME
        assert g.width == 32
        assert g.pi_bandwidth == 8
        assert len(g.layers) == 1
        assert g.layers[0].operator == "linear"

    def test_pi_bandwidth_le_width(self):
        g = SEED_GENOME
        assert g.pi_bandwidth <= g.width


class TestBuildGenerativeModel:
    def test_single_layer_linear(self):
        genome = copy.deepcopy(SEED_GENOME)
        model = build_generative_model(genome, obs_dim=16)
        mu = torch.randn(genome.width)
        pred = model(mu)
        assert pred.shape == (16,)

    def test_multi_layer(self):
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8,
        )
        model = build_generative_model(genome, obs_dim=16)
        mu = torch.randn(32)
        pred = model(mu)
        assert pred.shape == (16,)

    def test_obs_dim_override(self):
        """最后一层 out_features 被强制设为 obs_dim — spec §3.3"""
        genome = copy.deepcopy(SEED_GENOME)
        model = build_generative_model(genome, obs_dim=100)
        mu = torch.randn(32)
        assert model(mu).shape == (100,)


class TestMutation:
    def test_numeric_mutation(self):
        parent = copy.deepcopy(SEED_GENOME)
        child = mutate_numeric(parent)
        # 子代参数应与母体不同（概率极高）
        changed = (child.lr != parent.lr or
                   child.pi_bandwidth != parent.pi_bandwidth or
                   child.inference_alpha != parent.inference_alpha)
        assert changed

    def test_numeric_mutation_respects_constraints(self):
        parent = copy.deepcopy(SEED_GENOME)
        for _ in range(100):
            child = mutate_numeric(parent)
            assert child.pi_bandwidth >= 2
            assert child.lr > 0

    def test_structure_mutation_changes_layers(self):
        parent = copy.deepcopy(SEED_GENOME)
        # 多次尝试确保至少一次产生可观测变化（避免 replace 无效果）
        changed = False
        for _ in range(20):
            child = mutate_structure(parent, force=True)
            if (len(child.layers) != len(parent.layers) or
                    any(c.operator != p.operator
                        for c, p in zip(child.layers, parent.layers))):
                changed = True
                break
        assert changed, "20 次结构变异均未产生可观测变化"
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 genome.py**

```python
"""基因组、层基因、生成模型构建与变异 — spec §3"""
from __future__ import annotations
import copy
import random
from dataclasses import dataclass, field
from typing import Optional

import torch.nn as nn

from src.config import PARAM_CONSTRAINTS, clamp_param
from src.operators import OPERATOR_REGISTRY
# 确保 linear 算子已注册
import src.operators.linear  # noqa: F401


@dataclass
class LayerGene:
    """单层生成模型基因 — spec §3.1"""
    operator: str
    out_features: int
    activation: str = "tanh"
    in_features: Optional[int] = None
    params: dict = field(default_factory=dict)


@dataclass
class Genome:
    """完整基因组 — spec §3.1"""
    layers: list[LayerGene]
    width: int = 32
    pi_bandwidth: int = 8
    lr: float = 1e-3
    inference_steps: int = 5
    inference_alpha: float = 0.1
    plateau_patience: int = 50
    freeze_ratio: float = 0.3
    mutation_rate: float = 0.1
    structure_mutation_prob: float = 0.1


# 种子基因组 — spec §3.5
SEED_GENOME = Genome(
    layers=[LayerGene("linear", out_features=32, activation="tanh")],
    width=32,
    pi_bandwidth=8,
)


def build_generative_model(genome: Genome, obs_dim: int) -> nn.Module:
    """基因组 → 生成模型（确定性映射）— spec §3.3"""
    layers_list: list[nn.Module] = []
    # 维度推断 — spec §3.2
    genome.layers[-1].out_features = obs_dim
    genome.layers[0].in_features = genome.width
    for i in range(1, len(genome.layers)):
        genome.layers[i].in_features = genome.layers[i - 1].out_features
    # 构建
    activation_map = {
        "tanh": nn.Tanh, "relu": nn.ReLU, "gelu": nn.GELU,
    }
    for gene in genome.layers:
        entry = OPERATOR_REGISTRY[gene.operator]
        layer = entry.build(
            in_features=gene.in_features,
            out_features=gene.out_features,
            **gene.params,
        )
        layers_list.append(layer)
        if gene.activation != "none" and gene.activation in activation_map:
            layers_list.append(activation_map[gene.activation]())
    return nn.Sequential(*layers_list)


def mutate_numeric(parent: Genome) -> Genome:
    """数值变异（每次分裂必发生）— spec §3.4"""
    child = copy.deepcopy(parent)
    mr = parent.mutation_rate
    child.lr = clamp_param("lr", parent.lr * (1 + random.gauss(0, mr)))
    child.inference_alpha = clamp_param(
        "inference_alpha",
        parent.inference_alpha * (1 + random.gauss(0, mr)),
    )
    child.pi_bandwidth = int(clamp_param(
        "pi_bandwidth",
        parent.pi_bandwidth + random.randint(-2, 2),
    ))
    child.inference_steps = int(clamp_param(
        "inference_steps",
        parent.inference_steps + random.randint(-1, 1),
    ))
    child.plateau_patience = int(clamp_param(
        "plateau_patience",
        parent.plateau_patience + random.randint(-5, 5),
    ))
    child.mutation_rate = clamp_param(
        "mutation_rate",
        parent.mutation_rate * (1 + random.gauss(0, 0.1)),
    )
    return child


def mutate_structure(parent: Genome, force: bool = False,
                     available_operators: list[str] | None = None) -> Genome:
    """结构变异 — spec §3.4"""
    child = copy.deepcopy(parent)
    if not force and random.random() > parent.structure_mutation_prob:
        return child
    if available_operators is None:
        available_operators = list(OPERATOR_REGISTRY.keys())
    action = random.choice(["replace", "add", "remove"])
    if action == "replace" and available_operators:
        idx = random.randrange(len(child.layers))
        new_op = random.choice(available_operators)
        child.layers[idx] = LayerGene(
            operator=new_op,
            out_features=child.layers[idx].out_features,
            activation=child.layers[idx].activation,
        )
    elif action == "add":
        # 插入恒等映射层
        idx = random.randrange(len(child.layers) + 1)
        ref_dim = child.layers[min(idx, len(child.layers) - 1)].out_features
        child.layers.insert(idx, LayerGene(
            operator="linear", out_features=ref_dim, activation="none",
        ))
    elif action == "remove" and len(child.layers) > 1:
        idx = random.randrange(len(child.layers))
        child.layers.pop(idx)
    return child
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_genome.py -v'
```
预期：8 passed

- [ ] **Step 5: 提交**
```bash
git add src/genome.py tests/test_genome.py
git commit -m "Task 3: Genome + 生成模型构建 + 变异 — spec §3"
```

---

### Task 4: Receptor + ObservationFrame（spec §8）

**Files:**
- Create: `src/receptor.py`
- Create: `tests/test_receptor.py`

- [ ] **Step 1: 写测试 — test_receptor.py**

```python
"""测试 Receptor 和 ObservationFrame — spec §8"""
import torch
import pytest
from src.receptor import Receptor, ObservationFrame


class TestObservationFrame:
    def test_creation(self):
        frame = ObservationFrame(raw=torch.randn(100), timestamp=0)
        assert frame.raw.shape == (100,)
        assert frame.timestamp == 0


class TestReceptor:
    def test_full_coverage(self):
        """种子 Cell 覆盖全量输入 — spec §8.2"""
        r = Receptor(offset=0, length=100, stride=1)
        obs = ObservationFrame(raw=torch.arange(100, dtype=torch.float), timestamp=0)
        extracted = r.extract(obs)
        assert extracted.shape == (100,)
        assert torch.allclose(extracted, obs.raw)

    def test_strided_extraction(self):
        """stride>1 降分辨率 — spec §8.2"""
        r = Receptor(offset=0, length=5, stride=2)
        obs = ObservationFrame(raw=torch.arange(10, dtype=torch.float), timestamp=0)
        extracted = r.extract(obs)
        assert extracted.shape == (5,)
        assert torch.allclose(extracted, torch.tensor([0., 2., 4., 6., 8.]))

    def test_offset_extraction(self):
        r = Receptor(offset=3, length=4, stride=1)
        obs = ObservationFrame(raw=torch.arange(10, dtype=torch.float), timestamp=0)
        extracted = r.extract(obs)
        assert torch.allclose(extracted, torch.tensor([3., 4., 5., 6.]))

    def test_output_dim(self):
        r = Receptor(offset=0, length=50, stride=2)
        assert r.output_dim == 50

    def test_split_stride_gt1(self):
        """EXPAND 分裂 stride>1 — spec §5.6 情况 A"""
        r = Receptor(offset=0, length=10, stride=4)
        mother, child = r.split()
        assert mother.stride == 2  # stride 减半
        assert child.stride == 2
        assert mother.length == 5
        assert child.length == 5
        assert child.offset == mother.offset + 5 * 2  # 紧接母体

    def test_split_stride_1(self):
        """EXPAND 分裂 stride=1 — spec §5.6 情况 B"""
        r = Receptor(offset=0, length=10, stride=1)
        mother, child = r.split()
        assert mother.stride == 1
        assert child.stride == 1
        assert mother.length == 5
        assert child.length == 5
        assert child.offset == 5

    def test_split_odd_length(self):
        r = Receptor(offset=0, length=7, stride=1)
        mother, child = r.split()
        assert mother.length == 3
        assert child.length == 4
        assert mother.length + child.length == 7
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 receptor.py**

```python
"""感受器与观察帧 — spec §8"""
from __future__ import annotations
from dataclasses import dataclass

import torch


@dataclass
class ObservationFrame:
    """统一输入格式 — spec §8.1"""
    raw: torch.Tensor  # 1D 浮点向量
    timestamp: int


@dataclass
class Receptor:
    """可演化感受器 — spec §8.2"""
    offset: int
    length: int
    stride: int

    @property
    def output_dim(self) -> int:
        return self.length

    def extract(self, obs: ObservationFrame) -> torch.Tensor:
        """从 observation 中提取本 Cell 视野"""
        indices = list(range(
            self.offset,
            min(self.offset + self.length * self.stride, len(obs.raw)),
            self.stride,
        ))
        return obs.raw[indices]

    def split(self) -> tuple[Receptor, Receptor]:
        """EXPAND 分裂时的感受器分割 — spec §5.6"""
        half = self.length // 2
        if self.stride > 1:
            # 情况 A: stride 减半
            s_new = max(self.stride // 2, 1)
            mother = Receptor(self.offset, half, s_new)
            child = Receptor(self.offset + half * s_new, half, s_new)
        else:
            # 情况 B: stride=1，纯缩小 length
            mother = Receptor(self.offset, half, 1)
            child = Receptor(self.offset + half, self.length - half, 1)
        return mother, child
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_receptor.py -v'
```
预期：8 passed

- [ ] **Step 5: 提交**
```bash
git add src/receptor.py tests/test_receptor.py
git commit -m "Task 4: Receptor + ObservationFrame — spec §8"
```

---

### Task 5: 标准 PC Cell（spec §2, §4）

这是 v2 架构的核心。Cell 实现标准预测编码的推理和学习。

**Files:**
- Create: `src/cell.py`
- Create: `tests/test_cell.py`

- [ ] **Step 1: 写测试 — test_cell.py**

```python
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

    def test_generative_model_built(self, simple_cell):
        """W 应从 genome 自动构建 — spec §3.3"""
        mu = simple_cell.mu
        pred = simple_cell.W(mu)
        assert pred.shape == (16,)  # receptor.output_dim


class TestInference:
    def test_single_step_updates_mu(self, simple_cell):
        """推理步应更新 μ — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        # μ 应发生变化
        assert not torch.allclose(simple_cell.mu, mu_before)

    def test_inference_reduces_error(self, simple_cell):
        """多步推理应减小预测误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs, steps=1)
        err_1 = simple_cell.epsilon.norm().item()
        simple_cell.mu.zero_()  # 重置
        simple_cell.infer(obs, steps=20)
        err_20 = simple_cell.epsilon.norm().item()
        assert err_20 < err_1

    def test_inference_gradient_direction(self, simple_cell):
        """μ 更新方向: μ + α·Wᵀε — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.mu.zero_()
        observation = simple_cell.receptor.extract(obs)
        pred = simple_cell.W(simple_cell.mu)
        epsilon = observation - pred
        # 手动计算一步
        expected_grad = simple_cell.W[0].weight.T @ epsilon
        simple_cell.infer(obs, steps=1)
        # μ 应沿 Wᵀε 方向移动
        assert torch.dot(simple_cell.mu, expected_grad) > 0


class TestLearning:
    def test_learn_updates_W(self, simple_cell):
        """学习应更新 W 权重 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs)
        w_before = simple_cell.W[0].weight.data.clone()
        simple_cell.learn()
        w_after = simple_cell.W[0].weight.data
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
        w_before = simple_cell.W[0].weight.data.clone()
        simple_cell.learn()
        assert torch.allclose(w_before, simple_cell.W[0].weight.data)

    def test_frozen_cell_still_infers(self, simple_cell):
        """冻结 Cell 仍推理 — spec §4.4"""
        simple_cell.state = CellState.FROZEN
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        assert not torch.allclose(simple_cell.mu, mu_before)


class TestPIBandwidth:
    def test_public_representation(self, simple_cell):
        """公开表征 = μ[:pi_bandwidth] — spec §4.5"""
        pub = simple_cell.public_mu()
        assert pub.shape == (8,)  # SEED_GENOME.pi_bandwidth
        assert torch.allclose(pub, simple_cell.mu[:8])
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 cell.py**

```python
"""标准预测编码 Cell — spec §2, §4"""
from __future__ import annotations
import copy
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
    推理: 迭代调整 μ 最小化 ||obs - W(μ)||²
    学习: ΔW = lr · ε · μᵀ（局部 Hebbian）
    """

    def __init__(self, genome: Genome, receptor: Receptor | None,
                 meta_learner=None):
        self.genome = genome
        self.receptor = receptor
        self.meta_learner = meta_learner

        # 计算核心 — spec §2.1
        self.mu = torch.zeros(genome.width)
        obs_dim = receptor.output_dim if receptor else genome.width
        self.W = build_generative_model(genome, obs_dim)
        self.epsilon = torch.zeros(obs_dim)

        # 层级关系
        self.children: list[Cell] = []
        self.peers: list = []  # list[Link]，延迟导入避免循环
        self.parent: Cell | None = None

        # 自监控
        self.error_history: deque[float] = deque(maxlen=200)
        self.fm_balance: float = 0.0
        self.state = CellState.ACTIVE

        # 内部缓存
        self._observation: torch.Tensor | None = None

    def public_mu(self) -> torch.Tensor:
        """公开表征 μ[:pi_bandwidth] — spec §4.5"""
        return self.mu[:self.genome.pi_bandwidth]

    def infer(self, obs: ObservationFrame | None = None,
              steps: int | None = None,
              observation: torch.Tensor | None = None):
        """推理阶段: 迭代调整 μ 最小化预测误差 — spec §4.1

        Args:
            obs: 外部观察帧（叶子 Cell 使用）
            steps: 推理步数（默认 genome.inference_steps）
            observation: 直接提供 observation 张量（协调者/DEEPEN child 使用）
        """
        if steps is None:
            steps = self.genome.inference_steps
        alpha = self.genome.inference_alpha

        # 确定 observation
        if observation is not None:
            self._observation = observation
        elif obs is not None and self.receptor is not None:
            self._observation = self.receptor.extract(obs)
        elif self._observation is None:
            return  # 无输入

        # 推理迭代 — spec §4.1
        self.mu = self.mu.detach()
        for _ in range(steps):
            pred = self.W(self.mu)
            self.epsilon = self._observation - pred
            # 推理梯度 — spec §4.2
            grad = self._inference_grad()
            self.mu = self.mu + alpha * grad

    def _inference_grad(self) -> torch.Tensor:
        """计算推理梯度 ∂L/∂μ 的负数 — spec §4.2

        单层无激活 → 解析梯度（spec §4.2a）
        多层或含激活 → autograd fallback（spec §4.2b）
        """
        # 单层无激活时可用解析梯度
        if (len(self.genome.layers) == 1
                and self.genome.layers[0].activation == "none"):
            first_layer = self.W[0] if isinstance(self.W, nn.Sequential) else self.W
            op_name = self.genome.layers[0].operator
            if op_name in OPERATOR_REGISTRY:
                entry = OPERATOR_REGISTRY[op_name]
                return entry.inference_grad(first_layer, self.mu, self.epsilon)
        # 多层或含激活 → autograd fallback — spec §4.2b
        mu_req = self.mu.detach().requires_grad_(True)
        pred = self.W(mu_req)
        L = 0.5 * ((self._observation - pred) ** 2).sum()
        grad = torch.autograd.grad(L, mu_req)[0]
        return -grad  # 返回梯度上升方向

    def learn(self):
        """学习阶段: ΔW = lr · ε · μᵀ — spec §4.1

        当前仅更新第一层。多层局部学习规则见 spec §4.3，
        需要每层独立的局部误差信号，后续扩展。
        """
        if self.state == CellState.FROZEN:
            return
        lr = self.genome.lr
        # 局部 Hebbian 更新 — 对第一层（多层扩展见 spec §4.3）
        first_layer = self.W[0] if isinstance(self.W, nn.Sequential) else self.W
        if isinstance(first_layer, nn.Linear):
            with torch.no_grad():
                # ΔW = lr · ε · μᵀ — spec §4.1
                delta = lr * torch.outer(self.epsilon, self.mu)
                first_layer.weight.data += delta

    def record_error(self):
        """记录误差到历史"""
        err = self.epsilon.norm().item()
        self.error_history.append(err)

    def child_offset(self, child: Cell) -> int:
        """child 在本 Cell observation 拼接中的起始偏移 — spec §10.1.1"""
        offset = 0
        for c in self.children:
            if c is child:
                return offset
            offset += c.genome.pi_bandwidth
        raise ValueError("child not found")
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_cell.py -v'
```
预期：10 passed

- [ ] **Step 5: 提交**
```bash
git add src/cell.py tests/test_cell.py
git commit -m "Task 5: 标准 PC Cell（推理+学习+冻结）— spec §2, §4"
```

---

### Task 6: Phase A 集成测试

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: 写集成测试**

```python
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
        genome = copy.deepcopy(SEED_GENOME)
        genome.lr = 0.01
        genome.inference_steps = 10
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        signal = torch.randn(16)
        obs = ObservationFrame(raw=signal, timestamp=0)

        errors = []
        for step in range(200):
            cell.mu.zero_()
            cell.infer(obs)
            cell.record_error()
            cell.learn()
            errors.append(cell.epsilon.norm().item())

        # 误差应显著下降
        assert errors[-1] < errors[0] * 0.1

    def test_pc_inference_converges(self):
        """推理迭代应收敛（μ 变化量递减）"""
        genome = copy.deepcopy(SEED_GENOME)
        genome.inference_steps = 1  # 手动控制
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)

        cell.mu.zero_()
        changes = []
        for _ in range(30):
            mu_old = cell.mu.clone()
            cell.infer(obs, steps=1)
            changes.append((cell.mu - mu_old).norm().item())
        # 变化量应递减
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
            cell.mu.zero_()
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
        # 不抛异常即通过
```

- [ ] **Step 2: 运行全量测试**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v --ignore=tests/v1_archive'
```
预期：全部通过（~39 tests）

- [ ] **Step 3: 提交**
```bash
git add tests/test_integration.py
git commit -m "Task 6: Phase A 集成测试 — PC 推理收敛 + 学习降误差 + 变异可工作"
```

---

## Chunk 2: 连接与层级（Phase B）

### Task 7: Link（spec §9）

**Files:**
- Create: `src/link.py`
- Create: `tests/test_link.py`

- [ ] **Step 1: 写测试 — test_link.py**

```python
"""测试 Link 双向预测通道 — spec §9"""
import torch
import pytest
from src.link import Link, LinkGenome


class TestLinkCreation:
    def test_default_link(self):
        link = Link(LinkGenome(bandwidth=8))
        assert link.genome.bandwidth == 8
        assert link.genome.coupling == 0.01
        assert link.fm_balance == 0.0


class TestExchange:
    def test_symmetric_exchange(self):
        """双向预测误差交换 — spec §9.2"""
        link = Link(LinkGenome(bandwidth=8, coupling=0.1))
        mu_a = torch.randn(32)
        mu_b = torch.randn(32)
        mu_a_new, mu_b_new = link.exchange(mu_a, mu_b)
        # 公开维度应变化
        assert not torch.allclose(mu_a_new[:8], mu_a[:8])
        # 私有维度不变
        assert torch.allclose(mu_a_new[8:], mu_a[8:])

    def test_exchange_only_modifies_public(self):
        """融合仅修改公开维度 — spec §9.2 Step 4"""
        link = Link(LinkGenome(bandwidth=4, coupling=0.5))
        mu_a = torch.randn(16)
        mu_b = torch.randn(16)
        mu_a_new, _ = link.exchange(mu_a, mu_b)
        assert torch.allclose(mu_a_new[4:], mu_a[4:])

    def test_exchange_dimensions(self):
        """Link bandwidth 决定交换维度"""
        link = Link(LinkGenome(bandwidth=4))
        mu_a = torch.randn(8)
        mu_b = torch.randn(8)
        mu_a_new, mu_b_new = link.exchange(mu_a, mu_b)
        assert mu_a_new.shape == (8,)
        assert mu_b_new.shape == (8,)


class TestLinkLearning:
    def test_link_learns(self):
        """Link 权重应可学习"""
        link = Link(LinkGenome(bandwidth=8, coupling=0.1))
        mu_a = torch.randn(32)
        mu_b = torch.randn(32)
        w_before = link.W_ab.weight.data.clone()
        link.exchange_and_learn(mu_a, mu_b, lr=0.01)
        assert not torch.allclose(w_before, link.W_ab.weight.data)
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 link.py**

```python
"""Link 双向预测通道 — spec §9"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class LinkGenome:
    """Link 基因组 — spec §9.1"""
    bandwidth: int
    coupling: float = 0.01
    operator: str = "linear"


class Link:
    """双向预测通道 — spec §9.1, §9.2"""

    def __init__(self, genome: LinkGenome):
        self.genome = genome
        bw = genome.bandwidth
        self.W_ab = nn.Linear(bw, bw, bias=False)
        self.W_ba = nn.Linear(bw, bw, bias=False)
        # 小初始化
        nn.init.uniform_(self.W_ab.weight, -0.01, 0.01)
        nn.init.uniform_(self.W_ba.weight, -0.01, 0.01)
        self.flow_ab: deque[float] = deque(maxlen=100)
        self.flow_ba: deque[float] = deque(maxlen=100)
        self.fm_balance: float = 0.0

    def exchange(self, mu_a: torch.Tensor,
                 mu_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """双向预测误差交换 — spec §9.2"""
        bw = self.genome.bandwidth
        coupling = self.genome.coupling
        mu_a_pub = mu_a[:bw]
        mu_b_pub = mu_b[:bw]

        with torch.no_grad():
            pred_ab = self.W_ab(mu_a_pub)
            pred_ba = self.W_ba(mu_b_pub)
            eps_ab = mu_b_pub - pred_ab
            eps_ba = mu_a_pub - pred_ba

            mu_a_new = mu_a.clone()
            mu_b_new = mu_b.clone()
            mu_a_new[:bw] = mu_a_pub + coupling * eps_ba
            mu_b_new[:bw] = mu_b_pub + coupling * eps_ab

        self.flow_ab.append(eps_ab.norm().item())
        self.flow_ba.append(eps_ba.norm().item())
        return mu_a_new, mu_b_new

    def exchange_and_learn(self, mu_a: torch.Tensor, mu_b: torch.Tensor,
                           lr: float = 0.001) -> tuple[torch.Tensor, torch.Tensor]:
        """交换 + Hebbian 学习"""
        bw = self.genome.bandwidth
        mu_a_pub = mu_a[:bw]
        mu_b_pub = mu_b[:bw]

        pred_ab = self.W_ab(mu_a_pub)
        pred_ba = self.W_ba(mu_b_pub)
        eps_ab = mu_b_pub - pred_ab
        eps_ba = mu_a_pub - pred_ba

        with torch.no_grad():
            # Hebbian: ΔW = lr · ε · inputᵀ
            self.W_ab.weight.data += lr * torch.outer(eps_ab, mu_a_pub)
            self.W_ba.weight.data += lr * torch.outer(eps_ba, mu_b_pub)

            coupling = self.genome.coupling
            mu_a_new = mu_a.clone()
            mu_b_new = mu_b.clone()
            mu_a_new[:bw] = mu_a_pub + coupling * eps_ba
            mu_b_new[:bw] = mu_b_pub + coupling * eps_ab

        return mu_a_new, mu_b_new
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_link.py -v'
```
预期：5 passed

- [ ] **Step 5: 提交**
```bash
git add src/link.py tests/test_link.py
git commit -m "Task 7: Link 双向预测通道 — spec §9"
```

---

### Task 8: FM + Energy 评价基础（spec §6.1）

**Files:**
- Create: `src/evaluation.py`
- Create: `tests/test_evaluation.py`

- [ ] **Step 1: 写测试 — test_evaluation.py**

```python
"""测试 FM + SI + AP 三维评价 — spec §6"""
import torch
import pytest
from collections import deque
from src.evaluation import compute_fm, compute_energy


class TestFM:
    def test_positive_fm_when_error_decreasing(self):
        """误差下降时 FM > 0 — spec §6.1"""
        history = deque([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        fm = compute_fm(history, param_count=100, inference_steps=5)
        assert fm > 0

    def test_negative_fm_when_error_increasing(self):
        history = deque([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        fm = compute_fm(history, param_count=100, inference_steps=5)
        assert fm < 0

    def test_zero_fm_when_constant(self):
        history = deque([0.5] * 8)
        fm = compute_fm(history, param_count=100, inference_steps=5)
        assert abs(fm) < 1e-6

    def test_fm_penalizes_high_energy(self):
        """更多参数/推理步数 → 更高能量 → 更低 FM — spec §6.1"""
        history = deque([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        fm_small = compute_fm(history, param_count=100, inference_steps=5)
        fm_large = compute_fm(history, param_count=1000, inference_steps=10)
        assert fm_small > fm_large


class TestEnergy:
    def test_energy_formula(self):
        """Energy = param_count × inference_steps — spec §6.1"""
        e = compute_energy(param_count=100, inference_steps=5)
        assert e == 500
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 evaluation.py**

```python
"""FM + SI + AP 三维评价 — spec §6"""
from collections import deque


def compute_energy(param_count: int, inference_steps: int) -> int:
    """计算能量 — spec §6.1"""
    return param_count * inference_steps


def compute_fm(error_history: deque, param_count: int,
               inference_steps: int) -> float:
    """计算 FM（功能贡献度）— spec §6.1

    FM = ΔPredictionQuality / Energy
    ΔPredictionQuality = mean(前半误差) - mean(后半误差)
    """
    if len(error_history) < 4:
        return 0.0
    history = list(error_history)
    mid = len(history) // 2
    first_half = sum(history[:mid]) / mid
    second_half = sum(history[mid:]) / (len(history) - mid)
    delta = first_half - second_half  # 正值表示误差在下降
    energy = compute_energy(param_count, inference_steps)
    if energy == 0:
        return 0.0
    return delta / energy
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evaluation.py -v'
```
预期：5 passed

- [ ] **Step 5: 提交**
```bash
git add src/evaluation.py tests/test_evaluation.py
git commit -m "Task 8: FM + Energy 评价系统 — spec §6"
```

---

### Task 9: System 运行循环 + 生长决策（spec §10, §5）

**Files:**
- Create: `src/system.py`
- Create: `tests/test_system.py`

- [ ] **Step 1: 写测试 — test_system.py**

```python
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


class TestGrowthSignals:
    def test_expand_direct(self):
        """直接测试 EXPAND 分裂机制 — spec §5.1"""
        sys = System(obs_dim=16, config=SystemConfig(max_cells=10))
        root = sys.cells[0]
        # 注入高方差误差历史，确保触发条件满足
        for i in range(60):
            err = 1.0 + (i % 2) * 2.0  # 交替 1.0 和 3.0
            root.error_history.append(err)
        initial_count = len(sys.cells)
        sys._structure_decisions()
        assert len(sys.cells) > initial_count, "高方差误差应触发 EXPAND"

    def test_expand_no_crash_in_loop(self):
        """多步运行含生长决策不崩溃"""
        sys = System(obs_dim=16, config=SystemConfig(max_cells=10))
        for t in range(200):
            signal = torch.randn(16) * (1 + t % 2)
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        assert len(sys.cells) >= 1
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 system.py**

```python
"""系统运行循环 + 结构决策 — spec §10, §5"""
from __future__ import annotations
import copy
from typing import Optional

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
    """

    def __init__(self, obs_dim: int, config: SystemConfig | None = None,
                 seed_genome=None):
        self.config = config or SystemConfig()
        self.obs_dim = obs_dim
        self.step_count = 0

        # 种子 Cell — spec §5.2
        genome = copy.deepcopy(seed_genome or SEED_GENOME)
        receptor = Receptor(offset=0, length=obs_dim, stride=1)
        seed = Cell(genome=genome, receptor=receptor)
        self.cells: list[Cell] = [seed]
        self.links: list[Link] = []

    def step(self, obs: ObservationFrame):
        """单步五阶段 — spec §10.1"""
        # Phase 1: 感受
        for cell in self.cells:
            if cell.receptor is not None:
                cell.infer(obs)

        # Phase 2+3 合并: 推理已在 infer 中完成，学习
        for cell in self.cells:
            if cell.state == CellState.ACTIVE:
                cell.learn()
            cell.record_error()

        # Phase 4: 元学习（TODO: Task 14）

        # Phase 5: 结构决策
        self._structure_decisions()

        self.step_count += 1

    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5"""
        if len(self.cells) >= self.config.max_cells:
            return

        new_cells = []
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            if len(cell.error_history) < 50:
                continue  # warmup

            # 检查 EXPAND 条件: 收敛后 ε 方差高 — spec §5.1
            recent = list(cell.error_history)[-20:]
            if len(recent) >= 20:
                variance = torch.tensor(recent).var().item()
                mean_err = torch.tensor(recent).mean().item()
                if variance > mean_err * 0.5 and cell.receptor is not None:
                    if cell.receptor.length > 1:
                        child = self._expand(cell)
                        if child:
                            new_cells.append(child)

        self.cells.extend(new_cells)

    def _expand(self, cell: Cell) -> Cell | None:
        """EXPAND 分裂 — spec §5.1, §5.6"""
        if cell.receptor is None or cell.receptor.length <= 1:
            return None
        mother_receptor, child_receptor = cell.receptor.split()
        cell.receptor = mother_receptor
        # 重建母体 W
        cell.W = cell._rebuild_W()

        child_genome = mutate_numeric(cell.genome)
        child = Cell(genome=child_genome, receptor=child_receptor)

        # 建立 peer Link
        bw = min(cell.genome.pi_bandwidth, child.genome.pi_bandwidth)
        link = Link(LinkGenome(bandwidth=bw))
        cell.peers.append(link)
        child.peers.append(link)
        self.links.append(link)

        return child

    def predict(self) -> torch.Tensor:
        """获取 root Cell 的当前预测重建（单 Cell 场景）"""
        root = self.cells[0]
        return root.W(root.mu)
```

- [ ] **Step 3a: 给 Cell 添加 `_rebuild_W` 方法**

在 `src/cell.py` 的 `Cell` 类中添加：

```python
def _rebuild_W(self):
    """当 receptor 变化后重建 W — spec §5.6

    注意: 当前重新初始化权重。后续可实现部分权重复制
    （spec §3.2）以保留母体已学知识。
    """
    obs_dim = self.receptor.output_dim if self.receptor else self.genome.width
    return build_generative_model(self.genome, obs_dim)
```

- [ ] **Step 4: 运行测试确认通过**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'
```
预期：4 passed

- [ ] **Step 5: 运行全量测试**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v --ignore=tests/v1_archive'
```
预期：全部通过（~42 tests）

- [ ] **Step 6: 提交**
```bash
git add src/system.py src/cell.py tests/test_system.py
git commit -m "Task 9: System 运行循环 + EXPAND 生长 — spec §10, §5"
```

---

## Chunk 3: 演化与元学习（Phase C + D）

### Task 10: 算子库（spec §11）

**Files:**
- Create: `src/library.py`
- Create: `tests/test_library.py`

- [ ] **Step 1: 写测试 — test_library.py**

```python
"""测试算子库 — spec §11"""
import pytest
import copy
from src.library import OperatorLibrary
from src.genome import SEED_GENOME


class TestOperatorLibrary:
    def test_archive_and_retrieve(self):
        lib = OperatorLibrary(max_size=100)
        genome = copy.deepcopy(SEED_GENOME)
        lib.archive(genome, weights=None, fm_score=0.5)
        assert lib.size == 1

    def test_max_size_eviction(self):
        lib = OperatorLibrary(max_size=3)
        for i in range(5):
            genome = copy.deepcopy(SEED_GENOME)
            genome.lr = 0.001 * (i + 1)
            lib.archive(genome, weights=None, fm_score=float(i))
        assert lib.size <= 3

    def test_retrieve_best(self):
        lib = OperatorLibrary(max_size=10)
        for i in range(5):
            genome = copy.deepcopy(SEED_GENOME)
            genome.lr = 0.001 * (i + 1)
            lib.archive(genome, weights=None, fm_score=float(i))
        best = lib.retrieve_best()
        assert best is not None
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 library.py**

```python
"""算子库与知识传承 — spec §11"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from typing import Optional, Any

from src.genome import Genome


@dataclass
class ArchivedOperator:
    """归档算子 — spec §11.1"""
    genome: Genome
    weights: Any  # state_dict 或 None
    fm_score: float


class OperatorLibrary:
    """算子库: 预设 + 归档 — spec §11"""

    def __init__(self, max_size: int = 500):
        self.max_size = max_size
        self._archive: list[ArchivedOperator] = []

    @property
    def size(self) -> int:
        return len(self._archive)

    def archive(self, genome: Genome, weights: Any,
                fm_score: float):
        """归档冻结 Cell 的基因组 — spec §11.4"""
        entry = ArchivedOperator(
            genome=copy.deepcopy(genome),
            weights=copy.deepcopy(weights),
            fm_score=fm_score,
        )
        self._archive.append(entry)
        # 淘汰低价值归档
        if len(self._archive) > self.max_size:
            self._archive.sort(key=lambda x: x.fm_score)
            self._archive = self._archive[len(self._archive) - self.max_size:]

    def retrieve_best(self) -> Optional[ArchivedOperator]:
        """获取最高 FM 的归档"""
        if not self._archive:
            return None
        return max(self._archive, key=lambda x: x.fm_score)

    def retrieve_random(self) -> Optional[ArchivedOperator]:
        """随机获取一个归档"""
        import random
        if not self._archive:
            return None
        return random.choice(self._archive)
```

- [ ] **Step 4: 运行测试确认通过**

- [ ] **Step 5: 提交**
```bash
git add src/library.py tests/test_library.py
git commit -m "Task 10: OperatorLibrary 算子库 — spec §11"
```

---

### Task 11: Conv 算子（spec §11.2）

**Files:**
- Create: `src/operators/conv.py`
- Modify: `tests/test_operators.py` (追加)

- [ ] **Step 1: 追加 Conv 测试**

在 `tests/test_operators.py` 追加：
```python
from src.operators.conv import Conv1dOperator


class TestConv1dOperator:
    def test_build(self):
        op = Conv1dOperator.build(in_features=32, out_features=16,
                                  kernel_size=3)
        assert op is not None

    def test_forward(self):
        op = Conv1dOperator.build(in_features=32, out_features=16,
                                  kernel_size=3)
        mu = torch.randn(32)
        pred = op(mu)
        assert pred.shape == (16,)

    def test_registered(self):
        import src.operators.conv  # noqa
        assert "conv1d" in OPERATOR_REGISTRY
```

- [ ] **Step 2: 实现 conv.py**

```python
"""Conv1d/Conv2d 算子 — spec §11.2"""
import torch
import torch.nn as nn
from src.operators import OperatorEntry, register


class Conv1dWrapper(nn.Module):
    """将 1D 向量视为单通道序列进行卷积"""

    def __init__(self, in_features: int, out_features: int,
                 kernel_size: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        x = mu.unsqueeze(0).unsqueeze(0)  # (1, 1, in_features)
        x = self.conv(x).squeeze(0).squeeze(0)  # (in_features,)
        return self.linear(x)


class Conv1dOperator:
    @staticmethod
    def build(in_features: int, out_features: int,
              kernel_size: int = 3, **kwargs) -> Conv1dWrapper:
        return Conv1dWrapper(in_features, out_features, kernel_size)

    @staticmethod
    def inference_grad(module: Conv1dWrapper, mu: torch.Tensor,
                       epsilon: torch.Tensor) -> torch.Tensor:
        """autograd fallback — spec §4.2b"""
        mu_req = mu.detach().requires_grad_(True)
        pred = module(mu_req)
        obs = epsilon + pred.detach()  # 还原 observation = ε + prediction
        L = 0.5 * ((obs - pred) ** 2).sum()
        grad = torch.autograd.grad(L, mu_req)[0]
        return -grad


register("conv1d", OperatorEntry(
    build=Conv1dOperator.build,
    inference_grad=Conv1dOperator.inference_grad,
))
```

- [ ] **Step 3: 运行测试确认通过**

- [ ] **Step 4: 提交**
```bash
git add src/operators/conv.py tests/test_operators.py
git commit -m "Task 11: Conv1d 算子 — spec §11.2"
```

---

### Task 12: MetaLearner（spec §7）

**Files:**
- Create: `src/meta.py`
- Create: `tests/test_meta.py`

- [ ] **Step 1: 写测试 — test_meta.py**

```python
"""测试元学习 — spec §7"""
import torch
import pytest
from src.meta import MetaLearner, MetaSignals


class TestMetaLearner:
    def test_creation(self):
        ml = MetaLearner(signal_dim=10)
        assert ml is not None

    def test_produces_adjustment(self):
        ml = MetaLearner(signal_dim=10)
        signals = MetaSignals(
            eps_mean=0.5, eps_trend=-0.01, eps_variance=0.1,
            convergence_steps=5, mu_change_rate=0.1,
            fm_current=0.1, fm_trend=0.01, energy=500,
            peer_fm_rank=1, peer_count=3,
        )
        adj = ml.suggest(signals)
        assert "lr" in adj
        assert "inference_alpha" in adj

    def test_adjustment_bounded(self):
        """单次调整不超过当前值 20% — spec §7.6"""
        ml = MetaLearner(signal_dim=10)
        signals = MetaSignals(
            eps_mean=10.0, eps_trend=-1.0, eps_variance=5.0,
            convergence_steps=5, mu_change_rate=0.5,
            fm_current=-1.0, fm_trend=-0.5, energy=500,
            peer_fm_rank=5, peer_count=5,
        )
        adj = ml.suggest(signals)
        for key, multiplier in adj.items():
            assert 0.8 <= multiplier <= 1.2, f"{key} adjustment {multiplier} out of bounds"

    def test_learn_updates_weights(self):
        """learn() 应更新元学习权重 — spec §7.4"""
        ml = MetaLearner(signal_dim=10)
        signals = MetaSignals(
            eps_mean=0.5, eps_trend=-0.01, eps_variance=0.1,
            convergence_steps=5, mu_change_rate=0.1,
            fm_current=0.1, fm_trend=0.01, energy=500,
            peer_fm_rank=1, peer_count=3,
        )
        w_before = ml.W.weight.data.clone()
        ml.learn(delta_actual=0.5, delta_predicted=0.1, signals=signals)
        assert not torch.allclose(w_before, ml.W.weight.data), "learn() 应修改权重"
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现 meta.py**

```python
"""元学习系统 — spec §7"""
from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class MetaSignals:
    """元学习输入信号 — spec §7.2"""
    eps_mean: float
    eps_trend: float
    eps_variance: float
    convergence_steps: float
    mu_change_rate: float
    fm_current: float
    fm_trend: float
    energy: float
    peer_fm_rank: float
    peer_count: float

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([
            self.eps_mean, self.eps_trend, self.eps_variance,
            self.convergence_steps, self.mu_change_rate,
            self.fm_current, self.fm_trend, self.energy,
            self.peer_fm_rank, self.peer_count,
        ])


class MetaLearner:
    """元学习器 — 学习如何学习 — spec §7

    预测编码递归应用: 预测调整效果，从元预测误差中学习。
    """

    # 输出参数名
    OUTPUT_PARAMS = ["lr", "inference_alpha", "inference_steps", "mutation_rate"]

    def __init__(self, signal_dim: int = 10, meta_lr: float = 0.01):
        self.meta_lr = meta_lr
        self.W = nn.Linear(signal_dim, len(self.OUTPUT_PARAMS), bias=True)
        nn.init.zeros_(self.W.weight)
        nn.init.zeros_(self.W.bias)
        self._last_prediction: torch.Tensor | None = None

    def suggest(self, signals: MetaSignals) -> dict[str, float]:
        """产生基因组参数的调整建议 — spec §7.3

        返回各参数的乘数（1.0 = 不变，>1 增大，<1 减小）
        """
        x = signals.to_tensor()
        with torch.no_grad():
            raw = self.W(x)
            # tanh 限制到 [-0.2, 0.2]，加 1 得到 [0.8, 1.2] — spec §7.6
            multipliers = 1.0 + 0.2 * torch.tanh(raw)
        return {
            name: multipliers[i].item()
            for i, name in enumerate(self.OUTPUT_PARAMS)
        }

    def learn(self, delta_actual: float, delta_predicted: float,
              signals: MetaSignals):
        """元学习更新 — spec §7.4"""
        meta_error = delta_actual - delta_predicted
        x = signals.to_tensor()
        with torch.no_grad():
            # Δmeta_W = +meta_lr · 元预测误差 · signalsᵀ — spec §7.4
            # meta_error 是标量，x 是 (signal_dim,)，broadcast 到 (output_dim, signal_dim)
            delta = self.meta_lr * meta_error * x.unsqueeze(0)
            self.W.weight.data += delta
```

- [ ] **Step 4: 运行测试确认通过**

- [ ] **Step 5: 提交**
```bash
git add src/meta.py tests/test_meta.py
git commit -m "Task 12: MetaLearner 元学习系统 — spec §7"
```

---

## Chunk 4: 适配器 + 端到端验证（Phase E）

### Task 13: 数据适配器（spec §8）

**Files:**
- Create: `src/adapters/image.py`
- Create: `src/adapters/sequence.py`
- Create: `src/adapters/__init__.py` (重写)
- Create: `tests/test_adapters.py`

- [ ] **Step 1: 写测试 — test_adapters.py**

```python
"""测试数据适配器 — spec §8"""
import torch
import pytest
from src.adapters.image import ImageAdapter
from src.adapters.sequence import SequenceAdapter
from src.receptor import ObservationFrame


class TestImageAdapter:
    def test_mnist_flatten(self):
        """MNIST 28×28 → 784 + 10 one-hot — spec §8.4"""
        adapter = ImageAdapter(num_classes=10)
        img = torch.randn(28, 28)
        frame = adapter.to_frame(img, label=3, timestamp=0)
        assert frame.raw.shape == (794,)  # 784 + 10

    def test_inference_mode(self):
        """推理时标签区域为零 — spec §8.4"""
        adapter = ImageAdapter(num_classes=10)
        img = torch.randn(28, 28)
        frame = adapter.to_frame(img, label=None, timestamp=0)
        assert frame.raw[-10:].sum() == 0

    def test_cifar10_flatten(self):
        adapter = ImageAdapter(num_classes=10)
        img = torch.randn(3, 32, 32)
        frame = adapter.to_frame(img, label=5, timestamp=0)
        assert frame.raw.shape == (3082,)  # 3072 + 10


class TestSequenceAdapter:
    def test_1d_passthrough(self):
        adapter = SequenceAdapter()
        data = torch.randn(100)
        frame = adapter.to_frame(data, timestamp=0)
        assert frame.raw.shape == (100,)
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 实现适配器**

`src/adapters/__init__.py`:
```python
"""数据适配器 — 系统边界的数据转换 — spec §8.1"""
```

`src/adapters/image.py`:
```python
"""图像适配器 — spec §8"""
import torch
from src.receptor import ObservationFrame


class ImageAdapter:
    """将图像数据转为 ObservationFrame — spec §8.1, §8.4"""

    def __init__(self, num_classes: int = 10):
        self.num_classes = num_classes

    def to_frame(self, image: torch.Tensor, label: int | None = None,
                 timestamp: int = 0) -> ObservationFrame:
        flat = image.flatten().float()
        if self.num_classes > 0:
            if label is not None:
                onehot = torch.zeros(self.num_classes)
                onehot[label] = 1.0
            else:
                onehot = torch.zeros(self.num_classes)
            flat = torch.cat([flat, onehot])
        return ObservationFrame(raw=flat, timestamp=timestamp)
```

`src/adapters/sequence.py`:
```python
"""序列适配器 — spec §8"""
import torch
from src.receptor import ObservationFrame


class SequenceAdapter:
    """将 1D 序列数据转为 ObservationFrame"""

    def to_frame(self, data: torch.Tensor,
                 timestamp: int = 0) -> ObservationFrame:
        return ObservationFrame(raw=data.flatten().float(), timestamp=timestamp)
```

- [ ] **Step 4: 运行测试确认通过**

- [ ] **Step 5: 提交**
```bash
git add src/adapters/ tests/test_adapters.py
git commit -m "Task 13: 数据适配器（Image + Sequence）— spec §8"
```

---

### Task 14: 更新 __init__.py + 全量测试

**Files:**
- Modify: `src/__init__.py`

- [ ] **Step 1: 重写 __init__.py**

```python
"""SEIA v2 — 标准预测编码 + 混合进化架构"""
from src.cell import Cell, CellState
from src.genome import Genome, LayerGene, SEED_GENOME
from src.genome import build_generative_model, mutate_numeric, mutate_structure
from src.config import SystemConfig, PARAM_CONSTRAINTS, clamp_param
from src.receptor import Receptor, ObservationFrame
from src.link import Link, LinkGenome
from src.evaluation import compute_fm, compute_energy
from src.system import System
from src.library import OperatorLibrary
from src.meta import MetaLearner, MetaSignals

# 确保算子注册
import src.operators.linear  # noqa: F401
import src.operators.conv  # noqa: F401

__all__ = [
    "Cell", "CellState",
    "Genome", "LayerGene", "SEED_GENOME",
    "build_generative_model", "mutate_numeric", "mutate_structure",
    "SystemConfig", "PARAM_CONSTRAINTS", "clamp_param",
    "Receptor", "ObservationFrame",
    "Link", "LinkGenome",
    "compute_fm", "compute_energy",
    "System",
    "OperatorLibrary",
    "MetaLearner", "MetaSignals",
]
```

- [ ] **Step 2: 运行全量测试**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v --ignore=tests/v1_archive'
```
预期：全部通过（~60 tests）

- [ ] **Step 3: 提交**
```bash
git add src/__init__.py
git commit -m "Task 14: 更新公开 API + 全量测试通过"
```

---

### Task 15: MNIST 端到端实验

**Files:**
- Create: `experiments/step30_v2_mnist.py`

- [ ] **Step 1: 写实验脚本**

```python
"""Step 30: SEIA v2 MNIST 端到端验证

成功标准:
- MNIST ≥ 80%

使用 MNISTGenerator 流式 API（step() 返回 input_frame, target_frame）。
MNISTGenerator 已处理帧构造（784 像素 + 10 one-hot = 794 维），
不需要 ImageAdapter。
"""
import torch
from src.system import System
from src.config import SystemConfig
from src.data import MNISTGenerator
from src.receptor import ObservationFrame


def run_experiment():
    config = SystemConfig(
        meta_enabled=False,  # 先不开元学习
        max_cells=50,
    )
    obs_dim = 794  # 784 pixels + 10 one-hot

    system = System(obs_dim=obs_dim, config=config)

    # 训练数据: input_semantic_dropout=1.0 表示输入帧语义区域掩码
    gen = MNISTGenerator(
        perception_width=784,
        semantic_width=10,
        block_size=100,
        train=True,
        data_root="/tmp/mnist",
        input_semantic_dropout=1.0,
    )

    # 训练: 使用 target_frame（含完整标签）作为 observation
    print("=== 训练 ===")
    for epoch in range(5):
        correct = 0
        total = 0
        for i in range(1000):
            input_frame, target_frame = gen.step()
            obs = ObservationFrame(raw=target_frame, timestamp=epoch * 1000 + i)
            system.step(obs)

            # 检查重建预测
            root = system.cells[0]
            pred = root.W(root.mu)
            pred_label = pred[-10:].argmax().item()
            true_label = target_frame[-10:].argmax().item()
            if pred_label == true_label:
                correct += 1
            total += 1

        acc = correct / total * 100
        print(f"Epoch {epoch}: acc={acc:.1f}%, cells={len(system.cells)}")

    # 测试: 使用 input_frame（语义区域已掩码为零）
    # 系统通过推理填补标签区域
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
        # 仅推理，不学习
        obs = ObservationFrame(raw=input_frame, timestamp=10000 + i)
        root = system.cells[0]
        root.infer(obs, steps=20)  # 更多推理步数提高收敛
        pred = root.W(root.mu)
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

- [ ] **Step 2: 运行实验**
```bash
bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step30_v2_mnist.py'
```
预期输出: 每 epoch 打印训练准确率和 Cell 数，最后打印测试准确率。目标 ≥80%。
如未达标，分析原因（lr/inference_steps/推理步数不足等），调参后重试。

- [ ] **Step 3: 记录结果到 devlog**
```bash
# 根据实验结果写入 devlog/step30-findings.md
```

- [ ] **Step 4: 提交**
```bash
git add experiments/step30_v2_mnist.py
git commit -m "Task 15: MNIST 端到端实验脚本"
```

---

## 成功标准总表

| Phase | 标准 | 验证方式 |
|-------|------|---------|
| A | PC 推理收敛 | `test_pc_inference_converges` |
| A | 学习降误差 | `test_learn_reduces_error_over_time` |
| A | 解析梯度正确 | `test_inference_grad_matches_autograd` |
| B | Link 交换改善预测 | `test_symmetric_exchange` |
| B | System 运行不崩溃 | `test_single_step`, `test_multi_step_reduces_error` |
| B | EXPAND 分裂可触发 | `test_expand_direct` |
| C | FM 评价合理 | `test_positive_fm_when_error_decreasing` |
| C | 算子库工作 | `test_archive_and_retrieve` |
| D | 元学习安全约束 | `test_adjustment_bounded` |
| D | 元学习权重更新 | `test_learn_updates_weights` |
| E | MNIST ≥80% | `step30_v2_mnist.py` |
| E | CIFAR-10 >21% | 后续实验 |
| E | 跨域切换后自恢复 | 后续实验 |
| E | meta=True vs False 可量化差异 | 后续实验 |
