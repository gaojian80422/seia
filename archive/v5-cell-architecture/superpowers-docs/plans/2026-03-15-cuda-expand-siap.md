# CUDA + EXPAND 修复 + SI/AP 实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 三项基础设施改进：全链路 CUDA 支持、EXPAND 感受器下限保护、SI/AP 评价维度实现

**Architecture:** SystemConfig 集中管理 device，向下传播给 Cell/PCLayer/Link。EXPAND 加 `2*min_receptor_length` 检查。SI/AP 在 evaluation.py 中实现，System 集成淘汰决策。

**Tech Stack:** Python 3.10+, PyTorch 2.7.1, CUDA (Iluvatar MR-V100)

**Spec:** `docs/superpowers/specs/2026-03-15-cuda-expand-siap-design.md`

---

## Chunk 1: CUDA 支持

### Task 1: SystemConfig 新增 device 字段 + EXPAND/淘汰参数

**Files:**
- Modify: `src/config.py`
- Test: `tests/test_config.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_config.py 追加

def test_device_field():
    from src.config import SystemConfig
    cfg = SystemConfig()
    assert cfg.device == "auto"
    cfg2 = SystemConfig(device="cpu")
    assert cfg2.device == "cpu"

def test_expand_and_recycle_fields():
    from src.config import SystemConfig
    cfg = SystemConfig()
    assert cfg.min_receptor_length == 0
    assert cfg.si_threshold == 0.3
    assert cfg.ap_threshold == 0.01
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_config.py::test_device_field tests/test_config.py::test_expand_and_recycle_fields -v'`

- [ ] **Step 3: 实现**

在 `src/config.py` 的 `SystemConfig` 中追加：

```python
    # EXPAND 感受器下限（见 §5.1）
    min_receptor_length: int = 0            # 0=自适应: max(obs_dim//16, 4)
    # 淘汰阈值（见 §6.4）
    si_threshold: float = 0.3
    ap_threshold: float = 0.01
    # 设备
    device: str = "auto"                    # "auto" | "cuda" | "cpu"
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_config.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/config.py tests/test_config.py
git commit -m "feat: SystemConfig 新增 device/min_receptor_length/si_threshold/ap_threshold"
```

---

### Task 2: PCLayer 接收 device 参数

**Files:**
- Modify: `src/pc_layer.py`
- Test: `tests/test_pc_layer.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_pc_layer.py 追加

def test_pc_layer_device_cpu():
    """PCLayer 在指定 device 上创建 mu/epsilon"""
    import torch
    import torch.nn as nn
    from src.pc_layer import PCLayer
    W = nn.Linear(8, 16, bias=False)
    layer = PCLayer(W=W, activation_fn=None, in_features=8, out_features=16,
                    operator_name="linear", device=torch.device("cpu"))
    assert layer.mu.device == torch.device("cpu")
    assert layer.epsilon.device == torch.device("cpu")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_pc_layer.py::test_pc_layer_device_cpu -v'`
Expected: FAIL — `TypeError: __init__() got an unexpected keyword argument 'device'`

- [ ] **Step 3: 实现**

修改 `src/pc_layer.py` 的 `PCLayer.__init__`：

```python
    def __init__(self, W: nn.Module, activation_fn: nn.Module | None,
                 in_features: int, out_features: int, operator_name: str,
                 device: torch.device | None = None):
        self.W = W.to(device) if device is not None else W
        self.activation_fn = activation_fn
        self.in_features = in_features
        self.out_features = out_features
        self.operator_name = operator_name
        self.device = device or torch.device("cpu")
        self.mu = torch.zeros(in_features, device=self.device)
        self.epsilon = torch.zeros(out_features, device=self.device)
        self._mu_below: torch.Tensor | None = None
```

- [ ] **Step 4: 运行全部 PCLayer 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_pc_layer.py -v'`
Expected: 全部 PASS（旧测试不传 device 参数，默认 None → cpu，兼容）

- [ ] **Step 5: 提交**

```bash
git add src/pc_layer.py tests/test_pc_layer.py
git commit -m "feat: PCLayer 接收 device 参数，mu/epsilon/W 在指定设备上创建"
```

---

### Task 3: build_generative_model 传递 device

**Files:**
- Modify: `src/genome.py`
- Test: `tests/test_genome.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_genome.py 追加

def test_build_generative_model_device():
    """build_generative_model 传递 device 到 PCLayer"""
    import torch
    from src.genome import Genome, LayerGene, build_generative_model
    genome = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
    layers = build_generative_model(genome, obs_dim=16, device=torch.device("cpu"))
    assert layers[0].device == torch.device("cpu")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_genome.py::test_build_generative_model_device -v'`

- [ ] **Step 3: 实现**

修改 `src/genome.py` 的 `build_generative_model` 签名和 PCLayer 构造：

```python
def build_generative_model(genome: Genome, obs_dim: int,
                           device: torch.device | None = None) -> list:
```

在函数末尾 `PCLayer(...)` 调用中加 `device=device`：

```python
        pc_layers.append(PCLayer(
            W=W,
            activation_fn=activation_fn,
            in_features=gene.in_features,
            out_features=gene.out_features,
            operator_name=gene.operator,
            device=device,
        ))
```

需在文件顶部加 `import torch`。

- [ ] **Step 4: 运行全部 genome 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_genome.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/genome.py tests/test_genome.py
git commit -m "feat: build_generative_model 接收并传递 device 参数"
```

---

### Task 4: Cell 接收 device 参数

**Files:**
- Modify: `src/cell.py`
- Test: `tests/test_cell.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_cell.py 追加

def test_cell_device():
    """Cell 在指定 device 上创建"""
    import torch
    from src.cell import Cell
    from src.genome import SEED_GENOME
    from src.receptor import Receptor
    import copy
    genome = copy.deepcopy(SEED_GENOME)
    receptor = Receptor(offset=0, length=32, stride=1)
    cell = Cell(genome=genome, receptor=receptor, device=torch.device("cpu"))
    assert cell.device == torch.device("cpu")
    assert cell.mu.device == torch.device("cpu")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_cell.py::test_cell_device -v'`

- [ ] **Step 3: 实现**

修改 `src/cell.py` 的 `Cell.__init__`：

```python
    def __init__(self, genome: Genome, receptor: Receptor | None,
                 meta_learner=None, device: torch.device | None = None):
        self.genome = genome
        self.receptor = receptor
        self.meta_learner = meta_learner
        self.device = device or torch.device("cpu")

        # 计算核心
        obs_dim = receptor.output_dim if receptor else genome.width
        self.pc_layers = build_generative_model(genome, obs_dim, device=self.device)
```

同时修改 `_rebuild_pc_layers` 传递 device：

```python
    def _rebuild_pc_layers(self):
        obs_dim = self.receptor.output_dim if self.receptor else self.genome.width
        return build_generative_model(self.genome, obs_dim, device=self.device)
```

- [ ] **Step 4: 运行全部 cell 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_cell.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/cell.py tests/test_cell.py
git commit -m "feat: Cell 接收 device 参数，传递给 build_generative_model"
```

---

### Task 5: Link 接收 device 参数

**Files:**
- Modify: `src/link.py`
- Test: `tests/test_link.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_link.py 追加

def test_link_device():
    """Link 在指定 device 上创建权重"""
    import torch
    from src.link import Link, LinkGenome
    link = Link(LinkGenome(bandwidth=4), device=torch.device("cpu"))
    assert link.W_ab.weight.device == torch.device("cpu")
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_link.py::test_link_device -v'`

- [ ] **Step 3: 实现**

修改 `src/link.py` 的 `Link.__init__`：

```python
    def __init__(self, genome: LinkGenome, device: torch.device | None = None):
        self.genome = genome
        self.device = device or torch.device("cpu")
        bw = genome.bandwidth
        self.W_ab = nn.Linear(bw, bw, bias=False).to(self.device)
        self.W_ba = nn.Linear(bw, bw, bias=False).to(self.device)
        nn.init.uniform_(self.W_ab.weight, -0.01, 0.01)
        nn.init.uniform_(self.W_ba.weight, -0.01, 0.01)
```

- [ ] **Step 4: 运行全部 link 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_link.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/link.py tests/test_link.py
git commit -m "feat: Link 接收 device 参数"
```

---

### Task 6: System device 解析、传播和内部 tensor device

**Files:**
- Modify: `src/system.py`
- Test: `tests/test_system.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_system.py 追加

def test_system_device_cpu():
    """System 解析 device 并传给 Cell"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    system = System(obs_dim=16, config=SystemConfig(device="cpu"))
    assert system.device == torch.device("cpu")
    assert system.cells[0].device == torch.device("cpu")

def test_system_device_auto():
    """device='auto' 解析为可用设备"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    system = System(obs_dim=16, config=SystemConfig(device="auto"))
    expected = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    assert system.device == expected

def test_system_step_device():
    """System.step 中 obs 自动转 device"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    from src.receptor import ObservationFrame
    system = System(obs_dim=16, config=SystemConfig(device="cpu"))
    obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
    system.step(obs)  # 不报错即可
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::test_system_device_cpu tests/test_system.py::test_system_device_auto tests/test_system.py::test_system_step_device -v'`

- [ ] **Step 3: 实现**

修改 `src/system.py`：

**`__init__` 中解析 device 并传给 Cell**：

```python
    def __init__(self, obs_dim: int, config: SystemConfig | None = None,
                 seed_genome=None):
        import copy
        self.config = config or SystemConfig()
        self.obs_dim = obs_dim
        self.step_count = 0

        # 解析 device
        if self.config.device == "auto":
            import torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(self.config.device)

        # 解析 min_receptor_length
        if self.config.min_receptor_length == 0:
            self.min_receptor_length = max(obs_dim // 16, 4)
        else:
            self.min_receptor_length = self.config.min_receptor_length

        # 种子 Cell
        genome = copy.deepcopy(seed_genome or SEED_GENOME)
        receptor = Receptor(offset=0, length=obs_dim, stride=1)
        seed = Cell(genome=genome, receptor=receptor, device=self.device)
        self.cells: list[Cell] = [seed]
        self.link_endpoints: list[tuple[Link, Cell, Cell]] = []
```

**`step()` 入口统一 obs device**：

```python
    def step(self, obs: ObservationFrame):
        # obs device 统一（用 local var 避免修改传入对象）
        raw = obs.raw.to(self.device)
        obs = ObservationFrame(raw=raw, timestamp=obs.timestamp)
        # ... 其余不变
```

**`_infer_jacobi` 中 `torch.zeros` 加 device**：

```python
                    top_down = torch.zeros(cell.genome.width, device=self.device)
```

**`_expand` 中新建 Cell 和 Link 传 device**：

```python
        child = Cell(genome=child_genome, receptor=child_receptor, device=self.device)
        ...
        link = Link(LinkGenome(bandwidth=bw), device=self.device)
```

- [ ] **Step 4: 运行全部 system 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: System device 解析、传播、obs 自动转 device"
```

---

### Task 7: runner.py 适配 CUDA

**Files:**
- Modify: `experiments/runner.py`
- Test: `tests/test_runner.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_runner.py 追加

def test_runner_device_config():
    """ExperimentConfig 支持 device 字段"""
    cfg = ExperimentConfig(name="test", device="cpu")
    assert cfg.device == "cpu"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_runner.py::test_runner_device_config -v'`

- [ ] **Step 3: 实现**

在 `ExperimentConfig` 中追加 `device: str = "auto"` 字段。

在 `ExperimentRunner._build()` 中映射：

```python
        sys_config = SystemConfig(
            ...
            device=config.device,
        )
```

runner.py 的 `run()` 方法中：
- **训练阶段**：observation 的 `.to(device)` 由 System.step() 内部处理，无需额外改动
- **测试阶段**：直接调用 `root.infer(obs)`，绕过 System.step()，需手动转 device：

```python
        # 测试
        test_gen = self._make_generator(train=False, seed=123)
        correct = 0
        for i in range(config.test_samples):
            input_frame, target_frame = test_gen.step()
            # 测试阶段直接调 cell.infer，需手动转 device
            raw = input_frame.to(system.device)
            obs = ObservationFrame(raw=raw, timestamp=10000 + i)
            root = system.cells[0]
            root.infer(obs, steps=config.test_inference_steps)
```

注意：`system.device` 在 Task 6 中添加。

- [ ] **Step 4: 运行全部 runner 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_runner.py -v'`

- [ ] **Step 5: 提交**

```bash
git add experiments/runner.py tests/test_runner.py
git commit -m "feat: ExperimentConfig 支持 device 字段"
```

---

## Chunk 2: EXPAND 感受器下限修复

### Task 8: EXPAND min_receptor_length 检查

**Files:**
- Modify: `src/system.py`
- Test: `tests/test_system.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_system.py 追加

def test_expand_min_receptor_length():
    """receptor 太小时 _expand 返回 None"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    from src.receptor import ObservationFrame
    # min_receptor_length=100，obs_dim=100 → 2*100=200 > 100 → 不分裂
    config = SystemConfig(device="cpu", min_receptor_length=100)
    system = System(obs_dim=100, config=config)
    cell = system.cells[0]
    # 强制 warmup 完成并触发
    cell._warmup_done = True
    cell._baseline_mean = 0.0
    cell._baseline_std = 0.0
    result = system._expand(cell)
    assert result is None  # receptor.length=100 < 2*100=200

def test_expand_allows_large_receptor():
    """receptor 足够大时允许分裂"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    config = SystemConfig(device="cpu", min_receptor_length=10)
    system = System(obs_dim=100, config=config)
    cell = system.cells[0]
    result = system._expand(cell)
    assert result is not None  # receptor.length=100 >= 2*10=20
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::test_expand_min_receptor_length tests/test_system.py::test_expand_allows_large_receptor -v'`

- [ ] **Step 3: 实现**

修改 `src/system.py` 的 `_expand` 方法，在开头加检查：

```python
    def _expand(self, cell: Cell) -> Cell | None:
        """EXPAND 分裂 — spec §5.1, §5.6"""
        if cell.receptor is None or cell.receptor.length <= 1:
            return None
        if cell.receptor.length < 2 * self.min_receptor_length:
            return None  # 分裂后子代 receptor 太小
        ...
```

- [ ] **Step 4: 运行全部 system 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: EXPAND 感受器下限保护 — 防止过度分裂碎片化"
```

---

## Chunk 3: SI/AP 评价维度

### Task 9: compute_ap — 误差下降速率

**Files:**
- Modify: `src/evaluation.py`
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_evaluation.py 追加

def test_compute_ap_decreasing():
    """误差下降序列 → AP > 0"""
    from collections import deque
    from src.evaluation import compute_ap
    history = deque([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
    ap = compute_ap(history, window=10)
    assert ap > 0  # 误差下降 → 正 AP

def test_compute_ap_increasing():
    """误差上升序列 → AP < 0"""
    from collections import deque
    from src.evaluation import compute_ap
    history = deque([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
    ap = compute_ap(history, window=10)
    assert ap < 0

def test_compute_ap_short_history():
    """历史太短 → AP = 0"""
    from collections import deque
    from src.evaluation import compute_ap
    assert compute_ap(deque([1.0]), window=10) == 0.0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evaluation.py::test_compute_ap_decreasing tests/test_evaluation.py::test_compute_ap_increasing tests/test_evaluation.py::test_compute_ap_short_history -v'`

- [ ] **Step 3: 实现**

在 `src/evaluation.py` 追加：

```python
def compute_ap(error_history: deque, window: int = 20) -> float:
    """计算 AP（适应潜力）— spec §6.2

    AP = -slope(recent_errors)
    正值 = 误差在下降 = 高适应潜力

    Args:
        error_history: 预测误差历史
        window: 回归窗口大小

    Returns:
        AP 值
    """
    history = list(error_history)[-window:]
    n = len(history)
    if n < 2:
        return 0.0
    # 线性回归斜率: slope = (n*Σxy - Σx*Σy) / (n*Σx² - (Σx)²)
    sum_x = n * (n - 1) / 2
    sum_x2 = n * (n - 1) * (2 * n - 1) / 6
    sum_y = sum(history)
    sum_xy = sum(i * y for i, y in enumerate(history))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0:
        return 0.0
    slope = (n * sum_xy - sum_x * sum_y) / denom
    return -slope
```

- [ ] **Step 4: 运行全部 evaluation 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evaluation.py -v'`

- [ ] **Step 5: 提交**

```bash
git add src/evaluation.py tests/test_evaluation.py
git commit -m "feat: compute_ap — 适应潜力（误差下降速率）"
```

---

### Task 10: compute_si — 结构健全度

**Files:**
- Modify: `src/evaluation.py`
- Modify: `src/cell.py`（新增 mu_change_history）
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: Cell 新增 mu_change_history**

在 `src/cell.py` 的 `Cell.__init__` 自监控部分追加：

```python
        self.mu_change_history: deque[float] = deque(maxlen=200)
```

- [ ] **Step 2: 写失败测试**

```python
# tests/test_evaluation.py 追加

def test_compute_si_no_peers():
    """无 peer → coverage=0 → SI=0"""
    from src.evaluation import compute_si
    from src.cell import Cell
    from src.genome import SEED_GENOME
    from src.receptor import Receptor
    import copy
    cell = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
    cell.mu_change_history.extend([0.1] * 20)
    si = compute_si(cell, [cell])
    assert si == 0.0  # 无 peer 覆盖

def test_compute_si_full_overlap():
    """完全重叠 peer → coverage=1"""
    from src.evaluation import compute_si
    from src.cell import Cell
    from src.genome import SEED_GENOME
    from src.receptor import Receptor
    import copy
    cell_a = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
    cell_b = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
    cell_a.mu_change_history.extend([0.0] * 20)  # 完全稳定
    si = compute_si(cell_a, [cell_a, cell_b])
    assert si > 0.9  # coverage=1, stability≈1

def test_compute_si_no_history():
    """无 mu_change_history → stability 默认"""
    from src.evaluation import compute_si
    from src.cell import Cell
    from src.genome import SEED_GENOME
    from src.receptor import Receptor
    import copy
    cell_a = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
    cell_b = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
    si = compute_si(cell_a, [cell_a, cell_b])
    assert si >= 0.0
```

- [ ] **Step 3: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evaluation.py::test_compute_si_no_peers tests/test_evaluation.py::test_compute_si_full_overlap -v'`

- [ ] **Step 4: 实现**

在 `src/evaluation.py` 追加：

```python
def compute_si(cell, all_cells: list) -> float:
    """计算 SI（结构健全度）— spec §6.2

    SI = coverage × stability

    coverage: 该 Cell 感受野被其他 peer 覆盖的比例
    stability: 1 / (1 + mean(mu_change_history[-20:]))

    Args:
        cell: 目标 Cell
        all_cells: 系统中所有 Cell 列表

    Returns:
        SI 值 ∈ [0, 1]
    """
    # 冗余覆盖率
    if cell.receptor is None:
        return 0.0
    my_start = cell.receptor.offset
    my_end = my_start + cell.receptor.length * cell.receptor.stride
    my_indices = set(range(my_start, my_end, cell.receptor.stride))
    if not my_indices:
        return 0.0

    peer_covered = set()
    for other in all_cells:
        if other is cell or other.receptor is None:
            continue
        o_start = other.receptor.offset
        o_end = o_start + other.receptor.length * other.receptor.stride
        o_indices = set(range(o_start, o_end, other.receptor.stride))
        peer_covered |= (my_indices & o_indices)

    coverage = len(peer_covered) / len(my_indices)

    # 推理稳定性
    history = list(cell.mu_change_history)[-20:]
    if not history:
        stability = 1.0  # 无历史时默认稳定
    else:
        stability = 1.0 / (1.0 + sum(history) / len(history))

    return coverage * stability
```

- [ ] **Step 5: 运行全部 evaluation 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evaluation.py -v'`

- [ ] **Step 6: 提交**

```bash
git add src/evaluation.py src/cell.py tests/test_evaluation.py
git commit -m "feat: compute_si — 结构健全度（冗余覆盖率 × 推理稳定性）"
```

---

### Task 11: System 集成 mu_change 记录 + 淘汰决策

**Files:**
- Modify: `src/system.py`
- Test: `tests/test_system.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_system.py 追加

def test_mu_change_recorded():
    """System.step 后 Cell 的 mu_change_history 有记录"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    from src.receptor import ObservationFrame
    system = System(obs_dim=16, config=SystemConfig(device="cpu"))
    obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
    system.step(obs)
    assert len(system.cells[0].mu_change_history) == 1

def test_recycle_removes_bad_cell():
    """FM 持续为负且 SI/AP 低的 Cell 被淘汰"""
    import torch
    from src.system import System
    from src.config import SystemConfig
    from src.receptor import Receptor, ObservationFrame
    from src.cell import Cell
    from src.genome import SEED_GENOME
    import copy

    config = SystemConfig(device="cpu", recycle_patience=5,
                          si_threshold=0.3, ap_threshold=0.01)
    system = System(obs_dim=32, config=config)

    # 手动添加一个 "坏" cell
    bad_genome = copy.deepcopy(SEED_GENOME)
    bad_cell = Cell(genome=bad_genome, receptor=Receptor(0, 16, 1),
                    device=system.device)
    # 伪造持续负 FM 的历史
    bad_cell.error_history.extend([1.0, 1.0, 1.0, 1.0, 1.1, 1.1, 1.1, 1.1])
    bad_cell.mu_change_history.extend([10.0] * 20)  # 不稳定
    bad_cell._negative_fm_steps = config.recycle_patience + 1
    system.cells.append(bad_cell)
    assert len(system.cells) == 2

    system._structure_decisions()
    # 坏 cell 应被淘汰（仅在有多于 1 个 cell 时）
    assert len(system.cells) == 1
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::test_mu_change_recorded tests/test_system.py::test_recycle_removes_bad_cell -v'`

- [ ] **Step 3: 实现**

**Cell 新增 `_negative_fm_steps` 计数器**（在 `cell.py` `__init__` 中）：

```python
        self._negative_fm_steps: int = 0
```

**System.step() Phase 2 后记录 mu_change**：

在 `step()` 方法中，推理阶段前保存 mu 快照，推理后计算变化量：

```python
    def step(self, obs: ObservationFrame):
        obs.raw = obs.raw.to(self.device)

        # 记录推理前 mu
        mu_before = {id(c): c.mu.clone() for c in self.cells}

        # Phase 2: 推理
        if self.config.inference_mode == "jacobi":
            self._infer_jacobi(obs)
        else:
            self._infer_autonomous(obs)

        # 记录 mu 变化量
        for cell in self.cells:
            change = (cell.mu - mu_before[id(cell)]).norm().item()
            cell.mu_change_history.append(change)

        # Phase 3: 学习
        ...（不变）
```

**`_structure_decisions` 集成淘汰**：

```python
    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5, §6.4"""
        # === 淘汰（始终执行）===
        self._recycle_decisions()

        # === EXPAND（受 max_cells 限制）===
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

    def _recycle_decisions(self):
        """三维评价淘汰 — spec §6.4"""
        if len(self.cells) <= 1:
            return  # 保留至少 1 个 cell

        to_remove = []
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            # 计算 FM
            param_count = sum(
                p.numel() for layer in cell.pc_layers
                for p in (layer.W.parameters() if hasattr(layer.W, 'parameters') else [])
            )
            fm = compute_fm(cell.error_history, param_count, cell.genome.inference_steps)

            if fm > 0 or fm == 0.0:
                cell._negative_fm_steps = 0
                continue

            # FM < 0
            cell._negative_fm_steps += 1

            # SI/AP 保护检查
            si = compute_si(cell, self.cells)
            ap = compute_ap(cell.error_history)

            if si > self.config.si_threshold:
                continue  # KEEP_REDUNDANCY
            if ap > self.config.ap_threshold:
                continue  # KEEP_POTENTIAL
            if cell._negative_fm_steps >= self.config.recycle_patience:
                to_remove.append(cell)

        for cell in to_remove:
            self._recycle(cell)

    def _recycle(self, cell: Cell):
        """回收 Cell — spec §6.4"""
        # 1. 解除 link
        self.link_endpoints = [
            (link, a, b) for link, a, b in self.link_endpoints
            if a is not cell and b is not cell
        ]
        # 2. 子 Cell 变为 orphan
        for child in cell.children:
            child.parent = None
        # 3. 冻结 genome 归档（如果曾冻结且 archive 可用）
        # 4. 移除
        self.cells.remove(cell)
```

需在 `system.py` 顶部追加导入：

```python
from src.evaluation import compute_fm, compute_si, compute_ap
```

- [ ] **Step 4: 运行全部 system 测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'`

- [ ] **Step 5: 运行全部项目测试确认无回归**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`

- [ ] **Step 6: 提交**

```bash
git add src/system.py src/cell.py tests/test_system.py
git commit -m "feat: System 集成 mu_change 记录 + 三维评价淘汰决策"
```

---

### Task 12: 全量回归测试 + PROGRESS.md 更新

**Files:**
- Modify: `PROGRESS.md`

- [ ] **Step 1: 运行全部测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`
Expected: 全部通过

- [ ] **Step 2: 运行 CUDA 快速验证**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -c "
import torch, sys, os
sys.path.insert(0, \".\")
from experiments.runner import ExperimentConfig, ExperimentRunner
runner = ExperimentRunner(synthetic=True)
cfg = ExperimentConfig(name=\"cuda_test\", width=16, epochs=1, steps_per_epoch=10, test_samples=5, test_inference_steps=5, device=\"auto\")
result = runner.run(cfg)
print(f\"Device: {\"cuda\" if torch.cuda.is_available() else \"cpu\"}, acc={result.test_accuracy:.1f}%, time={result.duration_seconds:.2f}s\")
"'`

- [ ] **Step 3: 更新 PROGRESS.md**

- [ ] **Step 4: 提交**

```bash
git add PROGRESS.md
git commit -m "docs: Step 33 CUDA + EXPAND 修复 + SI/AP 实现完成"
```
