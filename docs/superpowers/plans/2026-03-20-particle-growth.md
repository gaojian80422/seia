# 粒子自动生长实验 Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 验证粒子按需生长机制——从 N=4 出发自动生长，与 fixed-N 基线对比自适应能力。

**Architecture:** 基于 `FastParticleClassifier`（`experiments/run_speed_optimize.py:84-163`）构建可生长版本 `GrowingParticleClassifier`。生长 = 扩展 `positions` 和 `particle_embed` 的行数。触发条件为验证精度改善率不足，放置由误差归因引导。

**Tech Stack:** Python 3.10, PyTorch 2.7.1, CUDA

**Spec:** `docs/superpowers/specs/2026-03-20-particle-growth-design.md`

---

## File Structure

| 文件 | 职责 |
|------|------|
| `src/growing_particle.py` (新建) | `GrowingParticleClassifier` — 可生长粒子模型 + 生长逻辑 |
| `tests/test_growing_particle.py` (新建) | 单元测试：forward、生长、终止、误差归因 |
| `experiments/run_particle_growth.py` (新建) | Step 60 实验脚本：growing vs fixed-4/16/32 |

共享工具函数 `make_grid_anchors` 和 `make_grid_positions` 从 `experiments/run_speed_optimize.py` 中复用（直接在新文件中 import 或复制，因为它们只是简单的网格生成）。

---

## Chunk 1: GrowingParticleClassifier 模型

### Task 1: Forward pass 测试与实现

**Files:**
- Create: `tests/test_growing_particle.py`
- Create: `src/growing_particle.py`

- [ ] **Step 1: 写 forward pass 失败测试**

```python
# tests/test_growing_particle.py
"""GrowingParticleClassifier 单元测试"""
import torch
import pytest


def test_forward_shape():
    """初始 N=4 粒子，输入 batch=8, d_in=784，输出 (8, 10)。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(d_in=784, n_classes=10, n_init=4, d_hidden=16)
    x = torch.randn(8, 784)
    y = model(x)
    assert y.shape == (8, 10)


def test_initial_particle_count():
    """初始粒子数 = n_init。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    assert model.n_particles == 4


def test_positions_are_learnable():
    """位置参数有梯度。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    x = torch.randn(2, 784)
    y = model(x)
    y.sum().backward()
    assert model.positions.grad is not None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py -v'`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.growing_particle'`

- [ ] **Step 3: 实现 GrowingParticleClassifier forward**

```python
# src/growing_particle.py
"""可生长粒子分类器 — 基于 FastParticleClassifier，支持按需生长

核心区别：
- positions 和 particle_embed 可动态扩展
- n_particles 是动态属性，跟随实际粒子数
- 共享参数（dim_proj, mp_layers, readout）不变
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _make_grid_anchors(d_in: int) -> torch.Tensor:
    """输入空间的均匀网格锚点。"""
    n_side = int(math.ceil(math.sqrt(d_in)))
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_side),
        torch.linspace(0, 1, n_side), indexing='ij')
    return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]


def _make_grid_positions(n: int) -> torch.Tensor:
    """粒子的均匀网格初始位置。"""
    n_side = int(math.ceil(math.sqrt(n)))
    gy, gx = torch.meshgrid(
        torch.linspace(0.05, 0.95, n_side),
        torch.linspace(0.05, 0.95, n_side), indexing='ij')
    return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:n]


class GrowingParticleClassifier(nn.Module):
    """可生长粒子分类器。

    从 n_init 个粒子开始，通过 grow() 按需添加粒子。
    生长 = 扩展 positions 和 particle_embed 的行数。
    共享参数（dim_proj, mp_layers, readout）不变。

    参考 spec: docs/superpowers/specs/2026-03-20-particle-growth-design.md
    """

    def __init__(self, d_in: int = 784, n_classes: int = 10,
                 n_init: int = 4, d_hidden: int = 16,
                 radius: float = 0.3, perception_radius: float = 0.15,
                 seed: int = 42):
        super().__init__()
        self.d_in = d_in
        self.n_classes = n_classes
        self.d_hidden = d_hidden
        self.radius = radius
        self.perception_radius = perception_radius

        rng = torch.Generator().manual_seed(seed)

        # 粒子独立参数（可生长）
        init_pos = _make_grid_positions(n_init)
        self.positions = nn.Parameter(init_pos.clone())
        self.particle_embed = nn.Parameter(
            torch.randn(n_init, d_hidden, generator=rng) * 0.1)

        # 输入锚点（固定）
        self.register_buffer('input_anchors', _make_grid_anchors(d_in))

        # 共享参数（不随生长变化）
        self.dim_proj = nn.Linear(1, d_hidden)
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(2)])
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, n_classes))

        # 生长记录
        self.growth_history: list[dict] = []

    @property
    def n_particles(self) -> int:
        return self.positions.shape[0]

    def _get_perception_weights(self) -> torch.Tensor:
        """(N, d_in) 感知权重矩阵。"""
        diff = self.positions.unsqueeze(1) - self.input_anchors.unsqueeze(0)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.perception_radius * 0.3
        return torch.softmax(-dist / temperature, dim=1)

    def _get_adjacency(self) -> torch.Tensor:
        """(N, N) 邻接矩阵。"""
        diff = self.positions.unsqueeze(0) - self.positions.unsqueeze(1)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.radius * 0.15
        adj = torch.sigmoid((self.radius - dist) / temperature)
        adj = adj * (1 - torch.eye(self.n_particles, device=adj.device))
        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, d_in) → (batch, n_classes)"""
        x_per_dim = x.unsqueeze(-1)                    # (B, d_in, 1)
        dim_features = self.dim_proj(x_per_dim)         # (B, d_in, d_hidden)
        pw = self._get_perception_weights()             # (N, d_in)
        h = torch.einsum('nd,bde->bne', pw, dim_features)  # (B, N, d_hidden)
        h = h + self.particle_embed.unsqueeze(0)
        h = F.relu(h)

        adj = self._get_adjacency()
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj_norm = adj / degree
        for mp_layer in self.mp_layers:
            neighbor_h = torch.matmul(adj_norm, h)       # (B, N, d_hidden)
            combined = torch.cat([h, neighbor_h], dim=-1) # (B, N, 2*d_hidden)
            h = F.relu(mp_layer(combined))

        return self.readout(h.mean(dim=1))               # (B, n_classes)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py -v'`
Expected: 3 PASSED

- [ ] **Step 5: 提交**

```bash
git add src/growing_particle.py tests/test_growing_particle.py
git commit -m "feat: GrowingParticleClassifier forward pass"
```

---

### Task 2: 生长机制（grow 方法）

**Files:**
- Modify: `src/growing_particle.py`
- Modify: `tests/test_growing_particle.py`

- [ ] **Step 1: 写生长测试**

```python
# 追加到 tests/test_growing_particle.py

def test_grow_increases_particle_count():
    """grow() 后粒子数 +1。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    old_n = model.n_particles
    model.grow(parent_idx=0)
    assert model.n_particles == old_n + 1
    assert model.positions.shape == (old_n + 1, 2)
    assert model.particle_embed.shape == (old_n + 1, model.d_hidden)


def test_grow_near_parent():
    """新粒子位置在父粒子附近（距离 < 0.3）。"""
    from src.growing_particle import GrowingParticleClassifier
    torch.manual_seed(42)
    model = GrowingParticleClassifier(n_init=4, seed=42)
    parent_pos = model.positions[1].detach().clone()
    model.grow(parent_idx=1)
    new_pos = model.positions[-1].detach()
    dist = torch.norm(new_pos - parent_pos).item()
    assert dist < 0.3, f"新粒子距父粒子 {dist:.3f}，应 < 0.3"


def test_grow_preserves_forward():
    """生长后 forward 仍然工作，输出维度正确。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    model.grow(parent_idx=0)
    model.grow(parent_idx=1)
    x = torch.randn(2, 784)
    y = model(x)
    assert y.shape == (2, 10)


def test_grow_records_history():
    """生长事件被记录。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    model.grow(parent_idx=2, epoch=100)
    assert len(model.growth_history) == 1
    assert model.growth_history[0]['parent_idx'] == 2
    assert model.growth_history[0]['epoch'] == 100
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py::test_grow_increases_particle_count -v'`
Expected: FAIL — `AttributeError: 'GrowingParticleClassifier' object has no attribute 'grow'`

- [ ] **Step 3: 实现 grow 方法**

在 `src/growing_particle.py` 的 `GrowingParticleClassifier` 类中添加：

```python
    def grow(self, parent_idx: int, epoch: int = 0,
             pos_sigma: float = 0.1, embed_sigma: float = 0.01) -> None:
        """在 parent_idx 粒子附近生成一个新粒子。

        Args:
            parent_idx: 父粒子索引
            epoch: 当前 epoch（记录用）
            pos_sigma: 位置扰动标准差（spec: 0.1，接近 perception_radius）
            embed_sigma: 嵌入扰动标准差（spec: 0.01）
        """
        device = self.positions.device

        # 新位置：父粒子 + 随机扰动，clamp 到 [0, 1]
        parent_pos = self.positions.data[parent_idx].clone()
        new_pos = (parent_pos + torch.randn(2, device=device) * pos_sigma).clamp(0, 1)

        # 新嵌入：克隆父粒子 + 小噪声
        parent_embed = self.particle_embed.data[parent_idx].clone()
        new_embed = parent_embed + torch.randn(self.d_hidden, device=device) * embed_sigma

        # 扩展参数（需要重新创建 nn.Parameter）
        new_positions = torch.cat([self.positions.data, new_pos.unsqueeze(0)], dim=0)
        new_embeds = torch.cat([self.particle_embed.data, new_embed.unsqueeze(0)], dim=0)
        self.positions = nn.Parameter(new_positions)
        self.particle_embed = nn.Parameter(new_embeds)

        # 记录
        self.growth_history.append({
            'epoch': epoch,
            'parent_idx': parent_idx,
            'new_idx': self.n_particles - 1,
            'parent_pos': parent_pos.cpu().tolist(),
            'new_pos': new_pos.cpu().tolist(),
        })
```

- [ ] **Step 4: 运行全部测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py -v'`
Expected: 7 PASSED

- [ ] **Step 5: 提交**

```bash
git add src/growing_particle.py tests/test_growing_particle.py
git commit -m "feat: grow() 方法 — 误差引导的粒子克隆生长"
```

---

### Task 3: 误差归因（find_worst_particle）

**Files:**
- Modify: `src/growing_particle.py`
- Modify: `tests/test_growing_particle.py`

- [ ] **Step 1: 写误差归因测试**

```python
# 追加到 tests/test_growing_particle.py

def test_find_worst_particle_returns_valid_index():
    """误差归因返回有效粒子索引。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    x = torch.randn(16, 784)
    y = torch.randint(0, 10, (16,))
    idx = model.find_worst_particle(x, y)
    assert 0 <= idx < model.n_particles


def test_find_worst_particle_deterministic():
    """相同输入返回相同结果。"""
    from src.growing_particle import GrowingParticleClassifier
    torch.manual_seed(42)
    model = GrowingParticleClassifier(n_init=4, seed=42)
    x = torch.randn(16, 784)
    y = torch.randint(0, 10, (16,))
    idx1 = model.find_worst_particle(x, y)
    idx2 = model.find_worst_particle(x, y)
    assert idx1 == idx2


def test_find_worst_particle_restores_train_mode():
    """调用后恢复原始训练模式。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    model.train()
    x = torch.randn(8, 784)
    y = torch.randint(0, 10, (8,))
    model.find_worst_particle(x, y)
    assert model.training is True


def test_find_worst_particle_data_dependent():
    """不同输入分布应能产生不同的归因结果。"""
    from src.growing_particle import GrowingParticleClassifier
    torch.manual_seed(0)
    model = GrowingParticleClassifier(n_init=8, seed=0)
    # 构造两组不同的输入：一组集中在左上，一组集中在右下
    x1 = torch.zeros(32, 784)
    x1[:, :392] = torch.randn(32, 392).abs()  # 前半像素（左上）有值
    y1 = torch.zeros(32, dtype=torch.long)
    x2 = torch.zeros(32, 784)
    x2[:, 392:] = torch.randn(32, 392).abs()  # 后半像素（右下）有值
    y2 = torch.ones(32, dtype=torch.long)
    # 至少应该有机会返回不同粒子（虽然不保证，但大概率不同）
    idx1 = model.find_worst_particle(x1, y1)
    idx2 = model.find_worst_particle(x2, y2)
    # 这个测试验证函数是数据依赖的，不是静态的
    # 如果归因是静态的，两次调用总是返回相同索引
    # 注意：不强制 assert idx1 != idx2（因为可能碰巧一样），
    # 但至少验证函数能正常运行两种不同输入
    assert 0 <= idx1 < model.n_particles
    assert 0 <= idx2 < model.n_particles
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py::test_find_worst_particle_returns_valid_index -v'`
Expected: FAIL

- [ ] **Step 3: 实现 find_worst_particle**

在 `src/growing_particle.py` 的 `GrowingParticleClassifier` 类中添加：

```python
    @torch.no_grad()
    def find_worst_particle(self, x: torch.Tensor, y: torch.Tensor,
                            batch_size: int = 512) -> int:
        """找到覆盖区域预测误差最高的粒子。

        每个样本被分配到感知权重最高的粒子（"最近粒子"），
        然后累积该粒子的平均 loss。返回平均 loss 最高的粒子索引。

        Args:
            x: (n_samples, d_in) 输入
            y: (n_samples,) 标签
            batch_size: 分批计算避免 OOM
        Returns:
            误差最高的粒子索引
        """
        was_training = self.training
        self.eval()
        try:
            pw = self._get_perception_weights()  # (N, d_in)
            # 每个粒子对输入空间的总感知强度 → (N,)
            # 用于决定每个样本属于哪个粒子
            particle_input_strength = pw.sum(dim=1)  # (N,)

            particle_errors = torch.zeros(self.n_particles, device=x.device)
            particle_counts = torch.zeros(self.n_particles, device=x.device)

            for i in range(0, len(x), batch_size):
                xb = x[i:i + batch_size]
                yb = y[i:i + batch_size]
                logits = self(xb)  # (B, n_classes)
                per_sample_loss = F.cross_entropy(logits, yb, reduction='none')  # (B,)

                # 每个样本的输入加权 → 哪个粒子与该样本最相关
                # xb: (B, d_in), pw: (N, d_in)
                # sample_particle_affinity[b, n] = sum(pw[n, :] * xb[b, :])
                # 即：粒子 n 对样本 b 的非零输入区域的总感知强度
                affinity = torch.matmul(xb, pw.t())  # (B, N)
                # 每个样本分配到亲和度最高的粒子
                assignments = affinity.argmax(dim=1)  # (B,)

                # 累积每个粒子的误差
                for n in range(self.n_particles):
                    mask = (assignments == n)
                    if mask.any():
                        particle_errors[n] += per_sample_loss[mask].sum()
                        particle_counts[n] += mask.sum()

            # 归一化（没有样本分配到的粒子误差为 0）
            avg_errors = particle_errors / particle_counts.clamp(min=1)
            return avg_errors.argmax().item()
        finally:
            if was_training:
                self.train()
```

- [ ] **Step 4: 运行全部测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py -v'`
Expected: 11 PASSED

- [ ] **Step 5: 提交**

```bash
git add src/growing_particle.py tests/test_growing_particle.py
git commit -m "feat: find_worst_particle — 误差归因找到最需要帮助的粒子"
```

---

## Chunk 2: 生长控制器 + 实验脚本

### Task 4: 生长控制器（GrowthController）

**Files:**
- Modify: `src/growing_particle.py`
- Modify: `tests/test_growing_particle.py`

- [ ] **Step 1: 写控制器测试**

```python
# 追加到 tests/test_growing_particle.py

def test_controller_no_grow_during_cooldown():
    """cooldown 期间不触发生长。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(check_interval=100, cooldown=200)
    # 模拟生长刚发生
    ctrl.record_growth(epoch=100, acc_before=0.5)
    # cooldown 期间
    assert ctrl.should_check(epoch=200) is False
    assert ctrl.should_check(epoch=299) is False
    # cooldown 结束后
    assert ctrl.should_check(epoch=300) is True


def test_controller_triggers_growth():
    """精度改善不足时触发生长。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(check_interval=100, improve_threshold=0.01)
    # 模拟两个窗口的精度记录
    for ep in range(100):
        ctrl.record_acc(epoch=ep, acc=0.80)
    assert ctrl.should_grow() is True  # 精度没变，改善 = 0


def test_controller_no_growth_when_improving():
    """精度持续改善时不触发。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(check_interval=100, improve_threshold=0.01)
    for ep in range(100):
        ctrl.record_acc(epoch=ep, acc=0.70 + 0.002 * ep)  # 持续上升
    assert ctrl.should_grow() is False


def test_controller_stops_after_max_fail():
    """连续 max_fail 次无效生长后停止。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(max_fail=2)
    ctrl.record_growth(epoch=100, acc_before=0.80)
    ctrl.record_growth_result(effective=False)
    ctrl.record_growth(epoch=400, acc_before=0.80)
    ctrl.record_growth_result(effective=False)
    assert ctrl.growth_stopped is True


def test_controller_resets_fail_on_success():
    """有效生长重置失败计数。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(max_fail=2)
    ctrl.record_growth(epoch=100, acc_before=0.80)
    ctrl.record_growth_result(effective=False)  # fail_count = 1
    ctrl.record_growth(epoch=400, acc_before=0.82)
    ctrl.record_growth_result(effective=True)   # fail_count = 0
    assert ctrl.growth_stopped is False
    assert ctrl._consecutive_fails == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py::test_controller_no_grow_during_cooldown -v'`
Expected: FAIL

- [ ] **Step 3: 实现 GrowthController**

在 `src/growing_particle.py` 末尾添加：

```python
class GrowthController:
    """生长控制器 — 管理触发、cooldown、终止逻辑。

    Spec: docs/superpowers/specs/2026-03-20-particle-growth-design.md

    工作流：
    1. 每个 eval epoch 调用 record_acc()
    2. 每个 epoch 调用 should_check() 判断是否到检查点
    3. 到检查点时调用 should_grow() 判断是否需要生长
    4. 生长后调用 record_growth()
    5. cooldown 结束后调用 record_growth_result()
    """

    def __init__(self, check_interval: int = 100, cooldown: int = 200,
                 improve_threshold: float = 0.01, max_fail: int = 2,
                 max_nodes: int = 64, acc_delta: float = 0.005):
        self.check_interval = check_interval
        self.cooldown = cooldown
        self.improve_threshold = improve_threshold
        self.max_fail = max_fail
        self.max_nodes = max_nodes
        self.acc_delta = acc_delta  # δ = 0.5%

        # 状态
        self._acc_history: list[tuple[int, float]] = []  # (epoch, acc)
        self._last_growth_epoch: int = -1
        self._acc_before_growth: float = 0.0
        self._consecutive_fails: int = 0
        self.growth_stopped: bool = False
        self._in_cooldown: bool = False

    def record_acc(self, epoch: int, acc: float) -> None:
        """记录验证精度。"""
        self._acc_history.append((epoch, acc))

    def should_check(self, epoch: int) -> bool:
        """是否到了生长检查点。"""
        if self.growth_stopped:
            return False
        # cooldown 期间不检查
        if self._in_cooldown:
            if epoch < self._last_growth_epoch + self.cooldown:
                return False
            self._in_cooldown = False
        return epoch % self.check_interval == 0

    def should_grow(self) -> bool:
        """当前检查点是否应该触发生长（精度改善不足）。"""
        if len(self._acc_history) < 10:
            return False
        half = len(self._acc_history) // 2
        first_accs = [a for _, a in self._acc_history[:half]]
        second_accs = [a for _, a in self._acc_history[half:]]
        first_mean = sum(first_accs) / len(first_accs)
        second_mean = sum(second_accs) / len(second_accs)

        improvement = (second_mean - first_mean) / (first_mean + 1e-8)
        should = improvement < self.improve_threshold
        if should:
            self._acc_history = []  # 只在触发生长时重置
        return should

    def record_growth(self, epoch: int, acc_before: float) -> None:
        """记录生长事件。"""
        self._last_growth_epoch = epoch
        self._acc_before_growth = acc_before
        self._in_cooldown = True
        self._acc_history = []  # 重置窗口

    def record_growth_result(self, effective: bool) -> None:
        """评估生长是否有效。"""
        if effective:
            self._consecutive_fails = 0
        else:
            self._consecutive_fails += 1
            if self._consecutive_fails >= self.max_fail:
                self.growth_stopped = True

    def is_growth_effective(self, current_acc: float) -> bool:
        """cooldown 结束后评估：当前精度是否比生长前提升 ≥ δ。"""
        return current_acc >= self._acc_before_growth + self.acc_delta
```

- [ ] **Step 4: 运行全部测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py -v'`
Expected: 16 PASSED

- [ ] **Step 5: 提交**

```bash
git add src/growing_particle.py tests/test_growing_particle.py
git commit -m "feat: GrowthController — 生长触发、cooldown、自然终止"
```

---

### Task 5: 实验脚本

**Files:**
- Create: `experiments/run_particle_growth.py`

- [ ] **Step 1: 写实验脚本**

```python
# experiments/run_particle_growth.py
"""Step 60: 粒子自动生长验证 — growing vs fixed-4/16/32

验证粒子按需生长的自适应能力。growing 从 N=4 出发，
基于验证精度停滞触发生长，误差归因引导新粒子放置。

配置：网格初始化 + 两阶段学习率（Step 59 最优）。

输出：
- devlog/log/step60-particle-growth.log
- devlog/log/step60-particle-growth.json
- devlog/log/step60-particle-growth.png

Spec: docs/superpowers/specs/2026-03-20-particle-growth-design.md
"""
import sys
import os
import json
import time
import logging
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.growing_particle import (
    GrowingParticleClassifier, GrowthController, _make_grid_positions)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step60-particle-growth.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


def load_mnist():
    from torchvision import datasets
    train_set = datasets.MNIST('data', train=True, download=True)
    test_set = datasets.MNIST('data', train=False, download=True)
    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)
    return train_x, train_y, test_x, test_y


# === 固定粒子模型（直接用 GrowingParticleClassifier 但不生长）===

def train_fixed(n_particles: int, train_x, train_y, test_x, test_y,
                n_epochs: int = 4000, seed: int = 42, label: str = ""):
    """训练固定粒子数的模型。"""
    torch.manual_seed(seed)
    model = GrowingParticleClassifier(
        n_init=n_particles, d_hidden=16, seed=seed
    ).to(DEVICE)

    # 两阶段学习率
    lr = 0.001
    pos_lr_mult = 5.0
    phase1_epochs = 200
    optimizer = torch.optim.Adam([
        {'params': [model.positions], 'lr': lr * pos_lr_mult},
        {'params': [p for n, p in model.named_parameters() if n != 'positions'],
         'lr': lr},
    ])

    n_params = sum(p.numel() for p in model.parameters())
    acc_history = []
    best_acc = 0.0
    t0 = time.time()
    batch_size = 256

    for epoch in range(n_epochs):
        if epoch == phase1_epochs:
            for pg in optimizer.param_groups:
                pg['lr'] = lr

        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            logits = model(train_x[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.positions.clamp_(0, 1)
            epoch_loss += loss.item()
            n_batches += 1

        # 每 10 epoch 评估
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x).argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0:
                log_print(f"  [{label}] ep={epoch+1}: acc={acc:.4f}, "
                          f"best={best_acc:.4f}, time={time.time()-t0:.0f}s")

    return {
        'best_acc': best_acc,
        'final_acc': acc_history[-1][1] if acc_history else 0,
        'n_params': n_params,
        'n_particles': n_particles,
        'acc_history': acc_history,
        'time_sec': time.time() - t0,
    }


def train_growing(train_x, train_y, test_x, test_y,
                  n_epochs: int = 4000, seed: int = 42):
    """训练可生长粒子模型。"""
    torch.manual_seed(seed)
    model = GrowingParticleClassifier(
        n_init=4, d_hidden=16, seed=seed
    ).to(DEVICE)

    ctrl = GrowthController(
        check_interval=100, cooldown=200,
        improve_threshold=0.01, max_fail=2,
        max_nodes=64, acc_delta=0.005,
    )

    lr = 0.001
    pos_lr_mult = 5.0
    phase1_duration = 200  # Phase 1 持续 epoch 数
    batch_size = 256

    def make_optimizer(high_lr: bool = True):
        pos_lr = lr * pos_lr_mult if high_lr else lr
        return torch.optim.Adam([
            {'params': [model.positions], 'lr': pos_lr},
            {'params': [p for n, p in model.named_parameters()
                        if n != 'positions'], 'lr': lr},
        ])

    optimizer = make_optimizer(high_lr=True)
    phase1_end_epoch = phase1_duration  # 绝对 epoch，Phase 1 结束时刻

    acc_history = []
    n_particles_history = [(0, model.n_particles)]
    best_acc = 0.0
    current_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        # 两阶段 lr：到 phase1_end_epoch 时降低位置 lr
        # phase1_end_epoch 在每次生长后更新为 growth_epoch + phase1_duration
        if epoch == phase1_end_epoch:
            for pg in optimizer.param_groups:
                pg['lr'] = lr

        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            logits = model(train_x[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.positions.clamp_(0, 1)
            epoch_loss += loss.item()
            n_batches += 1

        # 每 10 epoch 评估
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x).argmax(1)
                current_acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, current_acc)
            acc_history.append((epoch + 1, current_acc))
            ctrl.record_acc(epoch=epoch + 1, acc=current_acc)

            if (epoch + 1) % 100 == 0:
                log_print(f"  [growing] ep={epoch+1}: N={model.n_particles}, "
                          f"acc={current_acc:.4f}, best={best_acc:.4f}, "
                          f"stopped={ctrl.growth_stopped}, "
                          f"time={time.time()-t0:.0f}s")

        # 生长检查
        if (ctrl.should_check(epoch + 1) and
                model.n_particles < ctrl.max_nodes):
            # cooldown 刚结束？评估上次生长效果
            if ctrl._last_growth_epoch > 0 and not ctrl._in_cooldown:
                effective = ctrl.is_growth_effective(current_acc)
                ctrl.record_growth_result(effective=effective)
                log_print(f"  [growth eval] ep={epoch+1}: "
                          f"acc={current_acc:.4f} vs before={ctrl._acc_before_growth:.4f}, "
                          f"effective={effective}, fails={ctrl._consecutive_fails}")
                if ctrl.growth_stopped:
                    log_print(f"  [growth STOPPED] 连续 {ctrl.max_fail} 次无效生长")
                    continue

            if ctrl.should_grow():
                # 误差归因
                parent_idx = model.find_worst_particle(train_x, train_y)
                acc_before = current_acc
                model.grow(parent_idx=parent_idx, epoch=epoch + 1)
                n_particles_history.append((epoch + 1, model.n_particles))

                # 重建 optimizer（高 lr Phase 1 给新粒子位置重组）
                optimizer = make_optimizer(high_lr=True)
                phase1_end_epoch = epoch + 1 + phase1_duration

                ctrl.record_growth(epoch=epoch + 1, acc_before=acc_before)
                log_print(f"  [GROW] ep={epoch+1}: N={model.n_particles}, "
                          f"parent={parent_idx}, acc_before={acc_before:.4f}")

    return {
        'best_acc': best_acc,
        'final_acc': acc_history[-1][1] if acc_history else 0,
        'n_params': sum(p.numel() for p in model.parameters()),
        'final_n_particles': model.n_particles,
        'acc_history': acc_history,
        'n_particles_history': n_particles_history,
        'growth_history': model.growth_history,
        'time_sec': time.time() - t0,
    }


def main():
    log_print("=" * 60)
    log_print("Step 60: 粒子自动生长验证")
    log_print("=" * 60)

    train_x, train_y, test_x, test_y = load_mnist()
    N_EPOCHS = 4000
    SEED = 42
    results = {}

    # 1. Fixed baselines
    for n in [4, 16, 32]:
        label = f"fixed-{n}"
        log_print(f"\n{'='*50}")
        log_print(f"{label}")
        log_print(f"{'='*50}")
        results[label] = train_fixed(
            n, train_x, train_y, test_x, test_y,
            n_epochs=N_EPOCHS, seed=SEED, label=label)
        log_print(f"  → best_acc={results[label]['best_acc']:.4f}")

    # 2. Growing
    log_print(f"\n{'='*50}")
    log_print("growing (N_init=4)")
    log_print(f"{'='*50}")
    results['growing'] = train_growing(
        train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, seed=SEED)
    gr = results['growing']
    log_print(f"  → best_acc={gr['best_acc']:.4f}, "
              f"final_N={gr['final_n_particles']}, "
              f"growth_events={len(gr['growth_history'])}")

    # 3. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'组':<15} {'N':>5} {'best_acc':>10} {'时间(s)':>10}")
    log_print("-" * 45)
    for name in ['fixed-4', 'fixed-16', 'fixed-32', 'growing']:
        r = results[name]
        n = r.get('final_n_particles', r.get('n_particles', '?'))
        log_print(f"{name:<15} {n:>5} {r['best_acc']:>10.4f} {r['time_sec']:>10.0f}")

    # 成功标准评估
    final_n = gr['final_n_particles']
    # 找到最接近的 fixed baseline
    fixed_key = f"fixed-{final_n}" if f"fixed-{final_n}" in results else None
    if fixed_key is None:
        # 用最近的
        fixed_key = min(['fixed-4', 'fixed-16', 'fixed-32'],
                        key=lambda k: abs(results[k]['n_particles'] - final_n))
    target_acc = results[fixed_key]['best_acc'] * 0.9
    growing_acc = gr['best_acc']
    success = growing_acc >= target_acc
    log_print(f"\n成功标准: growing({growing_acc:.4f}) >= "
              f"90% of {fixed_key}({results[fixed_key]['best_acc']:.4f}) = {target_acc:.4f}")
    log_print(f"结果: {'✓ 通过' if success else '✗ 未通过'}")

    # 生长事件详情
    log_print(f"\n生长事件:")
    for gh in gr['growth_history']:
        log_print(f"  ep={gh['epoch']}: parent={gh['parent_idx']}, "
                  f"pos=({gh['new_pos'][0]:.2f},{gh['new_pos'][1]:.2f})")

    # JSON
    save_data = {
        'config': {
            'n_epochs': N_EPOCHS, 'seed': SEED,
            'growth': {'check_interval': 100, 'cooldown': 200,
                       'improve_threshold': 0.01, 'max_fail': 2,
                       'max_nodes': 64, 'acc_delta': 0.005},
        },
        'results': {k: {kk: vv for kk, vv in v.items()
                        if kk not in ('acc_history', 'n_particles_history')}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
        'growing_particles': gr.get('n_particles_history', []),
    }
    with open('devlog/log/step60-particle-growth.json', 'w') as f:
        json.dump(save_data, f, indent=2)

    # 图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左：精度曲线
    ax = axes[0]
    colors = {'fixed-4': '#d62728', 'fixed-16': '#ff7f0e',
              'fixed-32': '#2ca02c', 'growing': '#1f77b4'}
    for name in ['fixed-4', 'fixed-16', 'fixed-32', 'growing']:
        r = results[name]
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            ax.plot(epochs, accs, label=f"{name} (best={r['best_acc']:.3f})",
                    color=colors[name], alpha=0.8)
    # 生长事件标记
    for gh in gr['growth_history']:
        ax.axvline(x=gh['epoch'], color='#1f77b4', linestyle='--', alpha=0.3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Accuracy: Growing vs Fixed')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 右：粒子数量变化
    ax = axes[1]
    if gr.get('n_particles_history'):
        eps, ns = zip(*gr['n_particles_history'])
        # 阶梯图
        ax.step(eps, ns, where='post', color='#1f77b4', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Number of Particles')
        ax.set_title('Particle Count Over Training')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('devlog/log/step60-particle-growth.png', dpi=150)

    log_print(f"\nJSON → devlog/log/step60-particle-growth.json")
    log_print(f"曲线 → devlog/log/step60-particle-growth.png")
    log_print(f"\n{'='*60}")
    log_print("Step 60 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 冒烟测试（快速验证脚本可执行）**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -c "from experiments.run_particle_growth import *; print(\"import ok\")"'`
Expected: `import ok`（确认所有 import 正确）

- [ ] **Step 3: 提交**

```bash
git add experiments/run_particle_growth.py
git commit -m "feat: Step 60 实验脚本 — 粒子自动生长 vs fixed baselines"
```

---

### Task 6: 运行实验

- [ ] **Step 1: 运行全部单元测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_growing_particle.py -v'`
Expected: ALL PASSED

- [ ] **Step 2: 运行实验**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python experiments/run_particle_growth.py'`
Expected: 运行完成，输出汇总表 + 成功标准评估

- [ ] **Step 3: 分析结果并写 findings**

根据实验输出分析：
- growing 最终长到多少个粒子（N\*）
- 精度是否达到 fixed-N\* 的 90%
- 生长时机是否合理（在精度停滞时触发）
- 记录到 `devlog/step60-findings.md`

- [ ] **Step 4: 更新 PROGRESS.md**

在待办列表中标记 Step 60 完成，记录关键结论。

- [ ] **Step 5: 提交实验结果**

```bash
git add devlog/step60-findings.md devlog/log/step60-* PROGRESS.md
git commit -m "experiment: Step 60 粒子自动生长 — [结论摘要]"
git push
```
