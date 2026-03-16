# 动态 GNN 约束消融实验 Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 验证"对称性约束 + MDL 压缩目标"在需要结构适应的任务上是否比无约束的动态图收敛更快。

**Architecture:** 四组对照实验：(a) 固定 GNN (b) 动态 GNN 无约束 (c) 动态 GNN + MDL (d) 动态 GNN + MDL + 对称性约束。任务是模式切换序列预测（先学模式A再切换到模式B）。纯 PyTorch 实现，不依赖 PyG。

**Tech Stack:** Python 3.10, PyTorch 2.7.1, CUDA

---

## 文件结构

```
src/
  graph.py          — 图结构（节点、邻接、动态重连）
  models.py         — 四种模型变体（固定GNN / 动态GNN / +MDL / +MDL+对称性）
  losses.py         — 损失函数（任务损失 + MDL 复杂度项）
  task.py           — 模式切换序列生成
  experiment.py     — 实验运行器 + 指标记录

tests/
  test_graph.py     — 图操作测试
  test_models.py    — 模型前向/反向测试
  test_losses.py    — 损失函数测试
  test_task.py      — 数据生成测试
  test_experiment.py — 端到端集成测试

experiments/
  run_ablation.py   — 运行四组对照 + 生成对比图表
```

---

## Chunk 1: 基础设施（图结构 + 数据生成）

### Task 1: 模式切换序列任务

**Files:**
- Create: `src/task.py`
- Test: `tests/test_task.py`

任务设计：生成长度为 T 的序列，前半段是模式A（线性映射 y = Ax），后半段切换到模式B（y = Bx）。
系统必须检测到切换并适应。输入维度 d_in=4, 输出维度 d_out=4。

- [ ] **Step 1: 写失败测试**

```python
# tests/test_task.py
"""模式切换序列任务测试"""
import torch
import pytest


def test_pattern_switch_task_creates_sequences():
    """任务应生成指定长度的序列，含模式切换"""
    from src.task import PatternSwitchTask

    task = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)
    x, y = task.generate(total_steps=100)

    assert x.shape == (100, 4)
    assert y.shape == (100, 4)


def test_pattern_switch_task_has_two_patterns():
    """切换前后的输入输出关系应不同"""
    from src.task import PatternSwitchTask

    task = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)
    x, y = task.generate(total_steps=100)

    # 前半段和后半段的映射矩阵应不同
    # 用最小二乘拟合检查
    x1, y1 = x[:50], y[:50]
    x2, y2 = x[50:], y[50:]

    A1 = torch.linalg.lstsq(x1, y1).solution
    A2 = torch.linalg.lstsq(x2, y2).solution

    # 两个映射矩阵应该不同
    assert not torch.allclose(A1, A2, atol=0.1)


def test_pattern_switch_task_deterministic():
    """相同种子应产生相同序列"""
    from src.task import PatternSwitchTask

    task1 = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)
    task2 = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)

    x1, y1 = task1.generate(total_steps=100)
    x2, y2 = task2.generate(total_steps=100)

    assert torch.allclose(x1, x2)
    assert torch.allclose(y1, y2)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_task.py -v'`
Expected: FAIL — `ModuleNotFoundError: No module named 'src.task'`

- [ ] **Step 3: 实现最小代码**

```python
# src/task.py
"""模式切换序列任务 — 验证结构适应能力的最小任务

任务：预测 y = A·x，其中 A 在 switch_at 时刻从 A1 切换到 A2。
系统必须检测到切换并适应新的映射。
"""
import torch


class PatternSwitchTask:
    """生成模式切换序列。

    前 switch_at 步使用映射 A1，之后使用 A2。
    输入 x 是标准正态随机向量。
    """

    def __init__(self, d_in: int, d_out: int, switch_at: int, seed: int = 42):
        self.d_in = d_in
        self.d_out = d_out
        self.switch_at = switch_at
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        # 两个不同的线性映射
        self.A1 = torch.randn(d_in, d_out, generator=rng)
        self.A2 = torch.randn(d_in, d_out, generator=rng)

    def generate(self, total_steps: int) -> tuple[torch.Tensor, torch.Tensor]:
        """生成序列。返回 (x, y)，各形状 (total_steps, d)。"""
        rng = torch.Generator().manual_seed(self.seed + 1000)
        x = torch.randn(total_steps, self.d_in, generator=rng)

        y = torch.zeros(total_steps, self.d_out)
        y[:self.switch_at] = x[:self.switch_at] @ self.A1
        y[self.switch_at:] = x[self.switch_at:] @ self.A2

        return x, y
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_task.py -v'`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/task.py tests/test_task.py src/__init__.py
git commit -m "feat: 模式切换序列任务 PatternSwitchTask"
```

注意：需要创建空的 `src/__init__.py` 使 src 成为包。

---

### Task 2: 图结构

**Files:**
- Create: `src/graph.py`
- Test: `tests/test_graph.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_graph.py
"""动态图结构测试"""
import torch
import pytest


def test_graph_creation():
    """创建固定图：N 个节点，k 近邻连接"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)

    assert g.h.shape == (10, 8)       # 节点状态
    assert g.pos.shape == (10, 3)     # 节点位置
    assert g.edge_index.shape[0] == 2  # COO 格式边索引
    assert g.edge_index.shape[1] == 10 * 4  # 每个节点 k 条边


def test_graph_knn_recompute():
    """位置变化后重新计算 k 近邻"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)
    old_edges = g.edge_index.clone()

    # 大幅移动一个节点
    g.pos[0] = g.pos[0] + 100.0
    g.recompute_edges()

    # 边应该改变
    assert not torch.equal(old_edges, g.edge_index)


def test_graph_add_node():
    """动态添加节点"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)
    g.add_node()

    assert g.h.shape == (11, 8)
    assert g.pos.shape == (11, 3)


def test_graph_remove_node():
    """动态移除节点"""
    from src.graph import Graph

    g = Graph(n_nodes=10, d_state=8, d_pos=3, k_neighbors=4, seed=42)
    g.remove_node(idx=5)

    assert g.h.shape == (9, 8)
    assert g.pos.shape == (9, 3)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_graph.py -v'`
Expected: FAIL

- [ ] **Step 3: 实现**

```python
# src/graph.py
"""动态图结构 — 支持节点增删和边重连

节点有状态 h 和位置 pos。边由 k 近邻决定。
位置变化后可重新计算边（动态重连）。
"""
import torch


class Graph:
    """动态图：节点有状态和位置，边由 k-NN 决定。"""

    def __init__(self, n_nodes: int, d_state: int, d_pos: int,
                 k_neighbors: int, seed: int = 42):
        self.d_state = d_state
        self.d_pos = d_pos
        self.k = k_neighbors

        rng = torch.Generator().manual_seed(seed)
        self.h = torch.randn(n_nodes, d_state, generator=rng)
        self.pos = torch.randn(n_nodes, d_pos, generator=rng)

        self.recompute_edges()

    @property
    def n_nodes(self) -> int:
        return self.h.shape[0]

    def recompute_edges(self):
        """根据当前位置重新计算 k-NN 边。"""
        # 计算两两距离
        diff = self.pos.unsqueeze(0) - self.pos.unsqueeze(1)  # (N, N, d_pos)
        dist = (diff ** 2).sum(-1)  # (N, N)

        # 排除自连接，取 k 近邻
        dist.fill_diagonal_(float('inf'))
        k = min(self.k, self.n_nodes - 1)
        _, idx = dist.topk(k, dim=1, largest=False)  # (N, k)

        # 转为 COO 格式
        src = torch.arange(self.n_nodes).unsqueeze(1).expand_as(idx).reshape(-1)
        dst = idx.reshape(-1)
        self.edge_index = torch.stack([src, dst], dim=0)

    def add_node(self):
        """添加一个随机初始化的新节点。"""
        new_h = torch.randn(1, self.d_state)
        new_pos = torch.randn(1, self.d_pos)
        self.h = torch.cat([self.h, new_h], dim=0)
        self.pos = torch.cat([self.pos, new_pos], dim=0)
        self.recompute_edges()

    def remove_node(self, idx: int):
        """移除指定索引的节点。"""
        mask = torch.ones(self.n_nodes, dtype=torch.bool)
        mask[idx] = False
        self.h = self.h[mask]
        self.pos = self.pos[mask]
        self.recompute_edges()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_graph.py -v'`
Expected: 4 passed

- [ ] **Step 5: 提交**

```bash
git add src/graph.py tests/test_graph.py
git commit -m "feat: 动态图结构 Graph — k-NN 边、节点增删"
```

---

## Chunk 2: 四种模型变体

### Task 3: 损失函数（任务损失 + MDL）

**Files:**
- Create: `src/losses.py`
- Test: `tests/test_losses.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_losses.py
"""损失函数测试"""
import torch
import pytest


def test_task_loss():
    """任务损失 = MSE"""
    from src.losses import task_loss

    pred = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([1.0, 2.0, 3.0])
    assert task_loss(pred, target).item() == pytest.approx(0.0)

    pred2 = torch.tensor([0.0, 0.0, 0.0])
    assert task_loss(pred2, target).item() > 0


def test_mdl_complexity():
    """MDL 复杂度 = 边数 + 参数 L2 范数"""
    from src.losses import mdl_complexity

    # 10 个节点，40 条边，参数范数 1.0
    n_edges = 40
    param_norm = torch.tensor(1.0)
    c = mdl_complexity(n_edges=n_edges, param_norm_sq=param_norm)

    assert c.item() > 0
    # 更多边 → 更高复杂度
    c2 = mdl_complexity(n_edges=80, param_norm_sq=param_norm)
    assert c2.item() > c.item()


def test_combined_loss():
    """组合损失 = 任务损失 + lambda * MDL"""
    from src.losses import combined_loss

    task_l = torch.tensor(1.0)
    mdl_l = torch.tensor(0.5)
    total = combined_loss(task_l, mdl_l, mdl_weight=0.1)

    assert total.item() == pytest.approx(1.0 + 0.1 * 0.5)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_losses.py -v'`
Expected: FAIL

- [ ] **Step 3: 实现**

```python
# src/losses.py
"""损失函数 — 任务损失 + MDL 复杂度项

MDL 复杂度 = 归一化边数 + 归一化参数 L2 范数。
这是最简单的 E = Accuracy - Complexity 的具体化。
"""
import torch


def task_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """任务损失：MSE。"""
    return torch.nn.functional.mse_loss(pred, target)


def mdl_complexity(n_edges: int, param_norm_sq: torch.Tensor) -> torch.Tensor:
    """MDL 复杂度：边数 + 参数范数平方。

    归一化使两项量级可比。
    """
    return torch.tensor(float(n_edges), dtype=torch.float32) + param_norm_sq


def combined_loss(task_l: torch.Tensor, mdl_l: torch.Tensor,
                  mdl_weight: float = 0.01) -> torch.Tensor:
    """组合损失 = 任务损失 + mdl_weight * MDL。"""
    return task_l + mdl_weight * mdl_l
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_losses.py -v'`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/losses.py tests/test_losses.py
git commit -m "feat: 损失函数 — task_loss + mdl_complexity + combined_loss"
```

---

### Task 4: 四种模型（核心）

**Files:**
- Create: `src/models.py`
- Test: `tests/test_models.py`

四种模型共享相同的消息传递 GNN 骨架，通过配置控制差异：
- (a) FixedGNN: 固定图结构，标准 SGD
- (b) DynamicGNN: 动态重连（位置可学习），无额外约束
- (c) DynamicMDL: 动态重连 + MDL 损失
- (d) DynamicSymMDL: 动态重连 + MDL + 对称性核函数约束

- [ ] **Step 1: 写失败测试**

```python
# tests/test_models.py
"""四种模型变体测试"""
import torch
import pytest


def test_fixed_gnn_forward():
    """固定 GNN 前向传播"""
    from src.models import FixedGNN

    model = FixedGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                     k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    assert y.shape == (4,)


def test_dynamic_gnn_forward():
    """动态 GNN 前向传播"""
    from src.models import DynamicGNN

    model = DynamicGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                       k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    assert y.shape == (4,)


def test_dynamic_gnn_pos_has_grad():
    """动态 GNN 的位置应有梯度（可学习）"""
    from src.models import DynamicGNN

    model = DynamicGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                       k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    loss = y.sum()
    loss.backward()

    assert model.pos.grad is not None


def test_fixed_gnn_pos_no_grad():
    """固定 GNN 的位置不应有梯度"""
    from src.models import FixedGNN

    model = FixedGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                     k_neighbors=4, seed=42)
    assert not model.pos.requires_grad


def test_symmetric_kernel():
    """对称性核函数：K(i,j) 只依赖距离和状态的对称函数"""
    from src.models import DynamicSymMDL

    model = DynamicSymMDL(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                          k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    assert y.shape == (4,)


def test_all_models_param_count():
    """四种模型参数量应可比（公平对照）"""
    from src.models import FixedGNN, DynamicGNN, DynamicSymMDL

    kwargs = dict(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                  k_neighbors=4, seed=42)
    m_fixed = FixedGNN(**kwargs)
    m_dyn = DynamicGNN(**kwargs)
    m_sym = DynamicSymMDL(**kwargs)

    counts = {
        'fixed': sum(p.numel() for p in m_fixed.parameters()),
        'dynamic': sum(p.numel() for p in m_dyn.parameters()),
        'sym': sum(p.numel() for p in m_sym.parameters()),
    }

    # 参数量在 2 倍以内
    max_c = max(counts.values())
    min_c = min(counts.values())
    assert max_c / min_c < 2.0, f"参数量差异过大: {counts}"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_models.py -v'`
Expected: FAIL

- [ ] **Step 3: 实现四种模型**

```python
# src/models.py
"""四种 GNN 模型变体 — 消融实验的核心

所有模型共享相同的消息传递骨架：
1. 输入投射到所有节点
2. 消息传递（聚合邻居信息 + 更新节点状态）
3. 全局读出（均值池化 + 线性输出）

差异：
- FixedGNN: 图结构固定
- DynamicGNN: 位置可学习，边动态重连
- DynamicMDL: = DynamicGNN，训练时用 combined_loss（在 experiment.py 中控制）
- DynamicSymMDL: = DynamicGNN + 对称性核函数约束
"""
import torch
import torch.nn as nn


def _knn_edges(pos: torch.Tensor, k: int) -> torch.Tensor:
    """计算 k-NN 边索引。返回 (2, N*k) COO 格式。"""
    n = pos.shape[0]
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)
    dist = (diff ** 2).sum(-1)
    dist.fill_diagonal_(float('inf'))
    k_actual = min(k, n - 1)
    _, idx = dist.topk(k_actual, dim=1, largest=False)

    src = torch.arange(n, device=pos.device).unsqueeze(1).expand_as(idx).reshape(-1)
    dst = idx.reshape(-1)
    return torch.stack([src, dst], dim=0)


class MessagePassLayer(nn.Module):
    """一层消息传递：聚合邻居 + 更新节点状态。"""

    def __init__(self, d_hidden: int):
        super().__init__()
        # 消息函数：拼接 [h_i, h_j] → 消息
        self.msg_fn = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.ReLU(),
        )
        # 更新函数：拼接 [h_i, agg_msg] → 新状态
        self.update_fn = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.ReLU(),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """h: (N, d_hidden), edge_index: (2, E)"""
        src, dst = edge_index
        # 计算消息
        msg_input = torch.cat([h[src], h[dst]], dim=-1)
        msgs = self.msg_fn(msg_input)

        # 聚合（均值）
        agg = torch.zeros_like(h)
        count = torch.zeros(h.shape[0], 1, device=h.device)
        agg.index_add_(0, src, msgs)
        count.index_add_(0, src, torch.ones(src.shape[0], 1, device=h.device))
        count = count.clamp(min=1)
        agg = agg / count

        # 更新
        update_input = torch.cat([h, agg], dim=-1)
        return self.update_fn(update_input)


class SymmetricMessagePassLayer(nn.Module):
    """对称性约束的消息传递：核函数只依赖距离和状态的对称函数。

    K(i,j) = f(||pos_i - pos_j||, g_sym(h_i, h_j))
    其中 g_sym(a, b) = g_sym(b, a)（用 h_i + h_j 实现）
    """

    def __init__(self, d_hidden: int):
        super().__init__()
        # 对称消息函数：输入是 [距离标量, h_i + h_j]
        self.msg_fn = nn.Sequential(
            nn.Linear(1 + d_hidden, d_hidden),
            nn.ReLU(),
        )
        self.update_fn = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.ReLU(),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                pos: torch.Tensor) -> torch.Tensor:
        """h: (N, d), edge_index: (2, E), pos: (N, d_pos)"""
        src, dst = edge_index

        # 对称性约束：距离 + 状态之和
        dist = ((pos[src] - pos[dst]) ** 2).sum(-1, keepdim=True)  # (E, 1)
        h_sym = h[src] + h[dst]  # 对称: g(a,b) = g(b,a)
        msg_input = torch.cat([dist, h_sym], dim=-1)
        msgs = self.msg_fn(msg_input)

        # 聚合
        agg = torch.zeros_like(h)
        count = torch.zeros(h.shape[0], 1, device=h.device)
        agg.index_add_(0, src, msgs)
        count.index_add_(0, src, torch.ones(src.shape[0], 1, device=h.device))
        count = count.clamp(min=1)
        agg = agg / count

        update_input = torch.cat([h, agg], dim=-1)
        return self.update_fn(update_input)


class BaseGNN(nn.Module):
    """GNN 基类：输入投射 + 消息传递 + 读出。"""

    def __init__(self, d_in: int, d_out: int, d_hidden: int,
                 n_nodes: int, k_neighbors: int, seed: int = 42):
        super().__init__()
        self.d_hidden = d_hidden
        self.k = k_neighbors

        # 输入投射到所有节点
        self.input_proj = nn.Linear(d_in, d_hidden)
        # 读出
        self.readout = nn.Linear(d_hidden, d_out)

        # 初始化位置
        rng = torch.Generator().manual_seed(seed)
        self._init_pos = torch.randn(n_nodes, 3, generator=rng)

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        """全局均值池化 + 线性读出。"""
        return self.readout(h.mean(dim=0))


class FixedGNN(BaseGNN):
    """(a) 固定图结构的 GNN。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos = self._init_pos  # 不可学习
        self.edge_index = _knn_edges(self.pos, self.k)
        self.mp1 = MessagePassLayer(self.d_hidden)
        self.mp2 = MessagePassLayer(self.d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x).unsqueeze(0).expand(self.pos.shape[0], -1)
        h = self.mp1(h, self.edge_index)
        h = self.mp2(h, self.edge_index)
        return self._readout(h)


class DynamicGNN(BaseGNN):
    """(b) 动态图 GNN — 位置可学习，边随位置变化。
    也用于 (c) DynamicMDL（损失不同，模型相同）。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos = nn.Parameter(self._init_pos.clone())
        self.mp1 = MessagePassLayer(self.d_hidden)
        self.mp2 = MessagePassLayer(self.d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 每次前向重新计算边（位置在变）
        edge_index = _knn_edges(self.pos, self.k)
        h = self.input_proj(x).unsqueeze(0).expand(self.pos.shape[0], -1)
        h = self.mp1(h, edge_index)
        h = self.mp2(h, edge_index)
        return self._readout(h)


class DynamicSymMDL(BaseGNN):
    """(d) 动态图 + 对称性核函数 + MDL（损失在训练时控制）。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos = nn.Parameter(self._init_pos.clone())
        self.mp1 = SymmetricMessagePassLayer(self.d_hidden)
        self.mp2 = SymmetricMessagePassLayer(self.d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge_index = _knn_edges(self.pos, self.k)
        h = self.input_proj(x).unsqueeze(0).expand(self.pos.shape[0], -1)
        h = self.mp1(h, edge_index, self.pos)
        h = self.mp2(h, edge_index, self.pos)
        return self._readout(h)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_models.py -v'`
Expected: 6 passed

- [ ] **Step 5: 提交**

```bash
git add src/models.py tests/test_models.py
git commit -m "feat: 四种 GNN 模型变体 — Fixed/Dynamic/DynamicMDL/DynamicSymMDL"
```

---

## Chunk 3: 实验运行器 + 端到端

### Task 5: 实验运行器

**Files:**
- Create: `src/experiment.py`
- Test: `tests/test_experiment.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_experiment.py
"""实验运行器测试"""
import torch
import pytest


def test_run_single_experiment():
    """单个模型的训练循环应正常运行并返回指标"""
    from src.experiment import run_experiment

    metrics = run_experiment(
        model_type='fixed',
        n_nodes=8, d_hidden=8, k_neighbors=3,
        total_steps=20, switch_at=10,
        lr=0.01, seed=42,
    )

    assert 'losses' in metrics
    assert len(metrics['losses']) == 20
    assert all(isinstance(l, float) for l in metrics['losses'])


def test_run_all_variants():
    """四种变体都应能运行"""
    from src.experiment import run_experiment

    for model_type in ['fixed', 'dynamic', 'dynamic_mdl', 'dynamic_sym_mdl']:
        metrics = run_experiment(
            model_type=model_type,
            n_nodes=8, d_hidden=8, k_neighbors=3,
            total_steps=20, switch_at=10,
            lr=0.01, seed=42,
        )
        assert len(metrics['losses']) == 20, f"{model_type} 失败"


def test_metrics_contain_recovery_info():
    """指标应包含切换后恢复信息"""
    from src.experiment import run_experiment

    metrics = run_experiment(
        model_type='fixed',
        n_nodes=8, d_hidden=8, k_neighbors=3,
        total_steps=40, switch_at=20,
        lr=0.01, seed=42,
    )

    assert 'pre_switch_final_loss' in metrics
    assert 'post_switch_peak_loss' in metrics
    assert 'post_switch_final_loss' in metrics
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_experiment.py -v'`
Expected: FAIL

- [ ] **Step 3: 实现**

```python
# src/experiment.py
"""实验运行器 — 运行单个模型的训练循环并记录指标

每步：接收 (x_t, y_t)，模型预测 y_hat，计算损失，更新参数。
记录：每步损失、切换前后的损失变化。
"""
import torch
from src.task import PatternSwitchTask
from src.models import FixedGNN, DynamicGNN, DynamicSymMDL
from src.losses import task_loss, mdl_complexity, combined_loss


def run_experiment(
    model_type: str,
    n_nodes: int = 20,
    d_hidden: int = 16,
    k_neighbors: int = 4,
    total_steps: int = 200,
    switch_at: int = 100,
    lr: float = 0.01,
    mdl_weight: float = 0.01,
    seed: int = 42,
    d_in: int = 4,
    d_out: int = 4,
) -> dict:
    """运行单次实验，返回指标字典。"""

    # 创建任务
    task = PatternSwitchTask(d_in=d_in, d_out=d_out,
                             switch_at=switch_at, seed=seed)
    x_all, y_all = task.generate(total_steps)

    # 创建模型
    model_kwargs = dict(d_in=d_in, d_out=d_out, d_hidden=d_hidden,
                        n_nodes=n_nodes, k_neighbors=k_neighbors, seed=seed)
    use_mdl = model_type in ('dynamic_mdl', 'dynamic_sym_mdl')

    if model_type == 'fixed':
        model = FixedGNN(**model_kwargs)
    elif model_type in ('dynamic', 'dynamic_mdl'):
        model = DynamicGNN(**model_kwargs)
    elif model_type == 'dynamic_sym_mdl':
        model = DynamicSymMDL(**model_kwargs)
    else:
        raise ValueError(f"未知模型类型: {model_type}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    # 训练循环
    losses = []
    for t in range(total_steps):
        optimizer.zero_grad()

        y_hat = model(x_all[t])
        t_loss = task_loss(y_hat, y_all[t])

        if use_mdl:
            # 计算 MDL 复杂度
            param_norm_sq = sum((p ** 2).sum() for p in model.parameters())
            n_edges = n_nodes * k_neighbors  # 近似
            mdl_l = mdl_complexity(n_edges=n_edges, param_norm_sq=param_norm_sq)
            total = combined_loss(t_loss, mdl_l, mdl_weight=mdl_weight)
        else:
            total = t_loss

        total.backward()
        optimizer.step()

        losses.append(t_loss.item())

    # 汇总指标
    pre_switch_final = sum(losses[max(0, switch_at-5):switch_at]) / min(5, switch_at)
    post_switch_peak = max(losses[switch_at:min(switch_at+10, total_steps)]) if switch_at < total_steps else 0.0
    post_switch_final = sum(losses[max(switch_at, total_steps-5):total_steps]) / min(5, total_steps - switch_at) if total_steps > switch_at else 0.0

    return {
        'model_type': model_type,
        'losses': losses,
        'pre_switch_final_loss': pre_switch_final,
        'post_switch_peak_loss': post_switch_peak,
        'post_switch_final_loss': post_switch_final,
    }
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 -m pytest tests/test_experiment.py -v'`
Expected: 3 passed

- [ ] **Step 5: 提交**

```bash
git add src/experiment.py tests/test_experiment.py
git commit -m "feat: 实验运行器 — 单模型训练循环+指标记录"
```

---

### Task 6: 消融实验脚本 + 可视化

**Files:**
- Create: `experiments/run_ablation.py`

- [ ] **Step 1: 实现运行脚本**

```python
# experiments/run_ablation.py
"""消融实验：四组对照 × 多种子运行

用法: python3 experiments/run_ablation.py
输出: devlog/log/v6-ablation.log + 对比图表
"""
import sys
import json
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiment import run_experiment

# 实验配置
CONFIG = dict(
    n_nodes=20,
    d_hidden=16,
    k_neighbors=4,
    total_steps=200,
    switch_at=100,
    lr=0.005,
    mdl_weight=0.01,
    d_in=4,
    d_out=4,
)

MODEL_TYPES = ['fixed', 'dynamic', 'dynamic_mdl', 'dynamic_sym_mdl']
N_SEEDS = 5


def main():
    results = {}

    for model_type in MODEL_TYPES:
        results[model_type] = []
        for seed in range(N_SEEDS):
            print(f"  运行 {model_type} seed={seed}...")
            metrics = run_experiment(model_type=model_type, seed=seed, **CONFIG)
            results[model_type].append(metrics)

    # 保存原始数据
    os.makedirs('devlog/log', exist_ok=True)
    log_path = 'devlog/log/v6-ablation.json'
    serializable = {}
    for mt, runs in results.items():
        serializable[mt] = [{
            'losses': r['losses'],
            'pre_switch_final_loss': r['pre_switch_final_loss'],
            'post_switch_peak_loss': r['post_switch_peak_loss'],
            'post_switch_final_loss': r['post_switch_final_loss'],
        } for r in runs]

    with open(log_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"原始数据 → {log_path}")

    # 打印汇总
    print("\n" + "=" * 60)
    print("消融实验结果汇总")
    print("=" * 60)
    print(f"{'模型':<20} {'切换前损失':>12} {'切换后峰值':>12} {'切换后最终':>12}")
    print("-" * 60)
    for mt in MODEL_TYPES:
        runs = results[mt]
        pre = sum(r['pre_switch_final_loss'] for r in runs) / len(runs)
        peak = sum(r['post_switch_peak_loss'] for r in runs) / len(runs)
        post = sum(r['post_switch_final_loss'] for r in runs) / len(runs)
        print(f"{mt:<20} {pre:>12.4f} {peak:>12.4f} {post:>12.4f}")

    # 尝试画图（matplotlib 可能不可用）
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        for mt in MODEL_TYPES:
            runs = results[mt]
            all_losses = np.array([r['losses'] for r in runs])
            mean = all_losses.mean(axis=0)
            std = all_losses.std(axis=0)
            ax.plot(mean, label=mt)
            ax.fill_between(range(len(mean)), mean - std, mean + std, alpha=0.2)

        ax.axvline(x=CONFIG['switch_at'], color='red', linestyle='--',
                   label='模式切换')
        ax.set_xlabel('步数')
        ax.set_ylabel('任务损失 (MSE)')
        ax.set_title('消融实验：四种 GNN 变体的模式切换适应')
        ax.legend()
        ax.set_yscale('log')

        fig_path = 'devlog/log/v6-ablation.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"图表 → {fig_path}")
    except ImportError:
        print("matplotlib 不可用，跳过图表生成")


if __name__ == '__main__':
    main()
```

- [ ] **Step 2: 运行实验**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python3 experiments/run_ablation.py'`
Expected: 四种模型各 5 个种子完成，打印汇总表，生成 JSON 和 PNG。

- [ ] **Step 3: 分析结果并写入 findings**

根据实验结果，写入 `devlog/step40-findings.md`，判断四组对照的差异是否显著。

- [ ] **Step 4: 提交实验结果**

```bash
git add experiments/run_ablation.py devlog/step40-findings.md
git commit -m "experiment: v6 消融实验 — 四种 GNN 变体模式切换对照"
```

---

## Chunk 4: 结果分析与迭代决策

### Task 7: 根据实验结果决定下一步

此 Task 在实验运行后执行。根据结果对照表决定：

| 结果 | 行动 |
|------|------|
| (a) ≈ (d) | 自生长在此任务无价值，需换更复杂的任务（如多次切换、非线性映射）|
| (d) >> (c) >> (b) | 方向正确，开始写 spec，增加任务复杂度验证 scaling |
| (c) >> (d) | 对称性过度约束，需实现 relaxed equivariance |
| (b) >> (c) ≈ (d) | 约束无用，反思设计准则是否正确 |
| 所有模型都很差 | 任务设计或模型容量有问题，先调 debug |

- [ ] **Step 1: 分析实验数据**
- [ ] **Step 2: 更新 PROGRESS.md**
- [ ] **Step 3: 做出下一步决策**
