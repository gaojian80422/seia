"""可生长 GNN — 从最小结构开始，按需添加节点

核心机制：
- 从 n_init 个节点开始
- 每 check_interval 步检查：如果损失没改善，添加 1 个节点
- 新节点继承最差节点的权重 + 噪声（methodology #6: 继承 >> 从零）
- 节点上限 max_nodes
"""
import torch
import torch.nn as nn
from src.models import _knn_edges_with_weights, MessagePassLayer


class GrowingGNN(nn.Module):
    """从少到多生长的 GNN。"""

    def __init__(self, d_in: int, d_out: int, d_hidden: int,
                 n_init: int = 2, max_nodes: int = 12,
                 k_neighbors: int = 3, seed: int = 42,
                 check_interval: int = 50, improve_threshold: float = 0.01,
                 mutation_scale: float = 0.1):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.d_hidden = d_hidden
        self.max_nodes = max_nodes
        self.k = k_neighbors
        self.check_interval = check_interval
        self.improve_threshold = improve_threshold
        self.mutation_scale = mutation_scale

        self.input_proj = nn.Linear(d_in, d_hidden)
        self.readout = nn.Linear(d_hidden, d_out)
        self.mp1 = MessagePassLayer(d_hidden)
        self.mp2 = MessagePassLayer(d_hidden)

        # 初始位置（固定，不可学习——v6 实验证明位置学习无用）
        rng = torch.Generator().manual_seed(seed)
        init_pos = torch.randn(max_nodes, 3, generator=rng)
        self.register_buffer('all_pos', init_pos)

        # 当前活跃节点数
        self._n_active = n_init

        # 生长追踪
        self.growth_history = []  # [(step, n_nodes)]
        self._recent_losses = []
        self._step = 0

    @property
    def n_active(self) -> int:
        return self._n_active

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pos = self.all_pos[:self._n_active]
        k = min(self.k, self._n_active - 1)

        if k == 0:
            # 只有 1 个节点，直接投射 + 读出
            h = self.input_proj(x).unsqueeze(0)
            return self.readout(h.squeeze(0))

        edge_index, edge_weight = _knn_edges_with_weights(pos, k)
        h = self.input_proj(x).unsqueeze(0).expand(self._n_active, -1)
        h = self.mp1(h, edge_index, edge_weight)
        h = self.mp2(h, edge_index, edge_weight)
        return self.readout(h.mean(dim=0))

    def step_and_maybe_grow(self, loss_val: float) -> bool:
        """每步调用。返回是否发生了生长。"""
        self._step += 1
        self._recent_losses.append(loss_val)

        if self._step % self.check_interval != 0:
            return False

        if self._n_active >= self.max_nodes:
            self._recent_losses = []
            return False

        # 检查是否需要生长：比较最近两个窗口的平均损失
        losses = self._recent_losses
        half = len(losses) // 2
        if half < 5:
            self._recent_losses = []
            return False

        first_half = sum(losses[:half]) / half
        second_half = sum(losses[half:]) / (len(losses) - half)

        # 如果改善不足，生长
        improvement = (first_half - second_half) / (first_half + 1e-8)

        self._recent_losses = []

        if improvement < self.improve_threshold:
            self._n_active += 1
            self.growth_history.append((self._step, self._n_active))
            return True

        return False
