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


def _knn_edges_with_weights(pos: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """计算 k-NN 边索引和基于距离的软权重。

    返回 (edge_index: (2, N*k), edge_weight: (N*k,))
    权重 = softmax(-dist) 使梯度能流过位置。
    """
    n = pos.shape[0]
    diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # (N, N, d)
    dist_sq = (diff ** 2).sum(-1)  # (N, N)

    # k-NN 选择（detach，不需要梯度流过选择本身）
    with torch.no_grad():
        dist_detach = dist_sq.detach().clone()
        dist_detach.fill_diagonal_(float('inf'))
        k_actual = min(k, n - 1)
        _, idx = dist_detach.topk(k_actual, dim=1, largest=False)  # (N, k)

    src = torch.arange(n, device=pos.device).unsqueeze(1).expand_as(idx).reshape(-1)
    dst = idx.reshape(-1)
    edge_index = torch.stack([src, dst], dim=0)

    # 计算权重（梯度流过这里）
    selected_dist = dist_sq[src, dst]  # (E,)
    # 每个节点的邻居权重做 softmax
    selected_dist_2d = selected_dist.view(n, k_actual)
    weights_2d = torch.softmax(-selected_dist_2d, dim=1)  # 距离越近权重越大
    edge_weight = weights_2d.reshape(-1)

    return edge_index, edge_weight


class MessagePassLayer(nn.Module):
    """一层消息传递：聚合邻居 + 更新节点状态。"""

    def __init__(self, d_hidden: int):
        super().__init__()
        self.msg_fn = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.ReLU(),
        )
        self.update_fn = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            nn.ReLU(),
        )

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor,
                edge_weight: torch.Tensor | None = None) -> torch.Tensor:
        """h: (N, d_hidden), edge_index: (2, E), edge_weight: (E,) 可选"""
        src, dst = edge_index
        msg_input = torch.cat([h[src], h[dst]], dim=-1)
        msgs = self.msg_fn(msg_input)

        # 用边权重加权消息（使梯度能流过位置）
        if edge_weight is not None:
            msgs = msgs * edge_weight.unsqueeze(-1)

        agg = torch.zeros_like(h)
        count = torch.zeros(h.shape[0], 1, device=h.device)
        agg.index_add_(0, src, msgs)
        if edge_weight is not None:
            count.index_add_(0, src, edge_weight.unsqueeze(-1))
        else:
            count.index_add_(0, src, torch.ones(src.shape[0], 1, device=h.device))
        count = count.clamp(min=1)
        agg = agg / count

        update_input = torch.cat([h, agg], dim=-1)
        return self.update_fn(update_input)


class SymmetricMessagePassLayer(nn.Module):
    """对称性约束的消息传递。

    核函数只依赖距离和状态的对称函数：
    K(i,j) = f(||pos_i - pos_j||, h_i + h_j)
    其中 h_i + h_j 保证交换对称性。
    """

    def __init__(self, d_hidden: int):
        super().__init__()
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
        src, dst = edge_index
        dist = ((pos[src] - pos[dst]) ** 2).sum(-1, keepdim=True)
        h_sym = h[src] + h[dst]
        msg_input = torch.cat([dist, h_sym], dim=-1)
        msgs = self.msg_fn(msg_input)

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

        self.input_proj = nn.Linear(d_in, d_hidden)
        self.readout = nn.Linear(d_hidden, d_out)

        rng = torch.Generator().manual_seed(seed)
        self._init_pos = torch.randn(n_nodes, 3, generator=rng)

    def _readout(self, h: torch.Tensor) -> torch.Tensor:
        return self.readout(h.mean(dim=0))


class FixedGNN(BaseGNN):
    """(a) 固定图结构的 GNN。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos = self._init_pos
        edge_index, _ = _knn_edges_with_weights(self.pos, self.k)
        self.register_buffer('edge_index', edge_index)
        self.mp1 = MessagePassLayer(self.d_hidden)
        self.mp2 = MessagePassLayer(self.d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x).unsqueeze(0).expand(self.pos.shape[0], -1)
        h = self.mp1(h, self.edge_index)
        h = self.mp2(h, self.edge_index)
        return self._readout(h)


class DynamicGNN(BaseGNN):
    """(b/c) 动态图 GNN — 位置可学习，边随位置变化。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos = nn.Parameter(self._init_pos.clone())
        self.mp1 = MessagePassLayer(self.d_hidden)
        self.mp2 = MessagePassLayer(self.d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge_index, edge_weight = _knn_edges_with_weights(self.pos, self.k)
        h = self.input_proj(x).unsqueeze(0).expand(self.pos.shape[0], -1)
        h = self.mp1(h, edge_index, edge_weight)
        h = self.mp2(h, edge_index, edge_weight)
        return self._readout(h)


class DynamicSymMDL(BaseGNN):
    """(d) 动态图 + 对称性核函数。"""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.pos = nn.Parameter(self._init_pos.clone())
        self.mp1 = SymmetricMessagePassLayer(self.d_hidden)
        self.mp2 = SymmetricMessagePassLayer(self.d_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        edge_index, edge_weight = _knn_edges_with_weights(self.pos, self.k)
        h = self.input_proj(x).unsqueeze(0).expand(self.pos.shape[0], -1)
        h = self.mp1(h, edge_index, self.pos)
        h = self.mp2(h, edge_index, self.pos)
        return self._readout(h)
