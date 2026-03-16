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
        diff = self.pos.unsqueeze(0) - self.pos.unsqueeze(1)
        dist = (diff ** 2).sum(-1)
        dist.fill_diagonal_(float('inf'))
        k = min(self.k, self.n_nodes - 1)
        _, idx = dist.topk(k, dim=1, largest=False)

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
