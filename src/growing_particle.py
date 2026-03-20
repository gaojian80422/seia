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

            particle_errors = torch.zeros(self.n_particles, device=x.device)
            particle_counts = torch.zeros(self.n_particles, device=x.device)

            for i in range(0, len(x), batch_size):
                xb = x[i:i + batch_size]
                yb = y[i:i + batch_size]
                logits = self(xb)  # (B, n_classes)
                per_sample_loss = F.cross_entropy(logits, yb, reduction='none')  # (B,)

                # 每个样本的输入加权 → 哪个粒子与该样本最相关
                # xb: (B, d_in), pw: (N, d_in)
                # affinity[b, n] = sum(pw[n, :] * xb[b, :])
                affinity = torch.matmul(xb, pw.t())  # (B, N)
                assignments = affinity.argmax(dim=1)  # (B,)

                # 累积每个粒子的误差
                for n in range(self.n_particles):
                    mask = (assignments == n)
                    if mask.any():
                        particle_errors[n] += per_sample_loss[mask].sum()
                        particle_counts[n] += mask.sum()

            avg_errors = particle_errors / particle_counts.clamp(min=1)
            return avg_errors.argmax().item()
        finally:
            if was_training:
                self.train()
