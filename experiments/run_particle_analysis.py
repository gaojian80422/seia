"""Step 48: 粒子行为可视化与分析

训练粒子模型并记录完整的行为数据：
1. 粒子位置演化轨迹（每 N epoch 快照）
2. 感知权重分布（每个粒子实际"看"了哪些像素）
3. 不同数字输入时各粒子的激活强度
4. 邻接矩阵结构
5. 粒子对最终决策的贡献度

500 epochs，足够观察动力学（~93% 准确率），无需跑满 2000。
"""
import sys
import os
import json
import logging
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/step48-particle-analysis.log'
logging.basicConfig(
    level=logging.INFO, format='%(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='w'),
              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str):
    log.info(msg)
    for h in log.handlers:
        h.flush()


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log_print(f"Device: {DEVICE}")


# === 数据 ===

def load_mnist():
    train_set = datasets.MNIST('data', train=True, download=False)
    test_set = datasets.MNIST('data', train=False, download=False)
    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)
    return train_x, train_y, test_x, test_y


# === 粒子模型（复用 Step 47） ===

class ParticleMNIST(nn.Module):
    def __init__(self, n_particles: int, d_hidden: int, n_classes: int,
                 radius: float, learnable_pos: bool = False,
                 n_mp_rounds: int = 2, seed: int = 42,
                 perception_radius: float = 0.15):
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.n_mp_rounds = n_mp_rounds
        self.perception_radius = perception_radius

        rng = torch.Generator().manual_seed(seed)

        init_pos = torch.rand(n_particles, 2, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, 28), torch.linspace(0, 1, 28), indexing='ij')
        anchors = torch.stack([gx.flatten(), gy.flatten()], dim=1)
        self.register_buffer('input_anchors', anchors)

        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)
        self.dim_proj = nn.Linear(1, d_hidden)
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(n_mp_rounds)
        ])
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def _get_perception_weights(self) -> torch.Tensor:
        pos = self.positions
        anchors = self.input_anchors
        diff = pos.unsqueeze(1) - anchors.unsqueeze(0)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.perception_radius * 0.3
        return torch.softmax(-dist / temperature, dim=1)

    def _get_adjacency(self) -> torch.Tensor:
        pos = self.positions
        diff = pos.unsqueeze(0) - pos.unsqueeze(1)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.radius * 0.15
        adj = torch.sigmoid((self.radius - dist) / temperature)
        adj = adj * (1 - torch.eye(self.n_particles, device=adj.device))
        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_per_dim = x.unsqueeze(-1)
        dim_features = self.dim_proj(x_per_dim)
        pw = self._get_perception_weights()
        h = torch.einsum('nd,bde->bne', pw, dim_features)
        h = h + self.particle_embed.unsqueeze(0)
        h = F.relu(h)

        adj = self._get_adjacency()
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj_norm = adj / degree

        for mp_layer in self.mp_layers:
            neighbor_h = torch.matmul(adj_norm, h)
            combined = torch.cat([h, neighbor_h], dim=-1)
            h = F.relu(mp_layer(combined))

        out = h.mean(dim=1)
        return self.readout(out)

    def forward_with_activations(self, x: torch.Tensor) -> tuple:
        """前向传播，同时返回中间激活。"""
        x_per_dim = x.unsqueeze(-1)
        dim_features = self.dim_proj(x_per_dim)
        pw = self._get_perception_weights()
        h = torch.einsum('nd,bde->bne', pw, dim_features)
        h = h + self.particle_embed.unsqueeze(0)
        h = F.relu(h)
        h_after_perception = h.clone()

        adj = self._get_adjacency()
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj_norm = adj / degree

        for mp_layer in self.mp_layers:
            neighbor_h = torch.matmul(adj_norm, h)
            combined = torch.cat([h, neighbor_h], dim=-1)
            h = F.relu(mp_layer(combined))
        h_after_mp = h.clone()

        out = h.mean(dim=1)
        logits = self.readout(out)
        return logits, h_after_perception, h_after_mp, adj


# === 训练（带位置快照） ===

def train_with_snapshots(model, train_x, train_y, test_x, test_y,
                         n_epochs: int = 500, batch_size: int = 256,
                         lr: float = 0.001, snapshot_interval: int = 50):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)

    snapshots = []  # (epoch, positions, acc)
    acc_history = []
    t0 = time.time()

    # 初始快照
    pos_init = model.positions.detach().cpu().numpy().copy()
    snapshots.append((0, pos_init, 0.0))

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            bx, by = train_x[idx], train_y[idx]

            optimizer.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()
            optimizer.step()

            if isinstance(model.positions, nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        # 测试 + 快照
        if (epoch + 1) % snapshot_interval == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                logits = model(test_x)
                pred = logits.argmax(dim=1)
                acc = (pred == test_y).float().mean().item()

            acc_history.append((epoch + 1, acc))
            elapsed = time.time() - t0
            log_print(f"  epoch {epoch+1:4d}: loss={epoch_loss/n_batches:.4f}, "
                      f"acc={acc:.4f}, time={elapsed:.0f}s")

            pos_snap = model.positions.detach().cpu().numpy().copy()
            snapshots.append((epoch + 1, pos_snap, acc))

    total_time = time.time() - t0
    return snapshots, acc_history, total_time


# === 分析函数 ===

def analyze_perception(model, test_x, test_y):
    """分析感知权重和每类激活模式。"""
    model.eval()
    n_classes = 10
    n_particles = model.n_particles

    # 感知权重（与输入无关，只依赖位置）
    with torch.no_grad():
        pw = model._get_perception_weights().cpu().numpy()  # (N, 784)
        adj = model._get_adjacency().cpu().numpy()  # (N, N)

    # 每类样本的激活统计
    per_class_activation = torch.zeros(n_classes, n_particles, device=DEVICE)
    per_class_count = torch.zeros(n_classes, device=DEVICE)
    # 每类样本的读出前激活
    per_class_readout_activation = torch.zeros(n_classes, n_particles, device=DEVICE)

    with torch.no_grad():
        # 分批处理（内存考虑）
        batch_size = 1000
        for i in range(0, len(test_x), batch_size):
            bx = test_x[i:i + batch_size]
            by = test_y[i:i + batch_size]
            _, h_percept, h_mp, _ = model.forward_with_activations(bx)

            # 每粒子激活强度 = L2 范数
            act_percept = h_percept.norm(dim=-1)  # (B, N)
            act_mp = h_mp.norm(dim=-1)  # (B, N)

            for c in range(n_classes):
                mask = (by == c)
                if mask.any():
                    per_class_activation[c] += act_percept[mask].sum(dim=0)
                    per_class_readout_activation[c] += act_mp[mask].sum(dim=0)
                    per_class_count[c] += mask.sum()

    # 归一化
    for c in range(n_classes):
        if per_class_count[c] > 0:
            per_class_activation[c] /= per_class_count[c]
            per_class_readout_activation[c] /= per_class_count[c]

    return {
        'perception_weights': pw,
        'adjacency': adj,
        'per_class_activation': per_class_activation.cpu().numpy(),
        'per_class_readout_activation': per_class_readout_activation.cpu().numpy(),
        'positions': model.positions.detach().cpu().numpy(),
    }


def analyze_contribution(model, test_x, test_y):
    """分析每个粒子对分类决策的贡献度。

    方法：逐个粒子 mask 为零，看准确率下降多少。
    """
    model.eval()
    n_particles = model.n_particles

    with torch.no_grad():
        # 基线准确率
        logits = model(test_x)
        base_acc = (logits.argmax(1) == test_y).float().mean().item()

    contributions = []
    for p_idx in range(n_particles):
        # 临时把粒子 p_idx 的 embed 置零来测量贡献
        original_embed = model.particle_embed.data[p_idx].clone()
        model.particle_embed.data[p_idx] = 0.0

        with torch.no_grad():
            logits = model(test_x)
            masked_acc = (logits.argmax(1) == test_y).float().mean().item()

        model.particle_embed.data[p_idx] = original_embed
        contributions.append(base_acc - masked_acc)

    return np.array(contributions), base_acc


# === 可视化 ===

def plot_all(snapshots, analysis, contributions, base_acc, acc_history, save_prefix):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    from matplotlib.colors import Normalize

    positions = analysis['positions']
    pw = analysis['perception_weights']
    adj = analysis['adjacency']
    per_class_act = analysis['per_class_activation']
    per_class_readout = analysis['per_class_readout_activation']
    n_particles = positions.shape[0]

    # --- 图1：粒子位置演化 ---
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    snap_indices = np.linspace(0, len(snapshots) - 1, 8, dtype=int)
    for idx, ax in zip(snap_indices, axes.flat):
        ep, pos, acc = snapshots[idx]
        ax.scatter(pos[:, 0], pos[:, 1], c=np.arange(n_particles),
                   cmap='tab20', s=40, edgecolors='k', linewidths=0.5)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_title(f'Epoch {ep} (acc={acc:.3f})')
        ax.grid(True, alpha=0.2)
    fig.suptitle('粒子位置演化', fontsize=14)
    fig.tight_layout()
    fig.savefig(f'{save_prefix}_1_position_evolution.png', dpi=150, bbox_inches='tight')
    log_print(f"Plot -> {save_prefix}_1_position_evolution.png")
    plt.close(fig)

    # --- 图2：感知权重热力图（选 8 个粒子） ---
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    # 选贡献最大的 8 个粒子
    top_particles = np.argsort(contributions)[::-1][:8]
    for i, (p_idx, ax) in enumerate(zip(top_particles, axes.flat)):
        w = pw[p_idx].reshape(28, 28)
        im = ax.imshow(w, cmap='hot', interpolation='nearest')
        ax.set_title(f'P{p_idx} (contrib={contributions[p_idx]:+.3f})')
        ax.scatter([positions[p_idx, 0] * 27], [positions[p_idx, 1] * 27],
                   c='cyan', s=100, marker='*', edgecolors='white', linewidths=1)
        plt.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle('感知权重分布（贡献最大的 8 个粒子，*=粒子位置）', fontsize=14)
    fig.tight_layout()
    fig.savefig(f'{save_prefix}_2_perception_weights.png', dpi=150, bbox_inches='tight')
    log_print(f"Plot -> {save_prefix}_2_perception_weights.png")
    plt.close(fig)

    # --- 图3：最终位置 + 邻接 + 贡献度 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 3a: 位置 + 邻接网络
    ax = axes[0]
    for i in range(n_particles):
        for j in range(i + 1, n_particles):
            if adj[i, j] > 0.1:
                ax.plot([positions[i, 0], positions[j, 0]],
                        [positions[i, 1], positions[j, 1]],
                        'gray', alpha=adj[i, j] * 0.5, linewidth=adj[i, j] * 2)
    scatter = ax.scatter(positions[:, 0], positions[:, 1],
                         c=contributions, cmap='RdYlGn', s=80,
                         edgecolors='k', linewidths=0.5)
    for i in range(n_particles):
        ax.annotate(str(i), (positions[i, 0], positions[i, 1]),
                    fontsize=6, ha='center', va='center')
    plt.colorbar(scatter, ax=ax, label='Contribution')
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.set_title('粒子网络（颜色=贡献度）')
    ax.grid(True, alpha=0.2)

    # 3b: 邻接矩阵
    ax = axes[1]
    im = ax.imshow(adj, cmap='Blues', interpolation='nearest')
    ax.set_title('邻接矩阵')
    ax.set_xlabel('Particle')
    ax.set_ylabel('Particle')
    plt.colorbar(im, ax=ax)

    # 3c: 贡献度排序
    ax = axes[2]
    sorted_idx = np.argsort(contributions)[::-1]
    colors = ['green' if c > 0 else 'red' for c in contributions[sorted_idx]]
    ax.barh(range(n_particles), contributions[sorted_idx], color=colors, alpha=0.7)
    ax.set_yticks(range(n_particles))
    ax.set_yticklabels([f'P{i}' for i in sorted_idx], fontsize=7)
    ax.set_xlabel('Accuracy drop when masked')
    ax.set_title(f'粒子贡献度 (base acc={base_acc:.4f})')
    ax.axvline(x=0, color='k', linewidth=0.5)
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(f'{save_prefix}_3_network_contribution.png', dpi=150, bbox_inches='tight')
    log_print(f"Plot -> {save_prefix}_3_network_contribution.png")
    plt.close(fig)

    # --- 图4：每类激活模式 ---
    fig, axes = plt.subplots(2, 5, figsize=(20, 8))
    for c in range(10):
        ax = axes[c // 5, c % 5]
        act = per_class_readout[c]  # (N,)
        # 在空间中显示每类激活
        scatter = ax.scatter(positions[:, 0], positions[:, 1],
                             c=act, cmap='YlOrRd', s=60,
                             edgecolors='k', linewidths=0.3)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_title(f'Digit {c}')
        plt.colorbar(scatter, ax=ax, fraction=0.046)
    fig.suptitle('各数字的粒子激活模式（消息传递后）', fontsize=14)
    fig.tight_layout()
    fig.savefig(f'{save_prefix}_4_per_class_activation.png', dpi=150, bbox_inches='tight')
    log_print(f"Plot -> {save_prefix}_4_per_class_activation.png")
    plt.close(fig)

    # --- 图5：感知覆盖分析 ---
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # 5a: 所有粒子感知权重叠加 = 像素被关注的总程度
    total_attention = pw.sum(axis=0).reshape(28, 28)
    ax = axes[0]
    im = ax.imshow(total_attention, cmap='hot', interpolation='nearest')
    ax.set_title('总感知覆盖（所有粒子叠加）')
    plt.colorbar(im, ax=ax)

    # 5b: 每个像素的主导粒子
    dominant_particle = pw.argmax(axis=0).reshape(28, 28)
    ax = axes[1]
    im = ax.imshow(dominant_particle, cmap='tab20', interpolation='nearest')
    ax.set_title('像素主导粒子（Voronoi 式分区）')
    plt.colorbar(im, ax=ax)

    # 5c: 感知熵（高熵=多个粒子竞争，低熵=一个粒子主导）
    # H = -sum(p * log(p)) 对每个像素，p = 各粒子的感知权重
    pw_per_pixel = pw.T  # (784, N)
    pw_per_pixel = pw_per_pixel / (pw_per_pixel.sum(axis=1, keepdims=True) + 1e-10)
    entropy = -np.sum(pw_per_pixel * np.log(pw_per_pixel + 1e-10), axis=1).reshape(28, 28)
    ax = axes[2]
    im = ax.imshow(entropy, cmap='viridis', interpolation='nearest')
    ax.set_title('感知竞争度（熵，高=多粒子竞争）')
    plt.colorbar(im, ax=ax)

    fig.tight_layout()
    fig.savefig(f'{save_prefix}_5_coverage_analysis.png', dpi=150, bbox_inches='tight')
    log_print(f"Plot -> {save_prefix}_5_coverage_analysis.png")
    plt.close(fig)

    # --- 图6：位置漂移轨迹 ---
    fig, ax = plt.subplots(1, 1, figsize=(8, 8))
    n_snaps = len(snapshots)
    for p_idx in range(n_particles):
        trajectory = np.array([s[1][p_idx] for s in snapshots])
        alpha_vals = np.linspace(0.15, 1.0, n_snaps)
        for t in range(n_snaps - 1):
            ax.plot(trajectory[t:t+2, 0], trajectory[t:t+2, 1],
                    color=plt.cm.tab20(p_idx % 20), alpha=alpha_vals[t], linewidth=1)
        # 起点和终点
        ax.scatter(trajectory[0, 0], trajectory[0, 1],
                   c='white', edgecolors=plt.cm.tab20(p_idx % 20),
                   s=30, linewidths=1, zorder=5)
        ax.scatter(trajectory[-1, 0], trajectory[-1, 1],
                   c=plt.cm.tab20(p_idx % 20),
                   s=50, edgecolors='k', linewidths=0.5, zorder=5)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_aspect('equal')
    ax.set_title('粒子漂移轨迹（空心=起点，实心=终点）')
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(f'{save_prefix}_6_drift_trajectories.png', dpi=150, bbox_inches='tight')
    log_print(f"Plot -> {save_prefix}_6_drift_trajectories.png")
    plt.close(fig)


# === 主函数 ===

def main():
    N_PARTICLES = 32
    D_HIDDEN = 21
    RADIUS = 0.3
    PERCEPTION_RADIUS = 0.15
    N_EPOCHS = 500
    SEED = 42
    LR = 0.001
    SNAPSHOT_INTERVAL = 50

    log_print("=" * 70)
    log_print("Step 48: 粒子行为可视化与分析")
    log_print("=" * 70)
    log_print(f"N={N_PARTICLES}, d={D_HIDDEN}, r_p={PERCEPTION_RADIUS}, "
              f"r_c={RADIUS}, epochs={N_EPOCHS}")

    train_x, train_y, test_x, test_y = load_mnist()

    # 训练 + 位置快照
    log_print("\n--- 训练（带位置快照）---")
    torch.manual_seed(SEED)
    model = ParticleMNIST(N_PARTICLES, D_HIDDEN, 10, RADIUS,
                          learnable_pos=True, seed=SEED,
                          perception_radius=PERCEPTION_RADIUS)
    n_params = sum(p.numel() for p in model.parameters())
    log_print(f"参数量: {n_params}")

    snapshots, acc_history, train_time = train_with_snapshots(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, snapshot_interval=SNAPSHOT_INTERVAL)
    log_print(f"\n训练完成: {train_time:.0f}s")

    # 分析
    log_print("\n--- 行为分析 ---")
    analysis = analyze_perception(model, test_x, test_y)

    # 贡献度分析
    log_print("计算粒子贡献度（逐个 mask）...")
    contributions, base_acc = analyze_contribution(model, test_x, test_y)
    log_print(f"基线准确率: {base_acc:.4f}")

    # 关键统计
    pos = analysis['positions']
    pw = analysis['perception_weights']
    adj = analysis['adjacency']

    log_print(f"\n--- 关键统计 ---")

    # 位置漂移
    init_pos = snapshots[0][1]
    final_pos = snapshots[-1][1]
    drifts = np.linalg.norm(final_pos - init_pos, axis=1)
    log_print(f"位置漂移: mean={drifts.mean():.4f}, max={drifts.max():.4f}, "
              f"min={drifts.min():.4f}")

    # 感知集中度：每个粒子的 top-K 像素权重占比
    for k in [10, 50, 100]:
        top_k_sum = np.sort(pw, axis=1)[:, -k:].sum(axis=1)
        log_print(f"感知集中度 top-{k}: mean={top_k_sum.mean():.4f}, "
                  f"min={top_k_sum.min():.4f}, max={top_k_sum.max():.4f}")

    # 有效感知范围：权重 > 1/784 的像素数
    threshold = 1.0 / 784
    effective_pixels = (pw > threshold).sum(axis=1)
    log_print(f"有效感知像素数: mean={effective_pixels.mean():.1f}, "
              f"min={effective_pixels.min()}, max={effective_pixels.max()}")

    # 邻接统计
    n_edges = (adj > 0.5).sum()
    avg_degree = (adj > 0.5).sum(axis=1).mean()
    log_print(f"邻接: edges(>0.5)={n_edges}, avg_degree={avg_degree:.1f}")

    # 贡献度统计
    log_print(f"贡献度: mean={contributions.mean():.4f}, "
              f"max={contributions.max():.4f} (P{contributions.argmax()}), "
              f"min={contributions.min():.4f} (P{contributions.argmin()})")
    n_positive = (contributions > 0).sum()
    n_negative = (contributions < 0).sum()
    log_print(f"正贡献粒子: {n_positive}, 负贡献粒子: {n_negative}")

    # 每类激活分化度：类间方差 / 类内方差
    act = analysis['per_class_readout_activation']  # (10, N)
    between_var = act.var(axis=0).mean()  # 每个粒子跨类的方差，再平均
    log_print(f"类间激活方差（分化度）: {between_var:.4f}")

    # 最大分化粒子
    per_particle_var = act.var(axis=0)
    top_diff = np.argsort(per_particle_var)[::-1][:5]
    log_print(f"分化最大的 5 个粒子: {top_diff.tolist()}")

    # 保存数据
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'n_epochs': N_EPOCHS, 'seed': SEED,
            'perception_radius': PERCEPTION_RADIUS, 'radius': RADIUS,
        },
        'snapshots': [(int(e), p.tolist(), float(a)) for e, p, a in snapshots],
        'acc_history': acc_history,
        'train_time': train_time,
        'contributions': contributions.tolist(),
        'base_acc': base_acc,
        'drifts': drifts.tolist(),
        'effective_pixels': effective_pixels.tolist(),
        'per_class_activation': act.tolist(),
    }
    json_path = 'devlog/log/step48-particle-analysis.json'
    with open(json_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> {json_path}")

    # 可视化
    log_print("\n--- 生成可视化 ---")
    save_prefix = 'devlog/log/step48'
    plot_all(snapshots, analysis, contributions, base_acc, acc_history, save_prefix)

    log_print(f"\n{'='*70}")
    log_print("Step 48 完成")
    log_print(f"{'='*70}")
    log_print(f"\n输出文件:")
    log_print(f"  日志: {LOG_PATH}")
    log_print(f"  数据: {json_path}")
    log_print(f"  图1: {save_prefix}_1_position_evolution.png — 位置演化")
    log_print(f"  图2: {save_prefix}_2_perception_weights.png — 感知权重")
    log_print(f"  图3: {save_prefix}_3_network_contribution.png — 网络+贡献度")
    log_print(f"  图4: {save_prefix}_4_per_class_activation.png — 每类激活")
    log_print(f"  图5: {save_prefix}_5_coverage_analysis.png — 覆盖分析")
    log_print(f"  图6: {save_prefix}_6_drift_trajectories.png — 漂移轨迹")


if __name__ == '__main__':
    main()
