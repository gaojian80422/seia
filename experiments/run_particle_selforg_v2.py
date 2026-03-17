"""粒子自组织验证 v2：局部感知 + 协作 (Step 45+)

Step 45 发现：任务太简单时位置学习无额外收益。
本实验加大难度：每个粒子只能感知输入的一部分（由空间位置决定），
必须通过邻居间的信息交换来重建完整信息。

关键改变：
- 输入是 8 维（模拟多传感器/多 patch 场景）
- 每个粒子根据其 2D 位置，只能"看到"空间上最近的几个输入维度
- 任务需要整合多个维度的信息才能完成
- 这迫使粒子通过空间组织来优化信息流

假说：当信息分布在空间中，空间自组织能优化信息路由，
learnable-spatial 应显著优于 fixed-spatial。
"""
import sys
import os
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 日志
os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/v6-particle-selforg-v2.log'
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

def make_hard_regression_data(d_in: int = 8, n_train: int = 3000,
                              n_test: int = 500, seed: int = 42) -> tuple:
    """需要跨维度交互的回归任务。

    y = sum_i sin(w_i * x_i) + sum_{i<j} 0.3 * x_i * x_j
    第一项是独立的，第二项需要跨维度交互。
    """
    rng = np.random.RandomState(seed)
    # 固定权重
    w = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])[:d_in]

    def f(x: np.ndarray) -> np.ndarray:
        # 独立项
        y = np.sum(np.sin(w * x), axis=1)
        # 交互项（所有对的乘积之和）
        for i in range(d_in):
            for j in range(i + 1, d_in):
                y += 0.3 * x[:, i] * x[:, j]
        return y

    x_train = rng.uniform(-1, 1, (n_train, d_in)).astype(np.float32)
    y_train = f(x_train).astype(np.float32)
    x_test = rng.uniform(-1, 1, (n_test, d_in)).astype(np.float32)
    y_test = f(x_test).astype(np.float32)

    return (torch.from_numpy(x_train).to(DEVICE),
            torch.from_numpy(y_train).to(DEVICE),
            torch.from_numpy(x_test).to(DEVICE),
            torch.from_numpy(y_test).to(DEVICE))


# === 模型 ===

class LocalPerceptionParticleNetwork(nn.Module):
    """带局部感知的粒子网络。

    每个粒子根据其位置只能看到输入的一个子集（通过软注意力加权）。
    输入维度被映射到 2D 空间中的固定锚点。
    粒子位置离哪些锚点近，就能感知哪些输入维度。
    """

    def __init__(self, n_particles: int, d_in: int, d_out: int, d_hidden: int,
                 radius: float, connectivity: str = 'spatial',
                 learnable_pos: bool = False, n_mp_rounds: int = 2,
                 random_edge_prob: float = 0.2, seed: int = 42,
                 perception_radius: float = 0.4):
        super().__init__()
        self.n_particles = n_particles
        self.d_in = d_in
        self.d_hidden = d_hidden
        self.radius = radius
        self.connectivity = connectivity
        self.n_mp_rounds = n_mp_rounds
        self.perception_radius = perception_radius

        rng = torch.Generator().manual_seed(seed)

        # 粒子位置
        init_pos = torch.rand(n_particles, 2, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        # 输入锚点：d_in 个维度均匀分布在 2D 空间
        # 围成一个圆，确保各维度有空间分离
        angles = torch.linspace(0, 2 * 3.14159 * (1 - 1 / d_in), d_in)
        anchors = torch.stack([
            0.5 + 0.35 * torch.cos(angles),
            0.5 + 0.35 * torch.sin(angles),
        ], dim=1)  # (d_in, 2)
        self.register_buffer('input_anchors', anchors)

        # 粒子嵌入
        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)

        # 输入投影（per-dimension → d_hidden）
        self.dim_proj = nn.Linear(1, d_hidden)

        # 消息传递层
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(n_mp_rounds)
        ])

        # 读出
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_out),
        )

        # 随机连接
        if connectivity == 'random':
            rand_adj = torch.rand(n_particles, n_particles, generator=rng)
            rand_adj = (rand_adj < random_edge_prob).float()
            rand_adj = rand_adj * (1 - torch.eye(n_particles))
            rand_adj = ((rand_adj + rand_adj.t()) > 0).float()
            self.register_buffer('random_adj', rand_adj)

    def _get_perception_weights(self) -> torch.Tensor:
        """计算每个粒子对每个输入维度的感知权重。

        返回: (n_particles, d_in)，每行 softmax 归一化。
        """
        pos = self.positions  # (N, 2)
        anchors = self.input_anchors  # (d_in, 2)
        # 粒子到各锚点的距离
        diff = pos.unsqueeze(1) - anchors.unsqueeze(0)  # (N, d_in, 2)
        dist = torch.norm(diff + 1e-8, dim=-1)  # (N, d_in)
        # 软注意力：距离越近权重越大
        temperature = self.perception_radius * 0.3
        weights = torch.softmax(-dist / temperature, dim=1)  # (N, d_in)
        return weights

    def _get_adjacency(self) -> torch.Tensor:
        """计算邻接矩阵。"""
        if self.connectivity == 'random':
            return self.random_adj

        pos = self.positions
        diff = pos.unsqueeze(0) - pos.unsqueeze(1)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.radius * 0.15
        adj = torch.sigmoid((self.radius - dist) / temperature)
        adj = adj * (1 - torch.eye(self.n_particles, device=adj.device))
        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, d_in) -> (batch, d_out)"""
        batch = x.shape[0]

        # 每个维度独立投影
        x_per_dim = x.unsqueeze(-1)  # (batch, d_in, 1)
        dim_features = self.dim_proj(x_per_dim)  # (batch, d_in, d_hidden)

        # 感知权重：每个粒子加权聚合所有维度的特征
        pw = self._get_perception_weights()  # (N, d_in)
        # (N, d_in) x (batch, d_in, d_hidden) -> (batch, N, d_hidden)
        h = torch.einsum('nd,bde->bne', pw, dim_features)

        # 加粒子嵌入
        h = h + self.particle_embed.unsqueeze(0)
        h = F.relu(h)

        # 消息传递
        adj = self._get_adjacency()
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj_norm = adj / degree

        for mp_layer in self.mp_layers:
            neighbor_h = torch.matmul(adj_norm, h)
            combined = torch.cat([h, neighbor_h], dim=-1)
            h = F.relu(mp_layer(combined))

        # 读出
        out = h.mean(dim=1)
        return self.readout(out).squeeze(-1)


# === 训练 ===

def train_and_eval(model: nn.Module, train_x: torch.Tensor, train_y: torch.Tensor,
                   test_x: torch.Tensor, test_y: torch.Tensor,
                   n_epochs: int = 800, batch_size: int = 128,
                   lr: float = 0.003) -> dict:
    """训练并返回结果。"""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    train_losses = []
    test_checkpoints = []

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            bx, by = train_x[idx], train_y[idx]

            optimizer.zero_grad()
            pred = model(bx)
            loss = F.mse_loss(pred, by)
            loss.backward()
            optimizer.step()

            if isinstance(getattr(model, 'positions', None), nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        train_losses.append(epoch_loss / n_batches)

        if (epoch + 1) % 200 == 0:
            model.eval()
            with torch.no_grad():
                test_loss = F.mse_loss(model(test_x), test_y).item()
            test_checkpoints.append((epoch + 1, test_loss))
            log_print(f"      epoch {epoch+1}: test_mse={test_loss:.6f}")

    model.eval()
    with torch.no_grad():
        final_mse = F.mse_loss(model(test_x), test_y).item()

    pos = model.positions.detach().cpu().numpy()

    return {
        'train_losses': train_losses,
        'test_checkpoints': test_checkpoints,
        'final_test_mse': final_mse,
        'final_positions': pos.tolist(),
    }


def analyze_connectivity(model) -> dict:
    adj = model._get_adjacency().detach().cpu().numpy()
    degrees = adj.sum(axis=1)
    return {
        'avg_degree': float(degrees.mean()),
        'min_degree': float(degrees.min()),
        'max_degree': float(degrees.max()),
    }


def analyze_perception(model) -> dict:
    """分析粒子的感知模式。"""
    pw = model._get_perception_weights().detach().cpu().numpy()  # (N, d_in)
    # 每个粒子最关注哪个维度
    dominant_dim = pw.argmax(axis=1)
    # 感知集中度（最大权重 vs 均匀分布）
    max_weight = pw.max(axis=1)
    return {
        'dominant_dims': dominant_dim.tolist(),
        'n_unique_dominant': len(set(dominant_dim.tolist())),
        'avg_max_perception': float(max_weight.mean()),
        'min_max_perception': float(max_weight.min()),
    }


# === 主函数 ===

def main():
    N_PARTICLES = 24
    D_IN = 8
    D_HIDDEN = 16
    RADIUS = 0.3
    N_EPOCHS = 800
    N_SEEDS = 5
    LR = 0.003
    RANDOM_EDGE_PROB = 0.25
    PERCEPTION_RADIUS = 0.4

    log_print("=" * 70)
    log_print("粒子自组织验证 v2：局部感知 + 协作 (Step 45+)")
    log_print("=" * 70)
    log_print(f"N_PARTICLES={N_PARTICLES}, D_IN={D_IN}, D_HIDDEN={D_HIDDEN}")
    log_print(f"RADIUS={RADIUS}, PERCEPTION_RADIUS={PERCEPTION_RADIUS}")
    log_print(f"N_EPOCHS={N_EPOCHS}, N_SEEDS={N_SEEDS}")

    conditions = {
        'fixed-random':      {'connectivity': 'random',  'learnable_pos': False},
        'fixed-spatial':     {'connectivity': 'spatial',  'learnable_pos': False},
        'learnable-spatial': {'connectivity': 'spatial',  'learnable_pos': True},
    }

    all_results = {name: [] for name in conditions}

    for seed in range(N_SEEDS):
        log_print(f"\n--- Seed {seed} ---")
        train_x, train_y, test_x, test_y = make_hard_regression_data(
            d_in=D_IN, seed=seed)

        for cond_name, cond_params in conditions.items():
            torch.manual_seed(seed)
            model = LocalPerceptionParticleNetwork(
                n_particles=N_PARTICLES, d_in=D_IN, d_out=1,
                d_hidden=D_HIDDEN, radius=RADIUS, seed=seed,
                random_edge_prob=RANDOM_EDGE_PROB,
                perception_radius=PERCEPTION_RADIUS,
                **cond_params,
            )

            log_print(f"  {cond_name}:")
            result = train_and_eval(
                model, train_x, train_y, test_x, test_y,
                n_epochs=N_EPOCHS, lr=LR,
            )

            conn = analyze_connectivity(model)
            perc = analyze_perception(model)
            result['connectivity'] = conn
            result['perception'] = perc
            all_results[cond_name].append(result)

            log_print(f"    FINAL: MSE={result['final_test_mse']:.6f}, "
                      f"avg_deg={conn['avg_degree']:.1f}, "
                      f"unique_dims={perc['n_unique_dominant']}/{D_IN}")

    # === 汇总 ===
    log_print(f"\n{'=' * 70}")
    log_print("Summary (mean +/- std over seeds)")
    log_print(f"{'=' * 70}")

    summary = {}
    for name in conditions:
        mses = [r['final_test_mse'] for r in all_results[name]]
        mean_mse = float(np.mean(mses))
        std_mse = float(np.std(mses))
        summary[name] = {'mean_mse': mean_mse, 'std_mse': std_mse,
                         'all_mse': [float(m) for m in mses]}

        # 感知分析汇总
        unique_dims = [r['perception']['n_unique_dominant']
                       for r in all_results[name]]
        summary[name]['avg_unique_dims'] = float(np.mean(unique_dims))

        log_print(f"  {name:20s}: MSE = {mean_mse:.6f} +/- {std_mse:.6f}, "
                  f"unique_dims = {np.mean(unique_dims):.1f}/{D_IN}")

    # 参数量
    torch.manual_seed(0)
    sample = LocalPerceptionParticleNetwork(
        N_PARTICLES, D_IN, 1, D_HIDDEN, RADIUS, learnable_pos=True, seed=0,
        perception_radius=PERCEPTION_RADIUS)
    n_params = sum(p.numel() for p in sample.parameters())
    log_print(f"\nTotal parameters (learnable-spatial): {n_params}")

    # 关键对比
    log_print(f"\n--- Key Comparisons ---")
    fr = summary['fixed-random']['mean_mse']
    fs = summary['fixed-spatial']['mean_mse']
    ls = summary['learnable-spatial']['mean_mse']

    log_print(f"  fixed-spatial vs fixed-random:  {((fr - fs) / fr * 100):+.1f}% "
              f"({'spatial helps' if fs < fr else 'spatial hurts'})")
    log_print(f"  learnable vs fixed-spatial:     {((fs - ls) / fs * 100):+.1f}% "
              f"({'learning helps' if ls < fs else 'learning hurts'})")
    log_print(f"  learnable vs fixed-random:      {((fr - ls) / fr * 100):+.1f}% "
              f"({'overall better' if ls < fr else 'overall worse'})")

    # 判定
    log_print(f"\n--- Verdict ---")
    if ls < fs < fr:
        verdict = "positive"
        log_print("POSITIVE: (3) < (2) < (1) — 空间自组织有计算价值")
    elif ls < fs and ls < fr:
        verdict = "partial-positive"
        log_print("PARTIAL: learnable-spatial 最好，但顺序不完全符合预期")
    elif ls < fr:
        verdict = "weak-positive"
        log_print("WEAK: learnable-spatial 优于随机基线")
    else:
        verdict = "negative"
        log_print("NEGATIVE: 可学习位置没有优势")

    # 位置漂移
    log_print(f"\n--- Position Drift (last seed) ---")
    rng = torch.Generator().manual_seed(N_SEEDS - 1)
    init_pos = torch.rand(N_PARTICLES, 2, generator=rng).numpy()
    final_pos = np.array(all_results['learnable-spatial'][-1]['final_positions'])
    drift = np.linalg.norm(final_pos - init_pos, axis=1)
    log_print(f"  mean: {drift.mean():.4f}, max: {drift.max():.4f}")

    # 保存 JSON
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_in': D_IN, 'd_hidden': D_HIDDEN,
            'radius': RADIUS, 'perception_radius': PERCEPTION_RADIUS,
            'n_epochs': N_EPOCHS, 'n_seeds': N_SEEDS,
        },
        'summary': summary,
        'verdict': verdict,
        'n_params': n_params,
    }
    with open('devlog/log/v6-particle-selforg-v2.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/v6-particle-selforg-v2.json")

    # === 画图 ===
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 4, figsize=(20, 5))

        # (1) 学习曲线
        ax = axes[0]
        style = {'fixed-random': ('#d62728', '--'),
                 'fixed-spatial': ('#ff7f0e', '-.'),
                 'learnable-spatial': ('#2ca02c', '-')}
        for name, (color, ls) in style.items():
            curves = [r['train_losses'] for r in all_results[name]]
            mean_curve = np.mean(curves, axis=0)
            ax.plot(mean_curve, label=name, color=color, linestyle=ls, alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Train MSE')
        ax.set_title('Learning Curves')
        ax.legend(fontsize=7)
        ax.set_yscale('log')

        # (2) 最终 MSE
        ax = axes[1]
        names = list(conditions.keys())
        means = [summary[n]['mean_mse'] for n in names]
        stds = [summary[n]['std_mse'] for n in names]
        colors = ['#d62728', '#ff7f0e', '#2ca02c']
        bars = ax.bar(range(3), means, yerr=stds, color=colors, alpha=0.8,
                      capsize=5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['fixed\nrandom', 'fixed\nspatial', 'learnable\nspatial'],
                           fontsize=8)
        ax.set_ylabel('Test MSE')
        ax.set_title('Final Test MSE')
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{m:.4f}', ha='center', va='bottom', fontsize=7)

        # (3) 粒子位置 + 输入锚点
        ax = axes[2]
        anchors = sample.input_anchors.numpy()
        ax.scatter(init_pos[:, 0], init_pos[:, 1], c='gray', alpha=0.3,
                   s=25, label='initial pos', zorder=2)
        ax.scatter(final_pos[:, 0], final_pos[:, 1], c='#2ca02c',
                   s=50, label='learned pos', zorder=3)
        ax.scatter(anchors[:, 0], anchors[:, 1], c='blue', marker='*',
                   s=100, label='input anchors', zorder=4)
        for i in range(D_IN):
            ax.annotate(f'd{i}', (anchors[i, 0], anchors[i, 1]),
                        fontsize=7, ha='center', va='bottom', color='blue')
        for i in range(N_PARTICLES):
            ax.annotate('', xy=(final_pos[i, 0], final_pos[i, 1]),
                        xytext=(init_pos[i, 0], init_pos[i, 1]),
                        arrowprops=dict(arrowstyle='->', color='gray',
                                        alpha=0.2, lw=0.5))
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_title('Positions + Input Anchors')
        ax.legend(fontsize=7)

        # (4) 感知分布热力图（learnable-spatial, last seed）
        ax = axes[3]
        last_model_result = all_results['learnable-spatial'][-1]
        # 重建模型获取感知权重
        torch.manual_seed(N_SEEDS - 1)
        last_model = LocalPerceptionParticleNetwork(
            N_PARTICLES, D_IN, 1, D_HIDDEN, RADIUS, seed=N_SEEDS - 1,
            learnable_pos=True, perception_radius=PERCEPTION_RADIUS)
        last_model.positions = nn.Parameter(
            torch.tensor(last_model_result['final_positions']).float())
        pw = last_model._get_perception_weights().detach().numpy()
        im = ax.imshow(pw, aspect='auto', cmap='YlOrRd')
        ax.set_xlabel('Input Dimension')
        ax.set_ylabel('Particle')
        ax.set_title('Perception Weights')
        plt.colorbar(im, ax=ax, shrink=0.8)

        fig.suptitle(f'Particle Self-Org v2: Local Perception (verdict: {verdict})',
                     fontsize=12, fontweight='bold')
        fig.tight_layout()
        fig.savefig('devlog/log/v6-particle-selforg-v2.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/v6-particle-selforg-v2.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
