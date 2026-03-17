"""粒子 vs MLP 高维度对比 (Step 46+)

Step 46 在 8 维上 learnable-spatial(0.025) ≈ mlp-small(0.022)，差距太小。
加大维度到 32，测试在更紧的局部感知约束下差距是否拉开。

对比维度：D_IN = 8, 16, 32
粒子数固定 24，维度增加 → 粒子/维度比下降 → 局部感知约束更紧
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
LOG_PATH = 'devlog/log/v6-particle-vs-mlp-hard.log'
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

def make_hard_regression_data(d_in: int, n_train: int = 3000,
                              n_test: int = 500, seed: int = 42) -> tuple:
    """可变维度的跨维度交互回归。

    y = sum sin(wi*xi) + sum_{近邻对} 0.3*xi*xj
    交互项只取相邻维度对（避免 O(d²) 项），保持任务难度合理。
    """
    rng = np.random.RandomState(seed)
    w = np.linspace(1.0, 4.5, d_in).astype(np.float32)

    def f(x: np.ndarray) -> np.ndarray:
        # 独立项
        y = np.sum(np.sin(w * x), axis=1)
        # 近邻交互项（每个维度和下一个维度）
        for i in range(d_in - 1):
            y += 0.3 * x[:, i] * x[:, i + 1]
        # 跨距交互（每隔 d_in//4 的维度对）
        step = max(d_in // 4, 1)
        for i in range(0, d_in - step, step):
            y += 0.2 * x[:, i] * x[:, i + step]
        return y

    x_train = rng.uniform(-1, 1, (n_train, d_in)).astype(np.float32)
    y_train = f(x_train).astype(np.float32)
    x_test = rng.uniform(-1, 1, (n_test, d_in)).astype(np.float32)
    y_test = f(x_test).astype(np.float32)

    return (torch.from_numpy(x_train).to(DEVICE),
            torch.from_numpy(y_train).to(DEVICE),
            torch.from_numpy(x_test).to(DEVICE),
            torch.from_numpy(y_test).to(DEVICE))


# === 粒子模型 ===

class LocalPerceptionParticleNetwork(nn.Module):
    def __init__(self, n_particles: int, d_in: int, d_out: int, d_hidden: int,
                 radius: float, learnable_pos: bool = False,
                 n_mp_rounds: int = 2, seed: int = 42,
                 perception_radius: float = 0.4):
        super().__init__()
        self.n_particles = n_particles
        self.d_in = d_in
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

        angles = torch.linspace(0, 2 * 3.14159 * (1 - 1 / d_in), d_in)
        anchors = torch.stack([
            0.5 + 0.35 * torch.cos(angles),
            0.5 + 0.35 * torch.sin(angles),
        ], dim=1)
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
            nn.Linear(d_hidden, d_out),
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
        return self.readout(out).squeeze(-1)


# === MLP ===

class BaselineMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden_size: int, n_layers: int = 3):
        super().__init__()
        layers = [nn.Linear(d_in, hidden_size), nn.ReLU()]
        for _ in range(n_layers - 2):
            layers.extend([nn.Linear(hidden_size, hidden_size), nn.ReLU()])
        layers.append(nn.Linear(hidden_size, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# === 训练 ===

def train_and_eval(model: nn.Module, train_x: torch.Tensor, train_y: torch.Tensor,
                   test_x: torch.Tensor, test_y: torch.Tensor,
                   n_epochs: int = 800, batch_size: int = 128,
                   lr: float = 0.003) -> dict:
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    train_losses = []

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

    model.eval()
    with torch.no_grad():
        final_mse = F.mse_loss(model(test_x), test_y).item()

    n_params = sum(p.numel() for p in model.parameters())
    return {
        'train_losses': train_losses,
        'final_test_mse': final_mse,
        'n_params': n_params,
    }


def compute_mlp_hidden(target_params: int, d_in: int) -> int:
    """计算匹配目标参数量的 MLP hidden size。
    3层MLP: d_in*h + h + h*h + h + h*1 + 1 = h² + (d_in+2)*h + 1
    """
    # 解 h² + (d_in+2)*h + 1 = target
    a, b, c = 1, d_in + 2, 1 - target_params
    h = int((-b + (b**2 - 4*a*c)**0.5) / (2*a))
    return max(h, 8)


# === 主函数 ===

def main():
    N_PARTICLES = 24
    D_HIDDEN = 16
    RADIUS = 0.3
    N_EPOCHS = 800
    N_SEEDS = 5
    LR = 0.003
    PERCEPTION_RADIUS = 0.4

    DIMS = [8, 16, 32]

    log_print("=" * 70)
    log_print("粒子 vs MLP 多维度对比 (Step 46+)")
    log_print("=" * 70)
    log_print(f"N_PARTICLES={N_PARTICLES}, DIMS={DIMS}")
    log_print(f"N_EPOCHS={N_EPOCHS}, N_SEEDS={N_SEEDS}")
    log_print(f"粒子/维度比: {[f'{N_PARTICLES}/{d}={N_PARTICLES/d:.1f}' for d in DIMS]}")

    all_summary = {}

    for d_in in DIMS:
        log_print(f"\n{'='*70}")
        log_print(f"D_IN = {d_in} (粒子/维度比 = {N_PARTICLES/d_in:.1f})")
        log_print(f"{'='*70}")

        # 计算粒子参数量
        torch.manual_seed(0)
        ref = LocalPerceptionParticleNetwork(
            N_PARTICLES, d_in, 1, D_HIDDEN, RADIUS,
            learnable_pos=True, seed=0, perception_radius=PERCEPTION_RADIUS)
        particle_params = sum(p.numel() for p in ref.parameters())

        # 匹配 MLP hidden size
        mlp_h = compute_mlp_hidden(particle_params, d_in)
        ref_mlp = BaselineMLP(d_in, 1, mlp_h)
        mlp_params = sum(p.numel() for p in ref_mlp.parameters())

        log_print(f"  particle params: {particle_params}, mlp params: {mlp_params} (h={mlp_h})")

        results = {'learnable-spatial': [], 'fixed-spatial': [], 'mlp': []}

        for seed in range(N_SEEDS):
            train_x, train_y, test_x, test_y = make_hard_regression_data(
                d_in=d_in, seed=seed)

            # learnable-spatial
            torch.manual_seed(seed)
            model = LocalPerceptionParticleNetwork(
                N_PARTICLES, d_in, 1, D_HIDDEN, RADIUS, seed=seed,
                learnable_pos=True, perception_radius=PERCEPTION_RADIUS)
            r = train_and_eval(model, train_x, train_y, test_x, test_y,
                               n_epochs=N_EPOCHS, lr=LR)
            results['learnable-spatial'].append(r)

            # fixed-spatial
            torch.manual_seed(seed)
            model = LocalPerceptionParticleNetwork(
                N_PARTICLES, d_in, 1, D_HIDDEN, RADIUS, seed=seed,
                learnable_pos=False, perception_radius=PERCEPTION_RADIUS)
            r = train_and_eval(model, train_x, train_y, test_x, test_y,
                               n_epochs=N_EPOCHS, lr=LR)
            results['fixed-spatial'].append(r)

            # mlp
            torch.manual_seed(seed)
            model = BaselineMLP(d_in, 1, mlp_h)
            r = train_and_eval(model, train_x, train_y, test_x, test_y,
                               n_epochs=N_EPOCHS, lr=LR)
            results['mlp'].append(r)

            ls = results['learnable-spatial'][-1]['final_test_mse']
            fs = results['fixed-spatial'][-1]['final_test_mse']
            ml = results['mlp'][-1]['final_test_mse']
            log_print(f"  seed {seed}: learnable={ls:.4f}, fixed={fs:.4f}, mlp={ml:.4f}")

        # 汇总
        dim_summary = {}
        for name in results:
            mses = [r['final_test_mse'] for r in results[name]]
            dim_summary[name] = {
                'mean_mse': float(np.mean(mses)),
                'std_mse': float(np.std(mses)),
                'n_params': results[name][0]['n_params'],
                'all_mse': [float(m) for m in mses],
            }

        all_summary[d_in] = dim_summary

        ls_m = dim_summary['learnable-spatial']['mean_mse']
        fs_m = dim_summary['fixed-spatial']['mean_mse']
        ml_m = dim_summary['mlp']['mean_mse']
        log_print(f"\n  Summary D_IN={d_in}:")
        log_print(f"    learnable-spatial: {ls_m:.4f} +/- {dim_summary['learnable-spatial']['std_mse']:.4f}")
        log_print(f"    fixed-spatial:     {fs_m:.4f} +/- {dim_summary['fixed-spatial']['std_mse']:.4f}")
        log_print(f"    mlp:               {ml_m:.4f} +/- {dim_summary['mlp']['std_mse']:.4f}")
        log_print(f"    particle/mlp ratio: {ls_m/ml_m:.2f}x")
        log_print(f"    self-org gain:      {((fs_m-ls_m)/fs_m*100):.1f}%")

    # === 跨维度汇总 ===
    log_print(f"\n{'='*70}")
    log_print("Cross-dimension Summary")
    log_print(f"{'='*70}")
    log_print(f"{'D_IN':>5} {'ratio':>6} {'learnable':>10} {'fixed':>10} "
              f"{'mlp':>10} {'p/mlp':>6} {'selforg%':>8}")
    log_print("-" * 65)

    for d_in in DIMS:
        s = all_summary[d_in]
        ls = s['learnable-spatial']['mean_mse']
        fs = s['fixed-spatial']['mean_mse']
        ml = s['mlp']['mean_mse']
        ratio = N_PARTICLES / d_in
        log_print(f"{d_in:>5} {ratio:>6.1f} {ls:>10.4f} {fs:>10.4f} "
                  f"{ml:>10.4f} {ls/ml:>6.2f}x {(fs-ls)/fs*100:>7.1f}%")

    # 趋势分析
    log_print(f"\n--- Trend Analysis ---")
    ratios = [all_summary[d]['learnable-spatial']['mean_mse'] /
              all_summary[d]['mlp']['mean_mse'] for d in DIMS]
    if ratios[-1] > ratios[0] * 1.5:
        log_print("DIVERGING: 维度增加时粒子与 MLP 差距扩大 — 局部感知约束加重")
        trend = "diverging"
    elif ratios[-1] < ratios[0] * 0.8:
        log_print("CONVERGING: 维度增加时粒子与 MLP 差距缩小 — 自组织优势增强")
        trend = "converging"
    else:
        log_print("STABLE: 维度增加时粒子与 MLP 差距基本不变")
        trend = "stable"

    # 保存
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'dims': DIMS, 'n_epochs': N_EPOCHS, 'n_seeds': N_SEEDS,
        },
        'summary': {str(k): v for k, v in all_summary.items()},
        'trend': trend,
    }
    with open('devlog/log/v6-particle-vs-mlp-hard.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/v6-particle-vs-mlp-hard.json")

    # === 画图 ===
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # (1) 各维度 MSE 柱状图
        ax = axes[0]
        x = np.arange(len(DIMS))
        w = 0.25
        for i, (name, color) in enumerate([
            ('learnable-spatial', '#2ca02c'),
            ('fixed-spatial', '#ff7f0e'),
            ('mlp', '#1f77b4'),
        ]):
            means = [all_summary[d][name]['mean_mse'] for d in DIMS]
            stds = [all_summary[d][name]['std_mse'] for d in DIMS]
            ax.bar(x + i * w, means, w, yerr=stds, label=name,
                   color=color, alpha=0.8, capsize=3)
        ax.set_xticks(x + w)
        ax.set_xticklabels([f'D={d}' for d in DIMS])
        ax.set_ylabel('Test MSE')
        ax.set_title('MSE by Dimension')
        ax.legend(fontsize=7)
        ax.set_yscale('log')

        # (2) particle/mlp ratio 随维度变化
        ax = axes[1]
        ratios = [all_summary[d]['learnable-spatial']['mean_mse'] /
                  all_summary[d]['mlp']['mean_mse'] for d in DIMS]
        ax.plot(DIMS, ratios, 'o-', color='#2ca02c', linewidth=2, markersize=8)
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='parity')
        ax.set_xlabel('Input Dimension')
        ax.set_ylabel('particle MSE / MLP MSE')
        ax.set_title('Particle vs MLP Gap by Dimension')
        ax.legend()

        # (3) 自组织增益随维度变化
        ax = axes[2]
        gains = [(all_summary[d]['fixed-spatial']['mean_mse'] -
                  all_summary[d]['learnable-spatial']['mean_mse']) /
                 all_summary[d]['fixed-spatial']['mean_mse'] * 100
                 for d in DIMS]
        ax.plot(DIMS, gains, 's-', color='#d62728', linewidth=2, markersize=8)
        ax.set_xlabel('Input Dimension')
        ax.set_ylabel('Self-org Gain (%)')
        ax.set_title('Self-Organization Benefit by Dimension')

        fig.suptitle(f'Particle vs MLP: Scaling with Dimension (trend: {trend})',
                     fontsize=12, fontweight='bold')
        fig.tight_layout()
        fig.savefig('devlog/log/v6-particle-vs-mlp-hard.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/v6-particle-vs-mlp-hard.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
