"""粒子 vs MLP 基线对比 (Step 46)

核心问题：learnable-spatial 粒子方案在局部感知场景下碾压 fixed 粒子，
但如果 MLP 能看到全部输入，它的表现如何？

这决定了粒子方案的价值定性：
- MLP < learnable-spatial：重大发现（受约束方案超越无约束）
- MLP ≈ learnable-spatial：空间自组织能弥补局部感知约束，有实用价值
- MLP >> learnable-spatial：局部感知是负担，自组织只是在补救自己造成的问题

复用 v2 的任务和粒子模型，增加两个 MLP 基线：
(a) MLP-small: 参数量匹配粒子网络 (~1800)
(b) MLP-large: 参数量翻倍 (~3600)，看上界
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
LOG_PATH = 'devlog/log/v6-particle-vs-mlp.log'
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


# === 数据（复用 v2） ===

def make_hard_regression_data(d_in: int = 8, n_train: int = 3000,
                              n_test: int = 500, seed: int = 42) -> tuple:
    """y = sum sin(wi*xi) + sum 0.3*xi*xj"""
    rng = np.random.RandomState(seed)
    w = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5])[:d_in]

    def f(x: np.ndarray) -> np.ndarray:
        y = np.sum(np.sin(w * x), axis=1)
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


# === 粒子模型（从 v2 复用） ===

class LocalPerceptionParticleNetwork(nn.Module):
    """带局部感知的粒子网络（同 v2）。"""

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

        if connectivity == 'random':
            rand_adj = torch.rand(n_particles, n_particles, generator=rng)
            rand_adj = (rand_adj < random_edge_prob).float()
            rand_adj = rand_adj * (1 - torch.eye(n_particles))
            rand_adj = ((rand_adj + rand_adj.t()) > 0).float()
            self.register_buffer('random_adj', rand_adj)

    def _get_perception_weights(self) -> torch.Tensor:
        pos = self.positions
        anchors = self.input_anchors
        diff = pos.unsqueeze(1) - anchors.unsqueeze(0)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.perception_radius * 0.3
        weights = torch.softmax(-dist / temperature, dim=1)
        return weights

    def _get_adjacency(self) -> torch.Tensor:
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
        batch = x.shape[0]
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


# === MLP 基线 ===

class BaselineMLP(nn.Module):
    """标准 MLP，能看到全部输入。"""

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


# === 主函数 ===

def main():
    D_IN = 8
    N_PARTICLES = 24
    D_HIDDEN = 16
    RADIUS = 0.3
    N_EPOCHS = 800
    N_SEEDS = 5
    LR = 0.003
    PERCEPTION_RADIUS = 0.4

    # 计算粒子网络参数量以匹配 MLP
    torch.manual_seed(0)
    ref_model = LocalPerceptionParticleNetwork(
        N_PARTICLES, D_IN, 1, D_HIDDEN, RADIUS,
        learnable_pos=True, seed=0, perception_radius=PERCEPTION_RADIUS)
    particle_params = sum(p.numel() for p in ref_model.parameters())

    # MLP hidden size 选择：匹配参数量
    # 3 层 MLP: d_in*h + h + h*h + h + h*1 + 1 = 8h + h + h² + h + h + 1 = h² + 11h + 1
    # 解 h² + 11h + 1 ≈ particle_params
    # particle_params ≈ 1809
    # h ≈ 37 → h² + 11h + 1 = 1369 + 407 + 1 = 1777 (close enough)
    MLP_HIDDEN_SMALL = 37
    MLP_HIDDEN_LARGE = 53  # 约 2x 参数量

    # 验证参数量
    mlp_small = BaselineMLP(D_IN, 1, MLP_HIDDEN_SMALL)
    mlp_large = BaselineMLP(D_IN, 1, MLP_HIDDEN_LARGE)
    mlp_small_params = sum(p.numel() for p in mlp_small.parameters())
    mlp_large_params = sum(p.numel() for p in mlp_large.parameters())

    log_print("=" * 70)
    log_print("粒子 vs MLP 基线对比 (Step 46)")
    log_print("=" * 70)
    log_print(f"粒子参数量: {particle_params}")
    log_print(f"MLP-small 参数量: {mlp_small_params} (hidden={MLP_HIDDEN_SMALL})")
    log_print(f"MLP-large 参数量: {mlp_large_params} (hidden={MLP_HIDDEN_LARGE})")
    log_print(f"N_EPOCHS={N_EPOCHS}, N_SEEDS={N_SEEDS}")

    models_config = {
        'learnable-spatial': ('particle', {}),
        'fixed-spatial':     ('particle', {'learnable_pos': False}),
        'mlp-small':         ('mlp', {'hidden_size': MLP_HIDDEN_SMALL}),
        'mlp-large':         ('mlp', {'hidden_size': MLP_HIDDEN_LARGE}),
    }

    all_results = {name: [] for name in models_config}

    for seed in range(N_SEEDS):
        log_print(f"\n--- Seed {seed} ---")
        train_x, train_y, test_x, test_y = make_hard_regression_data(
            d_in=D_IN, seed=seed)

        for name, (model_type, kwargs) in models_config.items():
            torch.manual_seed(seed)

            if model_type == 'particle':
                learnable = kwargs.get('learnable_pos', True)
                model = LocalPerceptionParticleNetwork(
                    n_particles=N_PARTICLES, d_in=D_IN, d_out=1,
                    d_hidden=D_HIDDEN, radius=RADIUS, seed=seed,
                    learnable_pos=learnable,
                    perception_radius=PERCEPTION_RADIUS,
                )
            else:
                model = BaselineMLP(D_IN, 1, kwargs['hidden_size'])

            result = train_and_eval(
                model, train_x, train_y, test_x, test_y,
                n_epochs=N_EPOCHS, lr=LR,
            )
            all_results[name].append(result)
            log_print(f"  {name:20s}: MSE={result['final_test_mse']:.6f} "
                      f"(params={result['n_params']})")

    # === 汇总 ===
    log_print(f"\n{'=' * 70}")
    log_print("Summary (mean +/- std over seeds)")
    log_print(f"{'=' * 70}")

    summary = {}
    for name in models_config:
        mses = [r['final_test_mse'] for r in all_results[name]]
        params = all_results[name][0]['n_params']
        mean_mse = float(np.mean(mses))
        std_mse = float(np.std(mses))
        summary[name] = {'mean_mse': mean_mse, 'std_mse': std_mse,
                         'n_params': params,
                         'all_mse': [float(m) for m in mses]}
        log_print(f"  {name:20s}: MSE = {mean_mse:.6f} +/- {std_mse:.6f} "
                  f"(params={params})")

    # 关键对比
    log_print(f"\n--- Key Comparisons ---")
    ls = summary['learnable-spatial']['mean_mse']
    fs = summary['fixed-spatial']['mean_mse']
    ms = summary['mlp-small']['mean_mse']
    ml = summary['mlp-large']['mean_mse']

    log_print(f"  learnable-spatial vs mlp-small:  "
              f"particle={ls:.6f} vs mlp={ms:.6f} "
              f"({'particle wins' if ls < ms else 'mlp wins'})")
    log_print(f"  learnable-spatial vs mlp-large:  "
              f"particle={ls:.6f} vs mlp={ml:.6f} "
              f"({'particle wins' if ls < ml else 'mlp wins'})")
    log_print(f"  fixed-spatial vs mlp-small:      "
              f"particle={fs:.6f} vs mlp={ms:.6f} "
              f"({'particle wins' if fs < ms else 'mlp wins'})")

    # 判定
    log_print(f"\n--- Verdict ---")
    if ls < ms:
        log_print("BREAKTHROUGH: 受约束粒子方案超越同参数量无约束 MLP！")
        verdict = "breakthrough"
    elif ls < ms * 1.5:
        log_print("COMPETITIVE: 粒子方案接近 MLP 水平（< 1.5x），局部感知约束被有效补偿")
        verdict = "competitive"
    elif ls < ms * 3:
        log_print("PARTIAL: 粒子方案比 MLP 差但差距有限，空间自组织有部分价值")
        verdict = "partial"
    else:
        log_print("GAP: 粒子方案显著落后于 MLP，局部感知约束是主要负担")
        verdict = "gap"

    if ls < ml:
        log_print(f"  注意：粒子方案甚至优于 2x 参数量的 MLP！")

    # 保存 JSON
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_in': D_IN, 'd_hidden': D_HIDDEN,
            'radius': RADIUS, 'n_epochs': N_EPOCHS, 'n_seeds': N_SEEDS,
            'mlp_hidden_small': MLP_HIDDEN_SMALL,
            'mlp_hidden_large': MLP_HIDDEN_LARGE,
        },
        'summary': summary,
        'verdict': verdict,
    }
    with open('devlog/log/v6-particle-vs-mlp.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/v6-particle-vs-mlp.json")

    # === 画图 ===
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # (1) 学习曲线
        ax = axes[0]
        style = {
            'fixed-spatial':     ('#ff7f0e', '-.'),
            'learnable-spatial': ('#2ca02c', '-'),
            'mlp-small':         ('#1f77b4', '--'),
            'mlp-large':         ('#9467bd', ':'),
        }
        for name, (color, ls) in style.items():
            curves = [r['train_losses'] for r in all_results[name]]
            mean_curve = np.mean(curves, axis=0)
            ax.plot(mean_curve, label=name, color=color, linestyle=ls, alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Train MSE')
        ax.set_title('Learning Curves')
        ax.legend(fontsize=8)
        ax.set_yscale('log')

        # (2) 最终 MSE 柱状图
        ax = axes[1]
        names = list(models_config.keys())
        means = [summary[n]['mean_mse'] for n in names]
        stds = [summary[n]['std_mse'] for n in names]
        params_list = [summary[n]['n_params'] for n in names]
        colors = ['#2ca02c', '#ff7f0e', '#1f77b4', '#9467bd']
        bars = ax.bar(range(4), means, yerr=stds, color=colors, alpha=0.8,
                      capsize=5)
        ax.set_xticks(range(4))
        labels = [f'{n}\n({p} params)' for n, p in zip(names, params_list)]
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel('Test MSE')
        ax.set_title('Final Test MSE (lower = better)')
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{m:.4f}', ha='center', va='bottom', fontsize=8)

        fig.suptitle(f'Particle vs MLP Baseline (verdict: {verdict})',
                     fontsize=12, fontweight='bold')
        fig.tight_layout()
        fig.savefig('devlog/log/v6-particle-vs-mlp.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/v6-particle-vs-mlp.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
