"""Step 49: 粒子 N scaling 扫描

验证 Step 48 发现的贡献度长尾是否暗示 N=32 冗余。
同时建立 N vs 准确率的 scaling 关系。

配置：
- N = 8, 16, 32, 64
- 每个 N 调整 d_hidden 使总参数量 ~3200（与 MLP hidden=4 对齐）
- 同时跑 MLP-matched 和 MLP-reference 作为基线
- 500 epochs，足够看趋势
- 额外：固定参数量 ~3200，也测试不调整 d_hidden 的 N scaling（参数量随 N 变化）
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
LOG_PATH = 'devlog/log/step49-particle-scaling.log'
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


# === 粒子模型 ===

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


class BaselineMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# === 参数量计算 ===

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def find_d_hidden_for_target_params(n_particles: int, target_params: int,
                                     n_classes: int = 10,
                                     n_mp_rounds: int = 2) -> int:
    """二分搜索找到使参数量接近 target 的 d_hidden。

    参数构成：
    - positions: N * 2 (learnable)
    - particle_embed: N * d
    - dim_proj: d + d (weight + bias)
    - mp_layers: n_mp_rounds * (2d*d + d)
    - readout: d*d + d + d*C + C
    """
    for d in range(1, 200):
        total = (n_particles * 2  # positions
                 + n_particles * d  # particle_embed
                 + d + d  # dim_proj
                 + n_mp_rounds * (2 * d * d + d)  # mp_layers
                 + d * d + d  # readout layer 1
                 + d * n_classes + n_classes)  # readout layer 2
        if total >= target_params:
            return d
    return 200


# === 训练 ===

def train_and_eval(model, train_x, train_y, test_x, test_y,
                   n_epochs: int = 500, batch_size: int = 256,
                   lr: float = 0.001, eval_interval: int = 50,
                   clamp_positions: bool = False):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    acc_history = []
    t0 = time.time()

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

            if clamp_positions and isinstance(getattr(model, 'positions', None), nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        if (epoch + 1) % eval_interval == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                logits = model(test_x)
                pred = logits.argmax(dim=1)
                acc = (pred == test_y).float().mean().item()
            acc_history.append((epoch + 1, acc))
            elapsed = time.time() - t0
            log_print(f"    ep {epoch+1:4d}: loss={epoch_loss/n_batches:.4f}, "
                      f"acc={acc:.4f}, t={elapsed:.0f}s")

    total_time = time.time() - t0
    final_acc = acc_history[-1][1] if acc_history else 0.0
    return {
        'final_acc': final_acc,
        'n_params': count_params(model),
        'time_sec': total_time,
        'acc_history': acc_history,
    }


# === 主函数 ===

def main():
    SEED = 42
    N_EPOCHS = 500
    LR = 0.001
    RADIUS = 0.3
    PERCEPTION_RADIUS = 0.15
    TARGET_PARAMS = 3200  # MLP hidden=4 的参数量

    log_print("=" * 70)
    log_print("Step 49: 粒子 N scaling 扫描")
    log_print("=" * 70)

    train_x, train_y, test_x, test_y = load_mnist()

    # === 实验 A：固定参数量 ~3200，变 N ===
    log_print("\n" + "=" * 70)
    log_print("实验 A：固定参数量 ~3200，N = 8/16/32/64")
    log_print("=" * 70)

    n_values = [8, 16, 32, 64]
    results_a = {}

    for n in n_values:
        d = find_d_hidden_for_target_params(n, TARGET_PARAMS)
        torch.manual_seed(SEED)
        model = ParticleMNIST(n, d, 10, RADIUS, learnable_pos=True,
                              seed=SEED, perception_radius=PERCEPTION_RADIUS)
        n_params = count_params(model)
        log_print(f"\n--- N={n}, d_hidden={d}, params={n_params} ---")
        result = train_and_eval(model, train_x, train_y, test_x, test_y,
                                n_epochs=N_EPOCHS, clamp_positions=True)
        result['n_particles'] = n
        result['d_hidden'] = d
        results_a[f'particle_N{n}'] = result

    # === 实验 B：固定 d_hidden=21，变 N（参数量随 N 增长）===
    log_print("\n" + "=" * 70)
    log_print("实验 B：固定 d_hidden=21，N = 8/16/32/64（参数量变化）")
    log_print("=" * 70)

    D_FIXED = 21
    results_b = {}

    for n in n_values:
        torch.manual_seed(SEED)
        model = ParticleMNIST(n, D_FIXED, 10, RADIUS, learnable_pos=True,
                              seed=SEED, perception_radius=PERCEPTION_RADIUS)
        n_params = count_params(model)
        log_print(f"\n--- N={n}, d_hidden={D_FIXED}, params={n_params} ---")
        result = train_and_eval(model, train_x, train_y, test_x, test_y,
                                n_epochs=N_EPOCHS, clamp_positions=True)
        result['n_particles'] = n
        result['d_hidden'] = D_FIXED
        results_b[f'particle_N{n}_d{D_FIXED}'] = result

    # === MLP 基线 ===
    log_print("\n" + "=" * 70)
    log_print("MLP 基线")
    log_print("=" * 70)

    results_mlp = {}
    for h, label in [(4, 'mlp_h4'), (16, 'mlp_h16')]:
        torch.manual_seed(SEED)
        model = BaselineMLP(784, 10, h)
        n_params = count_params(model)
        log_print(f"\n--- MLP hidden={h}, params={n_params} ---")
        result = train_and_eval(model, train_x, train_y, test_x, test_y,
                                n_epochs=N_EPOCHS)
        result['hidden'] = h
        results_mlp[label] = result

    # === 汇总 ===
    log_print(f"\n{'='*70}")
    log_print("汇总")
    log_print(f"{'='*70}")

    log_print("\n实验 A（固定参数量 ~3200）:")
    log_print(f"  {'Config':25s} {'Params':>7s} {'Acc':>7s} {'Time':>7s}")
    for name, r in results_a.items():
        log_print(f"  {name:25s} {r['n_params']:7d} {r['final_acc']:7.4f} {r['time_sec']:6.0f}s")

    log_print("\n实验 B（固定 d=21，参数量随 N 变化）:")
    log_print(f"  {'Config':25s} {'Params':>7s} {'Acc':>7s} {'Time':>7s}")
    for name, r in results_b.items():
        log_print(f"  {name:25s} {r['n_params']:7d} {r['final_acc']:7.4f} {r['time_sec']:6.0f}s")

    log_print("\nMLP 基线:")
    log_print(f"  {'Config':25s} {'Params':>7s} {'Acc':>7s} {'Time':>7s}")
    for name, r in results_mlp.items():
        log_print(f"  {name:25s} {r['n_params']:7d} {r['final_acc']:7.4f} {r['time_sec']:6.0f}s")

    # 保存
    save_data = {
        'config': {
            'n_epochs': N_EPOCHS, 'seed': SEED, 'lr': LR,
            'radius': RADIUS, 'perception_radius': PERCEPTION_RADIUS,
            'target_params': TARGET_PARAMS,
        },
        'experiment_a': {k: {kk: vv for kk, vv in v.items()}
                         for k, v in results_a.items()},
        'experiment_b': {k: {kk: vv for kk, vv in v.items()}
                         for k, v in results_b.items()},
        'mlp_baselines': {k: {kk: vv for kk, vv in v.items()}
                          for k, v in results_mlp.items()},
    }
    json_path = 'devlog/log/step49-particle-scaling.json'
    with open(json_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> {json_path}")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 图 1：实验 A — 固定参数量，N vs acc
        ax = axes[0]
        ns = [r['n_particles'] for r in results_a.values()]
        accs = [r['final_acc'] for r in results_a.values()]
        ax.plot(ns, accs, 'o-', color='#2ca02c', linewidth=2, markersize=8,
                label='Particle (fixed params)')
        ax.axhline(y=results_mlp['mlp_h4']['final_acc'], color='#1f77b4',
                    linestyle='--', label=f"MLP h=4 ({results_mlp['mlp_h4']['n_params']}p)")
        ax.axhline(y=results_mlp['mlp_h16']['final_acc'], color='#9467bd',
                    linestyle=':', label=f"MLP h=16 ({results_mlp['mlp_h16']['n_params']}p)")
        ax.set_xlabel('N (particles)')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('Exp A: Fixed ~3200 params, vary N')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(ns)

        # 图 2：实验 B — 固定 d=21，N vs acc（参数量不同）
        ax = axes[1]
        ns_b = [r['n_particles'] for r in results_b.values()]
        accs_b = [r['final_acc'] for r in results_b.values()]
        params_b = [r['n_params'] for r in results_b.values()]
        ax.plot(ns_b, accs_b, 's-', color='#ff7f0e', linewidth=2, markersize=8,
                label='Particle (d=21, params vary)')
        for i, (n, a, p) in enumerate(zip(ns_b, accs_b, params_b)):
            ax.annotate(f'{p}p', (n, a), textcoords='offset points',
                        xytext=(0, 10), fontsize=8, ha='center')
        ax.axhline(y=results_mlp['mlp_h4']['final_acc'], color='#1f77b4',
                    linestyle='--', label=f"MLP h=4 ({results_mlp['mlp_h4']['n_params']}p)")
        ax.axhline(y=results_mlp['mlp_h16']['final_acc'], color='#9467bd',
                    linestyle=':', label=f"MLP h=16 ({results_mlp['mlp_h16']['n_params']}p)")
        ax.set_xlabel('N (particles)')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('Exp B: Fixed d=21, vary N (params vary)')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_xticks(ns_b)

        # 图 3：收敛曲线对比（实验 A 所有配置）
        ax = axes[2]
        colors = ['#e41a1c', '#ff7f00', '#2ca02c', '#377eb8']
        for (name, r), color in zip(results_a.items(), colors):
            hist = r['acc_history']
            epochs = [h[0] for h in hist]
            accs = [h[1] for h in hist]
            n = r['n_particles']
            d = r['d_hidden']
            ax.plot(epochs, accs, color=color, linewidth=1.5,
                    label=f'N={n},d={d} ({r["n_params"]}p)')
        ax.axhline(y=results_mlp['mlp_h4']['final_acc'], color='gray',
                    linestyle='--', alpha=0.5, label='MLP h=4')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('Convergence (Exp A)')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig('devlog/log/step49-particle-scaling.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/step49-particle-scaling.png")
    except ImportError:
        log_print("matplotlib unavailable")

    log_print(f"\n{'='*70}")
    log_print("Step 49 complete")
    log_print(f"{'='*70}")
    log_print(f"\nFiles:")
    log_print(f"  Log: {LOG_PATH}")
    log_print(f"  Data: {json_path}")
    log_print(f"  Plot: devlog/log/step49-particle-scaling.png")


if __name__ == '__main__':
    main()
