"""Step 50: 收敛与稳定性诊断

两个实验：
A) 多 seed 对比：5 个 seed，记录最终准确率 + 位置分布，诊断失败 seed
B) 位置 vs 权重收敛动力学：记录每 epoch 的位置变化速率和 loss 变化，看谁先稳定

N=32, d=21, 500 epochs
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
LOG_PATH = 'devlog/log/step50-stability.log'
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


# === 训练（记录详细动力学）===

def train_with_dynamics(model, train_x, train_y, test_x, test_y,
                        n_epochs: int = 500, batch_size: int = 256,
                        lr: float = 0.001, eval_interval: int = 10):
    """训练并记录位置变化速率、loss、acc 等动力学信息。"""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)

    dynamics = {
        'epoch': [],
        'loss': [],
        'acc': [],
        'pos_drift_rate': [],  # 每 epoch 位置移动量
        'pos_mean_pairwise_dist': [],  # 粒子间平均距离
        'pos_min_pairwise_dist': [],  # 最近粒子对距离
        'weight_grad_norm': [],  # 权重梯度范数
        'pos_grad_norm': [],  # 位置梯度范数
    }

    prev_pos = model.positions.detach().cpu().clone()
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0
        epoch_weight_grad = 0.0
        epoch_pos_grad = 0.0

        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            bx, by = train_x[idx], train_y[idx]

            optimizer.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
            loss.backward()

            # 记录梯度范数
            weight_grad = 0.0
            pos_grad = 0.0
            for name, p in model.named_parameters():
                if p.grad is not None:
                    if name == 'positions':
                        pos_grad += p.grad.norm().item()
                    else:
                        weight_grad += p.grad.norm().item()
            epoch_weight_grad += weight_grad
            epoch_pos_grad += pos_grad

            optimizer.step()

            if isinstance(model.positions, nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        # 位置动力学
        curr_pos = model.positions.detach().cpu()
        drift = (curr_pos - prev_pos).norm(dim=1).mean().item()
        prev_pos = curr_pos.clone()

        # 粒子间距离
        pos_np = curr_pos.numpy()
        n = pos_np.shape[0]
        dists = []
        for i in range(n):
            for j in range(i + 1, n):
                dists.append(np.linalg.norm(pos_np[i] - pos_np[j]))
        dists = np.array(dists)

        dynamics['epoch'].append(epoch + 1)
        dynamics['loss'].append(epoch_loss / n_batches)
        dynamics['pos_drift_rate'].append(drift)
        dynamics['pos_mean_pairwise_dist'].append(dists.mean())
        dynamics['pos_min_pairwise_dist'].append(dists.min())
        dynamics['weight_grad_norm'].append(epoch_weight_grad / n_batches)
        dynamics['pos_grad_norm'].append(epoch_pos_grad / n_batches)

        # 测试
        if (epoch + 1) % eval_interval == 0 or epoch == 0:
            model.eval()
            with torch.no_grad():
                logits = model(test_x)
                pred = logits.argmax(dim=1)
                acc = (pred == test_y).float().mean().item()
            dynamics['acc'].append(acc)
            elapsed = time.time() - t0
            log_print(f"    ep {epoch+1:4d}: loss={epoch_loss/n_batches:.4f}, "
                      f"acc={acc:.4f}, drift={drift:.5f}, t={elapsed:.0f}s")
        else:
            dynamics['acc'].append(None)

    total_time = time.time() - t0
    final_pos = model.positions.detach().cpu().numpy()
    # 取最后一个非 None 的 acc
    final_acc = [a for a in dynamics['acc'] if a is not None][-1]
    return dynamics, final_pos, final_acc, total_time


# === 主函数 ===

def main():
    N_PARTICLES = 32
    D_HIDDEN = 21
    RADIUS = 0.3
    PERCEPTION_RADIUS = 0.15
    N_EPOCHS = 500
    LR = 0.001
    SEEDS = [42, 123, 456, 789, 1024]

    log_print("=" * 70)
    log_print("Step 50: 收敛与稳定性诊断")
    log_print("=" * 70)
    log_print(f"N={N_PARTICLES}, d={D_HIDDEN}, r_p={PERCEPTION_RADIUS}, "
              f"r_c={RADIUS}, epochs={N_EPOCHS}")
    log_print(f"Seeds: {SEEDS}")

    train_x, train_y, test_x, test_y = load_mnist()

    all_results = {}

    for seed in SEEDS:
        log_print(f"\n{'='*50}")
        log_print(f"Seed {seed}")
        log_print(f"{'='*50}")

        torch.manual_seed(seed)
        model = ParticleMNIST(N_PARTICLES, D_HIDDEN, 10, RADIUS,
                              learnable_pos=True, seed=seed,
                              perception_radius=PERCEPTION_RADIUS)

        # 记录初始位置
        init_pos = model.positions.detach().cpu().numpy().copy()

        dynamics, final_pos, final_acc, train_time = train_with_dynamics(
            model, train_x, train_y, test_x, test_y,
            n_epochs=N_EPOCHS, eval_interval=50)

        # 初始→最终的总漂移
        total_drift = np.linalg.norm(final_pos - init_pos, axis=1)

        # 粒子重叠检测：距离 < 0.05 的粒子对
        n = final_pos.shape[0]
        overlaps = 0
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(final_pos[i] - final_pos[j]) < 0.05:
                    overlaps += 1

        # 覆盖均匀度：把 [0,1]² 分成 4x4 网格，统计每格粒子数
        grid = np.zeros((4, 4), dtype=int)
        for p in final_pos:
            gx = min(int(p[0] * 4), 3)
            gy = min(int(p[1] * 4), 3)
            grid[gy, gx] += 1
        coverage_std = grid.std()
        coverage_min = grid.min()

        log_print(f"\nSeed {seed} summary:")
        log_print(f"  final_acc: {final_acc:.4f}")
        log_print(f"  train_time: {train_time:.0f}s")
        log_print(f"  total_drift: mean={total_drift.mean():.4f}, "
                  f"max={total_drift.max():.4f}")
        log_print(f"  overlapping pairs (<0.05): {overlaps}")
        log_print(f"  coverage grid std: {coverage_std:.2f}, min: {coverage_min}")

        all_results[seed] = {
            'final_acc': final_acc,
            'train_time': train_time,
            'init_pos': init_pos.tolist(),
            'final_pos': final_pos.tolist(),
            'total_drift_mean': float(total_drift.mean()),
            'total_drift_max': float(total_drift.max()),
            'overlapping_pairs': overlaps,
            'coverage_std': float(coverage_std),
            'coverage_min': int(coverage_min),
            'dynamics': {
                'epoch': dynamics['epoch'],
                'loss': dynamics['loss'],
                'acc': [a for a in dynamics['acc'] if a is not None],
                'acc_epochs': [e for e, a in zip(dynamics['epoch'], dynamics['acc'])
                               if a is not None],
                'pos_drift_rate': dynamics['pos_drift_rate'],
                'pos_mean_pairwise_dist': dynamics['pos_mean_pairwise_dist'],
                'pos_min_pairwise_dist': dynamics['pos_min_pairwise_dist'],
                'weight_grad_norm': dynamics['weight_grad_norm'],
                'pos_grad_norm': dynamics['pos_grad_norm'],
            },
        }

    # === 汇总 ===
    log_print(f"\n{'='*70}")
    log_print("汇总")
    log_print(f"{'='*70}")
    log_print(f"  {'Seed':>6s} {'Acc':>7s} {'Drift':>7s} {'Overlap':>8s} "
              f"{'CovStd':>7s} {'CovMin':>7s}")
    accs = []
    for seed, r in all_results.items():
        log_print(f"  {seed:6d} {r['final_acc']:7.4f} {r['total_drift_mean']:7.4f} "
                  f"{r['overlapping_pairs']:8d} {r['coverage_std']:7.2f} "
                  f"{r['coverage_min']:7d}")
        accs.append(r['final_acc'])

    accs = np.array(accs)
    log_print(f"\nAcc: mean={accs.mean():.4f}, std={accs.std():.4f}, "
              f"min={accs.min():.4f}, max={accs.max():.4f}")

    failed = [s for s, r in all_results.items() if r['final_acc'] < 0.85]
    if failed:
        log_print(f"Failed seeds (<85%): {failed}")
    else:
        log_print("No failed seeds (<85%)")

    # 保存（numpy/torch 类型转 Python 原生类型）
    def to_native(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating, torch.Tensor)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_native(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [to_native(v) for v in obj]
        return obj

    json_path = 'devlog/log/step50-stability.json'
    with open(json_path, 'w') as f:
        json.dump(to_native({str(k): v for k, v in all_results.items()}), f, indent=2)
    log_print(f"\nData -> {json_path}")

    # === 可视化 ===
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 图1：所有 seed 的位置分布对比（初始 vs 最终）
        fig, axes = plt.subplots(2, 5, figsize=(20, 8))
        for i, (seed, r) in enumerate(all_results.items()):
            init_p = np.array(r['init_pos'])
            final_p = np.array(r['final_pos'])
            # 上排：初始
            ax = axes[0, i]
            ax.scatter(init_p[:, 0], init_p[:, 1], c='blue', s=30, alpha=0.6)
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.set_aspect('equal')
            ax.set_title(f'Seed {seed} init')
            ax.grid(True, alpha=0.2)
            # 下排：最终
            ax = axes[1, i]
            ax.scatter(final_p[:, 0], final_p[:, 1], c='green', s=30, alpha=0.6)
            ax.set_xlim(-0.05, 1.05)
            ax.set_ylim(-0.05, 1.05)
            ax.set_aspect('equal')
            ax.set_title(f'Seed {seed} final (acc={r["final_acc"]:.3f})')
            ax.grid(True, alpha=0.2)
        fig.suptitle('Initial vs Final Positions (all seeds)', fontsize=14)
        fig.tight_layout()
        fig.savefig('devlog/log/step50_1_positions.png', dpi=150, bbox_inches='tight')
        log_print(f"Plot -> devlog/log/step50_1_positions.png")
        plt.close(fig)

        # 图2：收敛曲线对比
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 2a: accuracy
        ax = axes[0]
        for seed, r in all_results.items():
            d = r['dynamics']
            ax.plot(d['acc_epochs'], d['acc'], label=f's={seed} ({r["final_acc"]:.3f})')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('Accuracy convergence')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2b: loss
        ax = axes[1]
        for seed, r in all_results.items():
            d = r['dynamics']
            ax.plot(d['epoch'], d['loss'], label=f's={seed}', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title('Loss convergence')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 2c: position drift rate
        ax = axes[2]
        for seed, r in all_results.items():
            d = r['dynamics']
            # 平滑一下
            window = 10
            drift = np.array(d['pos_drift_rate'])
            if len(drift) > window:
                smooth = np.convolve(drift, np.ones(window)/window, mode='valid')
                ax.plot(range(window, len(drift)+1), smooth,
                        label=f's={seed}', alpha=0.7)
            else:
                ax.plot(d['epoch'], drift, label=f's={seed}', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Position drift rate (per epoch)')
        ax.set_title('Position drift rate')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        fig.tight_layout()
        fig.savefig('devlog/log/step50_2_convergence.png', dpi=150, bbox_inches='tight')
        log_print(f"Plot -> devlog/log/step50_2_convergence.png")
        plt.close(fig)

        # 图3：动力学分析（用 seed=42 做详细分析）
        ref_seed = SEEDS[0]
        d = all_results[ref_seed]['dynamics']
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))

        # 3a: 位置梯度 vs 权重梯度
        ax = axes[0, 0]
        ax.plot(d['epoch'], d['pos_grad_norm'], label='Position grad', alpha=0.7)
        ax.plot(d['epoch'], d['weight_grad_norm'], label='Weight grad', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Gradient norm')
        ax.set_title(f'Gradient norms (seed={ref_seed})')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')

        # 3b: 粒子间最小距离
        ax = axes[0, 1]
        for seed, r in all_results.items():
            dd = r['dynamics']
            ax.plot(dd['epoch'], dd['pos_min_pairwise_dist'],
                    label=f's={seed}', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Min pairwise distance')
        ax.set_title('Closest particle pair distance')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 3c: 粒子间平均距离
        ax = axes[1, 0]
        for seed, r in all_results.items():
            dd = r['dynamics']
            ax.plot(dd['epoch'], dd['pos_mean_pairwise_dist'],
                    label=f's={seed}', alpha=0.7)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Mean pairwise distance')
        ax.set_title('Average particle separation')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        # 3d: drift rate vs loss
        ax = axes[1, 1]
        drift = np.array(d['pos_drift_rate'])
        loss = np.array(d['loss'])
        ax.scatter(drift, loss, c=d['epoch'], cmap='viridis', s=5, alpha=0.5)
        ax.set_xlabel('Position drift rate')
        ax.set_ylabel('Loss')
        ax.set_title(f'Drift rate vs Loss (seed={ref_seed}, color=epoch)')
        ax.grid(True, alpha=0.3)
        cbar = plt.colorbar(ax.collections[0], ax=ax)
        cbar.set_label('Epoch')

        fig.tight_layout()
        fig.savefig('devlog/log/step50_3_dynamics.png', dpi=150, bbox_inches='tight')
        log_print(f"Plot -> devlog/log/step50_3_dynamics.png")
        plt.close(fig)

    except ImportError:
        log_print("matplotlib unavailable")

    log_print(f"\n{'='*70}")
    log_print("Step 50 complete")
    log_print(f"{'='*70}")
    log_print(f"\nFiles:")
    log_print(f"  Log: {LOG_PATH}")
    log_print(f"  Data: {json_path}")
    log_print(f"  Plot 1: devlog/log/step50_1_positions.png")
    log_print(f"  Plot 2: devlog/log/step50_2_convergence.png")
    log_print(f"  Plot 3: devlog/log/step50_3_dynamics.png")


if __name__ == '__main__':
    main()
