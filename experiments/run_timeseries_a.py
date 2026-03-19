"""Step 56A: ECG5000 原始波形分类 — 粒子 1D-line vs grid vs MLP

140 时间步心电图，2 类（正常/异常）。测试粒子能否利用 1D 时间局部性。
1D-line anchor (d_space=1) 按时间顺序排列，是最自然的时序 anchor。

输出：
- devlog/log/step56a-ecg-classification.log
- devlog/log/step56a-ecg-classification.json
- devlog/log/step56a-ecg-curves.png
"""
import sys
import os
import json
import time
import math
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step56a-ecg-classification.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


# === 模型 ===

def make_grid_anchors(d_in: int, d_space: int = 2) -> torch.Tensor:
    """网格 anchor — 支持 d_space=1（1D 线性排列）。"""
    if d_space == 1:
        return torch.linspace(0, 1, d_in).unsqueeze(1)  # (d_in, 1)
    elif d_space == 2:
        n_side = int(math.ceil(math.sqrt(d_in)))
        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, n_side),
            torch.linspace(0, 1, n_side), indexing='ij')
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]
    else:
        rng = torch.Generator().manual_seed(12345)
        return torch.rand(d_in, d_space, generator=rng)


class ParticleClassifier(nn.Module):
    """通用粒子分类器 — 支持任意维度 anchor 空间。"""

    def __init__(self, d_in: int, n_classes: int, n_particles: int,
                 d_hidden: int, radius: float, perception_radius: float,
                 d_space: int = 2,
                 learnable_pos: bool = True, n_mp_rounds: int = 2,
                 seed: int = 42,
                 custom_anchors: torch.Tensor | None = None,
                 learnable_anchors: bool = False):
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.perception_radius = perception_radius
        self.n_mp_rounds = n_mp_rounds

        rng = torch.Generator().manual_seed(seed)
        init_pos = torch.rand(n_particles, d_space, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        if custom_anchors is not None:
            anchors = custom_anchors.clone()
        else:
            anchors = make_grid_anchors(d_in, d_space)
        if learnable_anchors:
            self.input_anchors = nn.Parameter(anchors)
        else:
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
        diff = self.positions.unsqueeze(1) - self.input_anchors.unsqueeze(0)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.perception_radius * 0.3
        return torch.softmax(-dist / temperature, dim=1)

    def _get_adjacency(self) -> torch.Tensor:
        diff = self.positions.unsqueeze(0) - self.positions.unsqueeze(1)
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
        return self.readout(h.mean(dim=1))


class BaselineMLP1Layer(nn.Module):
    def __init__(self, d_in: int, hidden_size: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def find_mlp_hidden_1layer(d_in: int, n_classes: int, target_params: int) -> int:
    return max(1, (target_params - n_classes) // (d_in + 1 + n_classes))


def train_and_eval(model, train_x, train_y, test_x, test_y,
                   n_epochs=10000, batch_size=256, lr=0.001,
                   clamp_positions=False, log_prefix=""):
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    n_params = count_params(model)
    acc_history = []
    best_acc = 0.0

    t0 = time.time()
    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()
            logits = model(train_x[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            loss.backward()
            optimizer.step()
            if clamp_positions:
                with torch.no_grad():
                    if isinstance(getattr(model, 'positions', None), nn.Parameter):
                        model.positions.clamp_(0, 1)
                    if isinstance(getattr(model, 'input_anchors', None), nn.Parameter):
                        model.input_anchors.clamp_(0, 1)
            epoch_loss += loss.item()
            n_batches += 1

        do_eval = (epoch == 0 or
                   (epoch + 1) <= 100 and (epoch + 1) % 10 == 0 or
                   (epoch + 1) > 100 and (epoch + 1) % 100 == 0)
        if do_eval:
            model.eval()
            with torch.no_grad():
                pred = model(test_x).argmax(dim=1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 1000 == 0 or epoch == 0:
                log_print(f"  {log_prefix} ep={epoch+1:5d}: "
                          f"loss={epoch_loss/n_batches:.4f}, acc={acc:.4f}, best={best_acc:.4f}")

    # 训练集精度（过拟合检查）
    model.eval()
    with torch.no_grad():
        train_pred = model(train_x).argmax(dim=1)
        train_acc = (train_pred == train_y).float().mean().item()

    return {
        'final_acc': acc,
        'best_acc': best_acc,
        'train_acc': train_acc,
        'n_params': n_params,
        'time_sec': time.time() - t0,
        'acc_history': acc_history,
    }


# === 数据加载 ===

def load_ecg5000():
    """ECG5000: 4998 samples, 140 时间步, 2 类 (正常/异常)。

    Google Storage 版本：最后一列是标签(0/1)。
    使用 80/20 划分。
    """
    data = np.loadtxt('data/ecg5000/ecg.csv', delimiter=',')
    labels = data[:, -1].astype(int)
    features = data[:, :-1]

    all_x = torch.tensor(features, dtype=torch.float32)
    all_y = torch.tensor(labels, dtype=torch.long)

    # z-score 标准化
    mean = all_x.mean(0)
    std = all_x.std(0).clamp(min=1e-8)
    all_x = (all_x - mean) / std

    # 80/20 划分
    rng = np.random.RandomState(42)
    n = len(all_x)
    indices = rng.permutation(n)
    split = int(0.8 * n)
    train_idx = torch.tensor(indices[:split])
    test_idx = torch.tensor(indices[split:])

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx]


# === 主实验 ===

def main():
    log_print("=" * 60)
    log_print("Step 56A: ECG5000 波形分类 — 粒子 1D-line vs grid vs MLP")
    log_print("=" * 60)

    # 1. 加载数据
    log_print("\n--- 加载 ECG5000 ---")
    train_x, train_y, test_x, test_y = load_ecg5000()
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = train_x.shape[1]  # 140
    n_classes = 2
    log_print(f"数据: train={train_x.shape}, test={test_x.shape}")
    for c in range(n_classes):
        log_print(f"  类 {c}: train={int((train_y==c).sum())}, test={int((test_y==c).sum())}")

    # 2. KNN 基线
    log_print("\n--- KNN 基线 ---")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    knn_acc = knn.score(test_x.cpu().numpy(), test_y.cpu().numpy())
    log_print(f"KNN(k=5) 精度: {knn_acc:.4f}")

    # 3. 配置
    N_PARTICLES, D_HIDDEN = 32, 16
    N_EPOCHS, LR, BATCH_SIZE, SEED = 10000, 0.001, 256, 42

    results = {}

    # 4. 粒子 1D-line (d_space=1)
    log_print(f"\n{'='*50}")
    log_print("粒子 1D-line (d_space=1)")
    log_print(f"{'='*50}")
    anchors_1d = make_grid_anchors(d_in, d_space=1)
    torch.manual_seed(SEED)
    model_1d = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=1, seed=SEED, custom_anchors=anchors_1d
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model_1d)}")
    results['particle-1d-line'] = train_and_eval(
        model_1d, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="1d-line")

    # 5. 粒子 grid (d_space=2)
    log_print(f"\n{'='*50}")
    log_print("粒子 grid (d_space=2)")
    log_print(f"{'='*50}")
    anchors_2d = make_grid_anchors(d_in, d_space=2)
    torch.manual_seed(SEED)
    model_grid = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=2, seed=SEED, custom_anchors=anchors_2d
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model_grid)}")
    results['particle-grid'] = train_and_eval(
        model_grid, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="grid")

    # 6. MLP 基线
    log_print(f"\n{'='*50}")
    log_print("MLP 基线")
    log_print(f"{'='*50}")
    target_params = results['particle-1d-line']['n_params']
    h = find_mlp_hidden_1layer(d_in, n_classes, target_params)
    torch.manual_seed(SEED)
    model_mlp = BaselineMLP1Layer(d_in, h, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model_mlp)} (h={h})")
    results['mlp'] = train_and_eval(
        model_mlp, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp")

    # 7. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'模型':<25} {'参数量':>8} {'测试精度':>10} {'最佳精度':>10} {'训练精度':>10} {'时间(s)':>10}")
    log_print("-" * 75)
    log_print(f"{'KNN(k=5)':<25} {'—':>8} {knn_acc:>10.4f} {'—':>10} {'—':>10} {'—':>10}")
    for name, r in results.items():
        gap = r['train_acc'] - r['best_acc']
        log_print(f"{name:<25} {r['n_params']:>8} {r['final_acc']:>10.4f} "
                  f"{r['best_acc']:>10.4f} {r['train_acc']:>10.4f} {r['time_sec']:>10.1f}")
    log_print(f"\n过拟合 gap:")
    for name, r in results.items():
        gap = r['train_acc'] - r['best_acc']
        log_print(f"  {name}: train={r['train_acc']:.4f} - test_best={r['best_acc']:.4f} = gap {gap:.4f}")

    # 核心比较
    line_acc = results['particle-1d-line']['best_acc']
    grid_acc = results['particle-grid']['best_acc']
    mlp_acc = results['mlp']['best_acc']
    log_print(f"\n核心比较:")
    log_print(f"  1D-line vs grid: {(line_acc-grid_acc)*100:+.1f}%")
    log_print(f"  1D-line vs MLP:  {(line_acc-mlp_acc)*100:+.1f}%")
    if line_acc > grid_acc + 0.02:
        log_print(f"  → 1D 时间局部性假设成立（1D-line 显著优于 grid）")
    elif abs(line_acc - grid_acc) <= 0.02:
        log_print(f"  → 1D-line ≈ grid（差异不显著）")
    else:
        log_print(f"  → 1D-line 不如 grid（时间局部性假设不成立或 d_space=1 有局限）")

    # 8. 粒子位置可视化（1D-line 模型）
    log_print(f"\n--- 粒子位置分布 ---")
    positions_1d = model_1d.positions.detach().cpu().numpy().flatten()
    log_print(f"  粒子位置 (排序): {np.sort(positions_1d)[:8].round(3)}...")

    # 可视化：粒子位置 vs ECG 波形模板
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[2, 1])

    # 上图：ECG 波形 + 粒子位置
    ax = axes[0]
    # 画平均波形
    for c in range(n_classes):
        mask = train_y.cpu() == c
        mean_wave = train_x.cpu()[mask].mean(0).numpy()
        t = np.linspace(0, 1, len(mean_wave))
        ax.plot(t, mean_wave, label=f'Class {c} mean', alpha=0.7)
    # 画粒子位置
    for p in positions_1d:
        ax.axvline(x=p, color='red', alpha=0.3, linewidth=1)
    ax.scatter(positions_1d, np.zeros_like(positions_1d), color='red',
               s=50, zorder=5, label=f'Particles ({len(positions_1d)})')
    ax.set_xlabel('Time (normalized)')
    ax.set_ylabel('Amplitude')
    ax.set_title('ECG5000: Particle Positions (1D-line) vs Mean Waveforms')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # 下图：学习曲线
    ax = axes[1]
    colors_map = {'particle-1d-line': '#1f77b4', 'particle-grid': '#d62728', 'mlp': '#ff7f0e'}
    for name, r in results.items():
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            ax.plot(epochs, accs, label=f"{name} ({r['n_params']}p, best={r['best_acc']:.3f})",
                    color=colors_map.get(name, '#333'), alpha=0.8)
    ax.axhline(y=knn_acc, color='gray', linestyle=':', label=f'KNN={knn_acc:.3f}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('devlog/log/step56a-ecg-curves.png', dpi=150)
    log_print(f"\n曲线 → devlog/log/step56a-ecg-curves.png")

    # 9. JSON
    save_data = {
        'knn_acc': knn_acc,
        'config': {
            'd_in': d_in, 'n_classes': n_classes,
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'n_epochs': N_EPOCHS, 'lr': LR,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step56a-ecg-classification.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"JSON → devlog/log/step56a-ecg-classification.json")

    log_print(f"\n{'='*60}")
    log_print("Step 56A 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
