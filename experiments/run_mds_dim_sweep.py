"""Step 54: MDS anchor 维度扫描 + MNIST 验证

Part 1: HAR 上测试 anchor 空间维度 2D/4D/8D/16D（固定 MDS）
  — Step 53 显示 2D 有害(-9.3%)，更高维可能改善
  — 找到最佳维度后测试 D+A（可学习）

Part 2: MNIST 上测试 MDS 是否自动恢复像素网格
  — 如果 MDS ≈ 像素网格，则验证方法的一致性

1000 epochs
"""
import sys
import os
import json
import logging
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/step54-dim-sweep.log'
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


# === MDS 嵌入 ===

def compute_mds_anchors(X_train: torch.Tensor, d_space: int = 2) -> torch.Tensor:
    """从训练数据的特征相关性计算 MDS 嵌入位置。"""
    X = X_train.cpu().float()
    n, d = X.shape

    X_centered = X - X.mean(0)
    std = X.std(0).clamp(min=1e-8)
    X_normed = X_centered / std
    corr = (X_normed.T @ X_normed) / (n - 1)
    corr = corr.clamp(-1, 1)

    dist = 1.0 - corr.abs()
    D_sq = dist ** 2

    H = torch.eye(d) - torch.ones(d, d) / d
    B = -0.5 * H @ D_sq @ H

    eigenvalues, eigenvectors = torch.linalg.eigh(B)
    idx = torch.argsort(eigenvalues, descending=True)[:d_space]
    top_vals = eigenvalues[idx].clamp(min=0)
    top_vecs = eigenvectors[:, idx]

    positions = top_vecs * torch.sqrt(top_vals).unsqueeze(0)

    # 归一化到 [0, 1] 每个维度
    pos_min = positions.min(dim=0).values
    pos_max = positions.max(dim=0).values
    positions = (positions - pos_min) / (pos_max - pos_min + 1e-8)

    return positions


# === 数据加载 ===

def load_har_data() -> tuple:
    """UCI HAR: 7352+2947 samples, 561 features, 6 classes"""
    import zipfile
    data_dir = 'data/har'
    base = os.path.join(data_dir, 'UCI HAR Dataset')
    if not os.path.exists(base):
        inner_zip = os.path.join(data_dir, 'UCI HAR Dataset.zip')
        if os.path.exists(inner_zip):
            with zipfile.ZipFile(inner_zip, 'r') as z:
                z.extractall(data_dir)

    train_x = np.loadtxt(os.path.join(base, 'train', 'X_train.txt'))
    train_y = np.loadtxt(os.path.join(base, 'train', 'y_train.txt')).astype(int) - 1
    test_x = np.loadtxt(os.path.join(base, 'test', 'X_test.txt'))
    test_y = np.loadtxt(os.path.join(base, 'test', 'y_test.txt')).astype(int) - 1

    return (torch.tensor(train_x, dtype=torch.float32).to(DEVICE),
            torch.tensor(train_y, dtype=torch.long).to(DEVICE),
            torch.tensor(test_x, dtype=torch.float32).to(DEVICE),
            torch.tensor(test_y, dtype=torch.long).to(DEVICE))


def load_mnist_data() -> tuple:
    """MNIST: 60K+10K samples, 784 features, 10 classes"""
    from torchvision import datasets
    train_set = datasets.MNIST('data', train=True, download=True)
    test_set = datasets.MNIST('data', train=False, download=True)
    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)
    return train_x, train_y, test_x, test_y


# === 模型 ===

def make_grid_anchors(d_in: int, d_space: int = 2) -> torch.Tensor:
    """网格 anchor — d_space 维超立方体上均匀分布。"""
    if d_space == 2:
        n_side = int(math.ceil(math.sqrt(d_in)))
        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, n_side),
            torch.linspace(0, 1, n_side), indexing='ij')
        return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]
    else:
        # 高维：用 Halton 序列式均匀分布
        # 简化：每个维度独立均匀随机（固定种子保证可复现）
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

        # 粒子位置 — d_space 维
        init_pos = torch.rand(n_particles, d_space, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        # 输入锚点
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


# === 训练 ===

def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def train_and_eval(model: nn.Module, train_x: torch.Tensor,
                   train_y: torch.Tensor, test_x: torch.Tensor,
                   test_y: torch.Tensor, n_epochs: int = 1000,
                   batch_size: int = 256, lr: float = 0.001,
                   clamp_positions: bool = False,
                   log_prefix: str = "") -> dict:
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
            bx, by = train_x[idx], train_y[idx]
            optimizer.zero_grad()
            logits = model(bx)
            loss = F.cross_entropy(logits, by)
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
                logits = model(test_x)
                pred = logits.argmax(dim=1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            elapsed = time.time() - t0
            log_print(f"  {log_prefix} epoch {epoch+1:4d}: "
                      f"loss={epoch_loss/n_batches:.4f}, acc={acc:.4f}, time={elapsed:.0f}s")

    total_time = time.time() - t0
    return {
        'final_acc': acc,
        'best_acc': best_acc,
        'n_params': n_params,
        'time_sec': total_time,
        'acc_history': acc_history,
    }


# === Part 1: HAR anchor 维度扫描 ===

def run_har_dim_sweep():
    log_print(f"\n{'='*70}")
    log_print("Part 1: HAR anchor 维度扫描 (d_space = 2, 4, 8, 16)")
    log_print(f"{'='*70}")

    train_x, train_y, test_x, test_y = load_har_data()
    d_in, n_classes = 561, 6
    seed = 42
    n_epochs = 1000
    base_cfg = {'n_particles': 32, 'd_hidden': 16, 'radius': 0.3,
                'perception_radius': 0.15}

    results = {}

    # Grid baseline (2D)
    log_print(f"\n--- particle-grid-2d ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **base_cfg, d_space=2, seed=seed)
    log_print(f"  params: {count_params(model)}")
    results['grid-2d'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, clamp_positions=True, log_prefix="grid-2d")

    # MDS fixed at different dimensions
    for d_space in [2, 4, 8, 16]:
        name = f"mds-{d_space}d"
        log_print(f"\n--- particle-{name} (fixed) ---")
        anchors = compute_mds_anchors(train_x, d_space=d_space)
        log_print(f"  MDS anchors: {anchors.shape}")
        torch.manual_seed(seed)
        model = ParticleClassifier(d_in, n_classes, **base_cfg, d_space=d_space,
                                   seed=seed, custom_anchors=anchors)
        log_print(f"  params: {count_params(model)}")
        results[name] = train_and_eval(
            model, train_x, train_y, test_x, test_y,
            n_epochs=n_epochs, clamp_positions=True, log_prefix=name)

    # 找到最佳固定 MDS 维度
    best_dim = max([2, 4, 8, 16],
                   key=lambda d: results[f'mds-{d}d']['best_acc'])
    log_print(f"\n最佳固定 MDS 维度: {best_dim}D "
              f"(best_acc={results[f'mds-{best_dim}d']['best_acc']:.4f})")

    # D+A: 最佳维度 + 可学习
    name = f"mds-{best_dim}d-learn"
    log_print(f"\n--- particle-{name} (learnable) ---")
    anchors = compute_mds_anchors(train_x, d_space=best_dim)
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **base_cfg, d_space=best_dim,
                               seed=seed, custom_anchors=anchors,
                               learnable_anchors=True)
    p_learn = count_params(model)
    log_print(f"  params: {p_learn}")
    results[name] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, clamp_positions=True, log_prefix=name)

    # MLP matched to learnable
    mlp_h = 1
    while True:
        p = d_in * mlp_h + mlp_h + mlp_h * mlp_h + mlp_h + mlp_h * n_classes + n_classes
        if p >= p_learn:
            break
        mlp_h += 1
    log_print(f"\n--- mlp-matched (h={mlp_h}) ---")
    torch.manual_seed(seed)
    model = BaselineMLP(d_in, n_classes, mlp_h)
    log_print(f"  params: {count_params(model)}")
    results['mlp-matched'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, log_prefix="mlp")

    # 汇总
    log_print(f"\n{'='*70}")
    log_print("HAR Dimension Sweep Summary")
    log_print(f"{'='*70}")
    for name, r in results.items():
        log_print(f"  {name:20s}: acc={r['final_acc']:.4f}, "
                  f"best={r['best_acc']:.4f}, params={r['n_params']}")

    return results


# === Part 2: MNIST MDS 验证 ===

def run_mnist_mds():
    log_print(f"\n{'='*70}")
    log_print("Part 2: MNIST MDS 验证 — MDS 是否恢复像素网格?")
    log_print(f"{'='*70}")

    train_x, train_y, test_x, test_y = load_mnist_data()
    d_in, n_classes = 784, 10
    seed = 42
    n_epochs = 500  # MNIST 较大，500ep 足够看趋势
    cfg = {'n_particles': 32, 'd_hidden': 21, 'radius': 0.3,
           'perception_radius': 0.15}

    # 计算 MDS
    log_print("\n计算 MNIST MDS 嵌入（784 像素的相关性）...")
    # 用子集计算相关性（60K×784 全算太慢）
    subset_idx = torch.randperm(len(train_x))[:5000]
    mds_anchors = compute_mds_anchors(train_x[subset_idx], d_space=2)
    log_print(f"  MDS anchors: {mds_anchors.shape}")

    # 可视化 MDS vs 像素网格
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        grid_anchors = make_grid_anchors(784, 2)
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 像素网格
        ax = axes[0]
        pos = grid_anchors.numpy()
        ax.scatter(pos[:, 0], pos[:, 1], s=3, alpha=0.5, c='blue')
        ax.set_title('Pixel Grid Anchors')
        ax.set_aspect('equal')

        # MDS
        ax = axes[1]
        pos = mds_anchors.numpy()
        # 用像素位置着色看是否保持空间结构
        pixel_y = torch.arange(784).float() // 28 / 27  # 0..1
        ax.scatter(pos[:, 0], pos[:, 1], s=3, alpha=0.5,
                   c=pixel_y.numpy(), cmap='viridis')
        ax.set_title('MDS Anchors (color=pixel row)')
        ax.set_aspect('equal')

        fig.suptitle('MNIST: Pixel Grid vs MDS Feature Embedding', fontsize=14)
        fig.tight_layout()
        fig.savefig('devlog/log/step54-mnist-mds-vs-grid.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"  Plot -> devlog/log/step54-mnist-mds-vs-grid.png")
    except ImportError:
        log_print("  matplotlib unavailable")

    results = {}

    # Grid (原始像素布局)
    log_print(f"\n--- particle-grid ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **cfg, d_space=2, seed=seed)
    log_print(f"  params: {count_params(model)}")
    results['grid'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, clamp_positions=True, log_prefix="grid")

    # MDS 2D
    log_print(f"\n--- particle-mds-2d ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **cfg, d_space=2, seed=seed,
                               custom_anchors=mds_anchors)
    log_print(f"  params: {count_params(model)}")
    results['mds-2d'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, clamp_positions=True, log_prefix="mds-2d")

    # MLP reference (同 Step 47 配置)
    log_print(f"\n--- mlp-reference (h=16) ---")
    torch.manual_seed(seed)
    model = BaselineMLP(d_in, n_classes, 16)
    log_print(f"  params: {count_params(model)}")
    results['mlp-ref'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, log_prefix="mlp")

    # 汇总
    log_print(f"\n{'='*70}")
    log_print("MNIST MDS Summary")
    log_print(f"{'='*70}")
    for name, r in results.items():
        log_print(f"  {name:15s}: acc={r['final_acc']:.4f}, "
                  f"best={r['best_acc']:.4f}, params={r['n_params']}")

    grid_acc = results['grid']['best_acc']
    mds_acc = results['mds-2d']['best_acc']
    log_print(f"\n  MDS vs Grid: {(mds_acc - grid_acc)*100:+.1f}%")
    if abs(mds_acc - grid_acc) < 0.02:
        log_print("  结论: MDS ≈ 像素网格（差异<2%），方法一致性验证通过")
    elif mds_acc > grid_acc:
        log_print("  结论: MDS > 像素网格，MDS 发现了比像素位置更好的特征排列")
    else:
        log_print("  结论: MDS < 像素网格，像素空间局部性比相关性嵌入更有效")

    return results


# === 主函数 ===

def main():
    log_print("=" * 70)
    log_print("Step 54: MDS anchor 维度扫描 + MNIST 验证")
    log_print("=" * 70)

    all_results = {}

    # Part 1
    all_results['har_sweep'] = run_har_dim_sweep()

    # Part 2
    all_results['mnist_mds'] = run_mnist_mds()

    # 保存
    save_data = {'results': {}}
    for section, section_results in all_results.items():
        save_data['results'][section] = {
            k: {'final_acc': v['final_acc'], 'best_acc': v['best_acc'],
                'n_params': v['n_params'], 'time_sec': v['time_sec'],
                'acc_history': v['acc_history']}
            for k, v in section_results.items()
        }
    with open('devlog/log/step54-dim-sweep.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/step54-dim-sweep.json")

    # HAR 维度扫描图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        har = all_results['har_sweep']
        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        colors = {'grid-2d': '#d62728', 'mds-2d': '#ff7f0e',
                  'mds-4d': '#2ca02c', 'mds-8d': '#1f77b4',
                  'mds-16d': '#9467bd', 'mlp-matched': '#8c564b'}
        for name, r in har.items():
            if 'learn' in name:
                ls, marker = '-', 'D'
            elif 'mlp' in name:
                ls, marker = ':', '^'
            elif 'grid' in name:
                ls, marker = '--', 's'
            else:
                ls, marker = '-', 'o'
            color = colors.get(name, '#333333')
            hist = r['acc_history']
            epochs = [h[0] for h in hist]
            accs = [h[1] for h in hist]
            ax.plot(epochs, accs, color=color, linestyle=ls, marker=marker,
                    markersize=4, label=f"{name} ({r['n_params']}p, best={r['best_acc']:.3f})",
                    alpha=0.8)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('HAR: MDS Anchor Dimension Sweep')
        ax.legend(fontsize=7, loc='lower right')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig('devlog/log/step54-har-sweep.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"HAR plot -> devlog/log/step54-har-sweep.png")
    except ImportError:
        pass

    log_print(f"\n{'='*70}")
    log_print("Step 54 complete")
    log_print(f"{'='*70}")


if __name__ == '__main__':
    main()
