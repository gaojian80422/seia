"""Step 53: 数据驱动特征嵌入 — 方案D及D+A验证

方案D: 用特征相关性矩阵的 MDS 嵌入作为 anchor 位置（固定）
方案D+A: MDS 初始化 + 可学习 anchor 微调

核心假设: 相关特征放在空间近处，粒子的局部感知就能对非空间数据有效

对照:
- particle-grid: 固定网格 anchor（Step 52 baseline）
- particle-mds: 固定 MDS anchor（方案D）
- particle-mds-learn: MDS 初始化 + 可学习 anchor（方案D+A）
- mlp-matched: 参数量匹配 particle-mds-learn
- mlp-ref: 大 MLP 参考

1000 epochs 快速验证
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
LOG_PATH = 'devlog/log/step53-mds.log'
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
    """从训练数据的特征相关性计算 MDS 嵌入位置。

    1. 计算特征相关矩阵 C
    2. 距离 = 1 - |C|
    3. Classical MDS 降到 d_space 维
    4. 归一化到 [0, 1]^d_space
    """
    X = X_train.cpu().float()
    n, d = X.shape

    # 相关矩阵
    X_centered = X - X.mean(0)
    std = X.std(0).clamp(min=1e-8)
    X_normed = X_centered / std
    corr = (X_normed.T @ X_normed) / (n - 1)  # (d, d)
    corr = corr.clamp(-1, 1)

    # 距离矩阵
    dist = 1.0 - corr.abs()  # 不相关=远，强相关=近
    D_sq = dist ** 2

    # Classical MDS: 双中心化
    H = torch.eye(d) - torch.ones(d, d) / d
    B = -0.5 * H @ D_sq @ H

    # 特征分解
    eigenvalues, eigenvectors = torch.linalg.eigh(B)
    # eigh 返回升序，取最大的 d_space 个
    idx = torch.argsort(eigenvalues, descending=True)[:d_space]
    top_vals = eigenvalues[idx].clamp(min=0)
    top_vecs = eigenvectors[:, idx]

    # 位置 = 特征向量 × sqrt(特征值)
    positions = top_vecs * torch.sqrt(top_vals).unsqueeze(0)

    # 归一化到 [0, 1]
    pos_min = positions.min(dim=0).values
    pos_max = positions.max(dim=0).values
    positions = (positions - pos_min) / (pos_max - pos_min + 1e-8)

    return positions  # (d_in, d_space)


def visualize_mds(anchors: torch.Tensor, dataset_name: str,
                  feature_names: list | None = None,
                  save_path: str | None = None):
    """可视化 MDS 嵌入结果。"""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        pos = anchors.cpu().numpy()
        fig, ax = plt.subplots(1, 1, figsize=(8, 8))
        ax.scatter(pos[:, 0], pos[:, 1], s=20, alpha=0.6)

        if feature_names and len(feature_names) <= 30:
            for i, name in enumerate(feature_names):
                ax.annotate(name, (pos[i, 0], pos[i, 1]),
                            fontsize=7, alpha=0.7)

        ax.set_title(f'MDS Feature Embedding: {dataset_name}')
        ax.set_xlabel('MDS dim 1')
        ax.set_ylabel('MDS dim 2')
        ax.grid(True, alpha=0.3)
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            log_print(f"MDS plot -> {save_path}")
        plt.close(fig)
    except ImportError:
        log_print("matplotlib unavailable, skip MDS plot")


# === 数据加载 ===

def load_wine_data() -> tuple:
    """UCI Wine: 178 samples, 13 features, 3 classes"""
    csv_path = 'data/wine/wine.data'
    data = np.loadtxt(csv_path, delimiter=',')
    y = torch.tensor(data[:, 0].astype(int) - 1, dtype=torch.long)
    X = torch.tensor(data[:, 1:], dtype=torch.float32)
    mu, std = X.mean(0), X.std(0)
    X = (X - mu) / (std + 1e-8)
    n = len(X)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    split = int(0.8 * n)
    feature_names = ['Alcohol', 'Malic', 'Ash', 'Alcalinity', 'Mg',
                     'Phenols', 'Flavanoids', 'Nonflavanoid', 'Proanth',
                     'Color', 'Hue', 'OD280', 'Proline']
    return (X[perm[:split]].to(DEVICE), y[perm[:split]].to(DEVICE),
            X[perm[split:]].to(DEVICE), y[perm[split:]].to(DEVICE),
            feature_names)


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

    train_x = torch.tensor(train_x, dtype=torch.float32).to(DEVICE)
    train_y = torch.tensor(train_y, dtype=torch.long).to(DEVICE)
    test_x = torch.tensor(test_x, dtype=torch.float32).to(DEVICE)
    test_y = torch.tensor(test_y, dtype=torch.long).to(DEVICE)

    return train_x, train_y, test_x, test_y, None


# === 模型 ===

def make_grid_anchors(d_in: int) -> torch.Tensor:
    """默认网格 anchor（与 Step 52 一致）。"""
    n_side = int(math.ceil(math.sqrt(d_in)))
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_side),
        torch.linspace(0, 1, n_side), indexing='ij')
    return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]


class ParticleClassifier(nn.Module):
    """通用粒子分类器 — 支持自定义 anchor 及可学习 anchor。"""

    def __init__(self, d_in: int, n_classes: int, n_particles: int,
                 d_hidden: int, radius: float, perception_radius: float,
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

        # 粒子位置
        init_pos = torch.rand(n_particles, 2, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        # 输入锚点
        if custom_anchors is not None:
            anchors = custom_anchors.clone()
        else:
            anchors = make_grid_anchors(d_in)

        if learnable_anchors:
            self.input_anchors = nn.Parameter(anchors)
        else:
            self.register_buffer('input_anchors', anchors)

        # 模型组件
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


def find_mlp_hidden(d_in: int, n_classes: int, target_params: int) -> int:
    """找到最接近 target_params 的 MLP hidden size。"""
    for h in range(1, 200):
        p = d_in * h + h + h * h + h + h * n_classes + n_classes
        if p >= target_params:
            # 返回更接近的
            p_prev = d_in * (h-1) + (h-1) + (h-1)**2 + (h-1) + (h-1)*n_classes + n_classes
            if abs(p - target_params) < abs(p_prev - target_params):
                return h
            return max(1, h - 1)
    return 200


def train_and_eval(model: nn.Module, train_x: torch.Tensor,
                   train_y: torch.Tensor, test_x: torch.Tensor,
                   test_y: torch.Tensor, n_epochs: int = 1000,
                   batch_size: int = 256, lr: float = 0.001,
                   clamp_positions: bool = False) -> dict:
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    n_params = count_params(model)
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
            acc_history.append((epoch + 1, acc))
            elapsed = time.time() - t0
            log_print(f"    epoch {epoch+1:4d}: loss={epoch_loss/n_batches:.4f}, "
                      f"acc={acc:.4f}, time={elapsed:.0f}s")

    total_time = time.time() - t0
    return {
        'final_acc': acc,
        'n_params': n_params,
        'time_sec': total_time,
        'acc_history': acc_history,
    }


# === 单个数据集实验 ===

def run_experiment(dataset_name: str, train_x: torch.Tensor,
                   train_y: torch.Tensor, test_x: torch.Tensor,
                   test_y: torch.Tensor, feature_names: list | None,
                   particle_cfg: dict, n_epochs: int,
                   seed: int = 42, lr: float = 0.001) -> dict:
    d_in = train_x.shape[1]
    n_classes = int(train_y.max().item()) + 1

    log_print(f"\n{'='*70}")
    log_print(f"Dataset: {dataset_name} (d_in={d_in}, classes={n_classes})")
    log_print(f"  train={len(train_x)}, test={len(test_x)}")
    log_print(f"{'='*70}")

    # === 计算 MDS anchor ===
    log_print("\n计算 MDS 特征嵌入...")
    mds_anchors = compute_mds_anchors(train_x, d_space=2)
    log_print(f"  MDS anchors shape: {mds_anchors.shape}")

    # 可视化
    ds_short = dataset_name.split('(')[0].strip().lower().replace(' ', '_')
    visualize_mds(mds_anchors, dataset_name, feature_names,
                  f'devlog/log/step53-mds-{ds_short}.png')

    # === 构建模型并打印参数量 ===
    cfg = particle_cfg.copy()

    torch.manual_seed(seed)
    m_grid = ParticleClassifier(d_in, n_classes, **cfg, seed=seed)
    torch.manual_seed(seed)
    m_mds = ParticleClassifier(d_in, n_classes, **cfg, seed=seed,
                               custom_anchors=mds_anchors)
    torch.manual_seed(seed)
    m_mds_learn = ParticleClassifier(d_in, n_classes, **cfg, seed=seed,
                                     custom_anchors=mds_anchors,
                                     learnable_anchors=True)

    p_grid = count_params(m_grid)
    p_mds = count_params(m_mds)
    p_mds_learn = count_params(m_mds_learn)

    # MLP 匹配 mds-learn 的参数量
    mlp_h_match = find_mlp_hidden(d_in, n_classes, p_mds_learn)
    m_mlp_match = BaselineMLP(d_in, n_classes, mlp_h_match)
    p_mlp_match = count_params(m_mlp_match)

    # MLP 参考
    mlp_h_ref = find_mlp_hidden(d_in, n_classes, p_mds_learn * 4)
    m_mlp_ref = BaselineMLP(d_in, n_classes, mlp_h_ref)
    p_mlp_ref = count_params(m_mlp_ref)

    log_print(f"\n  particle-grid:      {p_grid} params")
    log_print(f"  particle-mds:       {p_mds} params (same, anchors are buffers)")
    log_print(f"  particle-mds-learn: {p_mds_learn} params (+{p_mds_learn - p_mds} anchor params)")
    log_print(f"  mlp-matched:        {p_mlp_match} params (hidden={mlp_h_match})")
    log_print(f"  mlp-reference:      {p_mlp_ref} params (hidden={mlp_h_ref})")

    results = {}

    # (1) particle-grid
    log_print(f"\n--- particle-grid ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **cfg, seed=seed)
    results['particle-grid'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr, clamp_positions=True)

    # (2) particle-mds
    log_print(f"\n--- particle-mds ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **cfg, seed=seed,
                               custom_anchors=mds_anchors)
    results['particle-mds'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr, clamp_positions=True)

    # (3) particle-mds-learn
    log_print(f"\n--- particle-mds-learn ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **cfg, seed=seed,
                               custom_anchors=mds_anchors,
                               learnable_anchors=True)
    results['particle-mds-learn'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr, clamp_positions=True)

    # (4) mlp-matched
    log_print(f"\n--- mlp-matched (h={mlp_h_match}) ---")
    torch.manual_seed(seed)
    model = BaselineMLP(d_in, n_classes, mlp_h_match)
    results['mlp-matched'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr)

    # (5) mlp-reference
    log_print(f"\n--- mlp-reference (h={mlp_h_ref}) ---")
    torch.manual_seed(seed)
    model = BaselineMLP(d_in, n_classes, mlp_h_ref)
    results['mlp-reference'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr)

    # 小结
    log_print(f"\n--- {dataset_name} Summary ---")
    for name, r in results.items():
        log_print(f"  {name:20s}: acc={r['final_acc']:.4f}, "
                  f"params={r['n_params']}, time={r['time_sec']:.0f}s")

    # MDS 改善量
    grid_acc = results['particle-grid']['final_acc']
    mds_acc = results['particle-mds']['final_acc']
    mds_l_acc = results['particle-mds-learn']['final_acc']
    mlp_m_acc = results['mlp-matched']['final_acc']
    log_print(f"\n  D 改善(mds vs grid):    {(mds_acc - grid_acc)*100:+.1f}%")
    log_print(f"  D+A 改善(learn vs grid): {(mds_l_acc - grid_acc)*100:+.1f}%")
    log_print(f"  D+A vs mlp-matched:      {(mds_l_acc - mlp_m_acc)*100:+.1f}%")

    return results


# === 主函数 ===

def main():
    log_print("=" * 70)
    log_print("Step 53: 数据驱动特征嵌入 — 方案D及D+A验证")
    log_print("=" * 70)

    all_results = {}

    # === Wine ===
    log_print("\n加载 Wine 数据...")
    train_x, train_y, test_x, test_y, feat_names = load_wine_data()
    all_results['wine'] = run_experiment(
        'Wine (13D)', train_x, train_y, test_x, test_y, feat_names,
        particle_cfg={
            'n_particles': 8, 'd_hidden': 4,
            'radius': 0.5, 'perception_radius': 0.4,
        },
        n_epochs=1000)

    # === HAR ===
    log_print("\n加载 HAR 数据...")
    train_x, train_y, test_x, test_y, feat_names = load_har_data()
    all_results['har'] = run_experiment(
        'HAR (561D)', train_x, train_y, test_x, test_y, feat_names,
        particle_cfg={
            'n_particles': 32, 'd_hidden': 16,
            'radius': 0.3, 'perception_radius': 0.15,
        },
        n_epochs=1000)

    # === 总结 ===
    log_print(f"\n{'='*70}")
    log_print("Overall Summary")
    log_print(f"{'='*70}")
    for ds, ds_results in all_results.items():
        log_print(f"\n{ds}:")
        for name, r in ds_results.items():
            log_print(f"  {name:20s}: {r['final_acc']:.4f} ({r['n_params']}p)")
        grid = ds_results['particle-grid']['final_acc']
        mds = ds_results['particle-mds']['final_acc']
        mds_l = ds_results['particle-mds-learn']['final_acc']
        log_print(f"  MDS改善: {(mds-grid)*100:+.1f}%  D+A改善: {(mds_l-grid)*100:+.1f}%")

    # 保存
    save_data = {'results': {}}
    for ds, ds_results in all_results.items():
        save_data['results'][ds] = {
            k: {'final_acc': v['final_acc'], 'n_params': v['n_params'],
                'time_sec': v['time_sec'], 'acc_history': v['acc_history']}
            for k, v in ds_results.items()
        }
    json_path = 'devlog/log/step53-mds.json'
    with open(json_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> {json_path}")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        n_plots = len(all_results)
        fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))
        if n_plots == 1:
            axes = [axes]

        style = {
            'particle-grid':      ('#d62728', '--', 's'),
            'particle-mds':       ('#2ca02c', '-', 'o'),
            'particle-mds-learn': ('#ff7f0e', '-', 'D'),
            'mlp-matched':        ('#1f77b4', ':', '^'),
            'mlp-reference':      ('#9467bd', ':', 'v'),
        }
        for ax, (ds, ds_results) in zip(axes, all_results.items()):
            for name, (color, ls, marker) in style.items():
                if name not in ds_results:
                    continue
                hist = ds_results[name]['acc_history']
                epochs = [h[0] for h in hist]
                accs = [h[1] for h in hist]
                params = ds_results[name]['n_params']
                ax.plot(epochs, accs, color=color, linestyle=ls, marker=marker,
                        markersize=4, label=f"{name} ({params}p)", alpha=0.8)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Test Accuracy')
            ax.set_title(ds)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

        fig.suptitle('Step 53: MDS Feature Embedding', fontsize=14)
        fig.tight_layout()
        fig.savefig('devlog/log/step53-mds-curves.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Curves -> devlog/log/step53-mds-curves.png")
    except ImportError:
        log_print("matplotlib unavailable")

    log_print(f"\n{'='*70}")
    log_print("Step 53 complete")
    log_print(f"{'='*70}")


if __name__ == '__main__':
    main()
