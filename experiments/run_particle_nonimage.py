"""Step 52: 粒子 vs MLP — 非图像数据验证

两组对比:
1. UCI HAR (561D, 传感器数据, 特征有物理分组) — 测试高维非图像
2. Wine (13D, 化学指标, 无空间结构) — 测试低维无空间性

核心问题: 粒子的优势是否完全依赖输入的空间局部性?

配置:
- Wine: N=8, d=4, r_p=0.4, radius=0.5, 10000ep
- HAR:  N=32, d=16, r_p=0.15, radius=0.3, 10000ep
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
LOG_PATH = 'devlog/log/step52-nonimage.log'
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


# === 数据加载 ===

def load_wine_data() -> tuple:
    """UCI Wine: 178 samples, 13 features, 3 classes"""
    import csv
    import urllib.request

    data_dir = 'data/wine'
    csv_path = os.path.join(data_dir, 'wine.data')
    if not os.path.exists(csv_path):
        os.makedirs(data_dir, exist_ok=True)
        url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data'
        log_print(f"Downloading Wine dataset...")
        urllib.request.urlretrieve(url, csv_path)
        log_print("Download complete.")

    # 格式: class, feature1, ..., feature13 (共14列)
    data = np.loadtxt(csv_path, delimiter=',')
    y = torch.tensor(data[:, 0].astype(int) - 1, dtype=torch.long)  # 1-indexed → 0-indexed
    X = torch.tensor(data[:, 1:], dtype=torch.float32)

    # 标准化
    mu, std = X.mean(0), X.std(0)
    X = (X - mu) / (std + 1e-8)
    # 80/20 分割
    n = len(X)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42))
    split = int(0.8 * n)
    return (X[perm[:split]].to(DEVICE), y[perm[:split]].to(DEVICE),
            X[perm[split:]].to(DEVICE), y[perm[split:]].to(DEVICE))


def load_har_data() -> tuple:
    """UCI HAR: 7352+2947 samples, 561 features, 6 classes"""
    import urllib.request
    import zipfile

    data_dir = 'data/har'
    base = os.path.join(data_dir, 'UCI HAR Dataset')
    if not os.path.exists(base):
        os.makedirs(data_dir, exist_ok=True)
        url = ('https://archive.ics.uci.edu/static/public/240/'
               'human+activity+recognition+using+smartphones.zip')
        zip_path = os.path.join(data_dir, 'har.zip')
        if not os.path.exists(zip_path):
            log_print(f"Downloading HAR dataset...")
            urllib.request.urlretrieve(url, zip_path)
        # 外层 zip 可能包含内层 zip
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(data_dir)
        inner_zip = os.path.join(data_dir, 'UCI HAR Dataset.zip')
        if os.path.exists(inner_zip) and not os.path.exists(base):
            with zipfile.ZipFile(inner_zip, 'r') as z:
                z.extractall(data_dir)
        log_print("Download complete.")

    train_x = np.loadtxt(os.path.join(base, 'train', 'X_train.txt'))
    train_y = np.loadtxt(os.path.join(base, 'train', 'y_train.txt')).astype(int) - 1
    test_x = np.loadtxt(os.path.join(base, 'test', 'X_test.txt'))
    test_y = np.loadtxt(os.path.join(base, 'test', 'y_test.txt')).astype(int) - 1

    # HAR 数据已经标准化过，直接使用
    train_x = torch.tensor(train_x, dtype=torch.float32).to(DEVICE)
    train_y = torch.tensor(train_y, dtype=torch.long).to(DEVICE)
    test_x = torch.tensor(test_x, dtype=torch.float32).to(DEVICE)
    test_y = torch.tensor(test_y, dtype=torch.long).to(DEVICE)

    return train_x, train_y, test_x, test_y


# === 模型 ===

class ParticleClassifier(nn.Module):
    """通用粒子分类器 — 适用于任意维度输入

    将 d_in 个特征排列到 [0,1]² 网格上作为输入锚点，
    粒子通过可学习位置实现空间感知。
    """

    def __init__(self, d_in: int, n_classes: int, n_particles: int,
                 d_hidden: int, radius: float, perception_radius: float,
                 learnable_pos: bool = True, n_mp_rounds: int = 2,
                 seed: int = 42):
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

        # 输入锚点: 将 d_in 个特征排列在 2D 网格上
        n_side = int(math.ceil(math.sqrt(d_in)))
        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, n_side),
            torch.linspace(0, 1, n_side), indexing='ij')
        anchors = torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]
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

def train_and_eval(model: nn.Module, train_x: torch.Tensor,
                   train_y: torch.Tensor, test_x: torch.Tensor,
                   test_y: torch.Tensor, n_epochs: int = 1000,
                   batch_size: int = 256, lr: float = 0.001,
                   clamp_positions: bool = False) -> dict:
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    n_params = sum(p.numel() for p in model.parameters())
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

            if clamp_positions and isinstance(
                    getattr(model, 'positions', None), nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        do_eval = (epoch == 0 or
                   (epoch + 1) <= 100 and (epoch + 1) % 10 == 0 or
                   100 < (epoch + 1) <= 1000 and (epoch + 1) % 100 == 0 or
                   (epoch + 1) > 1000 and (epoch + 1) % 500 == 0)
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


def run_dataset_experiment(dataset_name: str, train_x: torch.Tensor,
                           train_y: torch.Tensor, test_x: torch.Tensor,
                           test_y: torch.Tensor, particle_cfg: dict,
                           mlp_match_hidden: int, mlp_ref_hidden: int,
                           n_epochs: int, seed: int = 42,
                           lr: float = 0.001) -> dict:
    d_in = train_x.shape[1]
    n_classes = int(train_y.max().item()) + 1

    log_print(f"\n{'='*70}")
    log_print(f"Dataset: {dataset_name}")
    log_print(f"  train={len(train_x)}, test={len(test_x)}, "
              f"d_in={d_in}, classes={n_classes}")
    log_print(f"{'='*70}")

    # 参数量预览
    torch.manual_seed(seed)
    ref_p = ParticleClassifier(d_in, n_classes, **particle_cfg, seed=seed)
    p_params = sum(p.numel() for p in ref_p.parameters())

    ref_m = BaselineMLP(d_in, n_classes, mlp_match_hidden)
    m_params = sum(p.numel() for p in ref_m.parameters())

    ref_m2 = BaselineMLP(d_in, n_classes, mlp_ref_hidden)
    m2_params = sum(p.numel() for p in ref_m2.parameters())

    log_print(f"  particle:      {p_params} params")
    log_print(f"  mlp-matched:   {m_params} params (hidden={mlp_match_hidden})")
    log_print(f"  mlp-reference: {m2_params} params (hidden={mlp_ref_hidden})")

    results = {}

    # 粒子模型
    log_print(f"\n--- particle ---")
    torch.manual_seed(seed)
    model = ParticleClassifier(d_in, n_classes, **particle_cfg, seed=seed)
    results['particle'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr, clamp_positions=True)

    # MLP 参数匹配
    log_print(f"\n--- mlp-matched ---")
    torch.manual_seed(seed)
    model = BaselineMLP(d_in, n_classes, mlp_match_hidden)
    results['mlp-matched'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr)

    # MLP 参考（更多参数）
    log_print(f"\n--- mlp-reference ---")
    torch.manual_seed(seed)
    model = BaselineMLP(d_in, n_classes, mlp_ref_hidden)
    results['mlp-reference'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=n_epochs, lr=lr)

    # 小结
    log_print(f"\n--- {dataset_name} Summary ---")
    for name, r in results.items():
        log_print(f"  {name:15s}: acc={r['final_acc']:.4f}, "
                  f"params={r['n_params']}, time={r['time_sec']:.0f}s")

    p_acc = results['particle']['final_acc']
    mm_acc = results['mlp-matched']['final_acc']
    mr_acc = results['mlp-reference']['final_acc']
    log_print(f"  particle vs mlp-matched: "
              f"{p_acc:.4f} vs {mm_acc:.4f} ({(p_acc-mm_acc)*100:+.1f}%)")
    log_print(f"  particle vs mlp-ref:     "
              f"{p_acc:.4f} vs {mr_acc:.4f} ({(p_acc-mr_acc)*100:+.1f}%)")

    return results


# === 主函数 ===

def main():
    log_print("=" * 70)
    log_print("Step 52: 粒子 vs MLP — 非图像数据验证")
    log_print("核心问题: 粒子优势是否依赖输入的空间局部性?")
    log_print("=" * 70)

    all_results = {}

    # === Wine (13D, 无空间结构) ===
    log_print("\n加载 Wine 数据...")
    train_x, train_y, test_x, test_y = load_wine_data()
    all_results['wine'] = run_dataset_experiment(
        'Wine (13D, 无空间结构)',
        train_x, train_y, test_x, test_y,
        particle_cfg={
            'n_particles': 8, 'd_hidden': 4,
            'radius': 0.5, 'perception_radius': 0.4,
        },
        mlp_match_hidden=7,
        mlp_ref_hidden=32,
        n_epochs=10000)

    # === HAR (561D, 传感器数据) ===
    log_print("\n加载 HAR 数据...")
    try:
        train_x, train_y, test_x, test_y = load_har_data()
        all_results['har'] = run_dataset_experiment(
            'HAR (561D, 传感器数据)',
            train_x, train_y, test_x, test_y,
            particle_cfg={
                'n_particles': 32, 'd_hidden': 16,
                'radius': 0.3, 'perception_radius': 0.15,
            },
            mlp_match_hidden=3,
            mlp_ref_hidden=16,
            n_epochs=10000)
    except Exception as e:
        log_print(f"HAR 加载失败: {e}")
        log_print("跳过 HAR 实验")

    # === 总结 ===
    log_print(f"\n{'='*70}")
    log_print("Overall Summary")
    log_print(f"{'='*70}")
    for ds_name, ds_results in all_results.items():
        p = ds_results['particle']
        mm = ds_results['mlp-matched']
        mr = ds_results['mlp-reference']
        log_print(f"\n{ds_name}:")
        log_print(f"  particle({p['n_params']}p):    {p['final_acc']:.4f}")
        log_print(f"  mlp-matched({mm['n_params']}p): {mm['final_acc']:.4f}")
        log_print(f"  mlp-ref({mr['n_params']}p):     {mr['final_acc']:.4f}")
        log_print(f"  粒子 vs mlp-ref: {(p['final_acc']-mr['final_acc'])*100:+.1f}%")

    # 保存 JSON
    save_data = {
        'config': {
            'wine': {'n_particles': 8, 'd_hidden': 4, 'epochs': 10000,
                     'perception_radius': 0.4, 'radius': 0.5},
            'har': {'n_particles': 32, 'd_hidden': 16, 'epochs': 10000,
                    'perception_radius': 0.15, 'radius': 0.3},
        },
        'results': {}
    }
    for ds, ds_results in all_results.items():
        save_data['results'][ds] = {
            k: {'final_acc': v['final_acc'], 'n_params': v['n_params'],
                'time_sec': v['time_sec'], 'acc_history': v['acc_history']}
            for k, v in ds_results.items()
        }
    json_path = 'devlog/log/step52-nonimage.json'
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
            'particle':      ('#2ca02c', '-', 'o'),
            'mlp-matched':   ('#1f77b4', '--', '^'),
            'mlp-reference': ('#9467bd', ':', 'D'),
        }
        for ax, (ds_name, ds_results) in zip(axes, all_results.items()):
            for name, (color, ls, marker) in style.items():
                hist = ds_results[name]['acc_history']
                epochs = [h[0] for h in hist]
                accs = [h[1] for h in hist]
                params = ds_results[name]['n_params']
                ax.plot(epochs, accs, color=color, linestyle=ls, marker=marker,
                        markersize=4, label=f"{name} ({params}p)", alpha=0.8)

            ax.set_xlabel('Epoch')
            ax.set_ylabel('Test Accuracy')
            ax.set_title(f'{ds_name}')
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

        fig.suptitle('Particle vs MLP — Non-Image Data', fontsize=14)
        fig.tight_layout()
        fig.savefig('devlog/log/step52-nonimage.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/step52-nonimage.png")
    except ImportError:
        log_print("matplotlib unavailable")

    log_print(f"\n{'='*70}")
    log_print("Step 52 complete")
    log_print(f"{'='*70}")


if __name__ == '__main__':
    main()
