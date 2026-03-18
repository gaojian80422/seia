"""Step 55A: 词级别分类 — 粒子 vs MLP × 3 anchor 策略

6 类语义词分类（动物/颜色/职业/食物/运动/国家），GloVe 300D。
三种 anchor 策略（grid / MDS / learnable）+ 1层 MLP 对比。

输出：
- devlog/log/step55a-word-classification.log
- devlog/log/step55a-word-classification.json
- devlog/log/step55a-word-curves.png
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
from scipy.stats import spearmanr

sys.path.insert(0, os.path.dirname(__file__))
from utils_glove import load_glove, build_word_classification_dataset

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step55a-word-classification.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


# === 模型（从 run_mds_dim_sweep.py 复制） ===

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
    pos_min = positions.min(dim=0).values
    pos_max = positions.max(dim=0).values
    positions = (positions - pos_min) / (pos_max - pos_min + 1e-8)
    return positions


def make_grid_anchors(d_in: int, d_space: int = 2) -> torch.Tensor:
    """网格 anchor。"""
    if d_space == 2:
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

        out = h.mean(dim=1)
        return self.readout(out)


class BaselineMLP1Layer(nn.Module):
    """1 层 MLP 基线。"""
    def __init__(self, d_in: int, hidden_size: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def find_mlp_hidden_1layer(d_in: int, n_classes: int, target_params: int) -> int:
    """1 层 MLP 匹配目标参数量的隐藏维度。"""
    # 参数 = d_in*h + h + h*C + C
    h = max(1, (target_params - n_classes) // (d_in + 1 + n_classes))
    return h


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
            if (epoch + 1) % 1000 == 0 or epoch == 0:
                log_print(f"  {log_prefix} ep={epoch+1:5d}: "
                          f"loss={epoch_loss/n_batches:.4f}, acc={acc:.4f}, "
                          f"best={best_acc:.4f}, time={elapsed:.0f}s")

    total_time = time.time() - t0
    return {
        'final_acc': acc,
        'best_acc': best_acc,
        'n_params': n_params,
        'time_sec': total_time,
        'acc_history': acc_history,
    }


# === 种子词 ===
SEED_WORDS = {
    'animal': ['dog', 'cat', 'lion', 'tiger', 'bear', 'horse', 'bird', 'fish',
               'wolf', 'deer', 'elephant', 'monkey'],
    'color': ['red', 'blue', 'green', 'yellow', 'white', 'black', 'purple',
              'orange', 'pink', 'brown', 'gray', 'golden'],
    'profession': ['teacher', 'doctor', 'engineer', 'lawyer', 'nurse', 'scientist',
                   'artist', 'writer', 'chef', 'pilot', 'farmer', 'musician'],
    'food': ['bread', 'rice', 'meat', 'cheese', 'soup', 'cake', 'pasta',
             'salad', 'butter', 'cream', 'sauce', 'pie'],
    'sport': ['football', 'basketball', 'tennis', 'baseball', 'soccer', 'hockey',
              'golf', 'boxing', 'swimming', 'volleyball', 'rugby', 'cricket'],
    'country': ['china', 'france', 'japan', 'germany', 'india', 'brazil',
                'russia', 'canada', 'australia', 'mexico', 'italy', 'spain'],
}


# === 行为分析 ===

def analyze_perception_behavior(model: ParticleClassifier, train_x: torch.Tensor,
                                 class_names: list[str]) -> dict:
    """分析粒子感知权重与特征语义相似度的关系。"""
    model.eval()
    with torch.no_grad():
        pw = model._get_perception_weights().cpu().numpy()  # (N, d_in)

    # 计算特征间语义相似度（余弦）
    x_np = train_x.cpu().numpy()
    x_centered = x_np - x_np.mean(0)
    std = x_np.std(0)
    std[std < 1e-8] = 1e-8
    x_normed = x_centered / std
    feature_corr = np.corrcoef(x_normed.T)  # (d_in, d_in)

    # 感知权重相似度（每对粒子共感知的特征重叠度）
    pw_corr = np.corrcoef(pw)  # (N, N)

    # 计算每个粒子感知的 top-10 特征
    log_print("\n--- 粒子感知行为分析 ---")
    n_particles = pw.shape[0]
    for p_idx in range(min(8, n_particles)):
        top_dims = np.argsort(pw[p_idx])[-10:][::-1]
        weights = pw[p_idx, top_dims]
        log_print(f"  粒子 {p_idx}: top-10 特征维度 = {top_dims.tolist()}, "
                  f"权重 = [{', '.join(f'{w:.3f}' for w in weights[:5])}...]")

    # Spearman 相关：感知权重相似度 vs 特征相关性
    # 对每对特征维度，比较粒子感知权重的余弦相似度 vs 特征间相关性
    # 简化：取感知权重矩阵的转置相关（特征维度间）
    pw_feature_corr = np.corrcoef(pw.T)  # (d_in, d_in)

    # 取上三角
    mask = np.triu(np.ones_like(feature_corr, dtype=bool), k=1)
    rho, pval = spearmanr(feature_corr[mask].flatten(),
                          pw_feature_corr[mask].flatten())
    log_print(f"\n  感知权重 vs 特征相关性 Spearman rho = {rho:.4f} (p={pval:.2e})")

    return {
        'spearman_rho': float(rho),
        'spearman_pval': float(pval),
        'perception_weights_shape': list(pw.shape),
    }


# === 主实验 ===

def main():
    log_print("=" * 60)
    log_print("Step 55A: 词级别分类 — 粒子 vs MLP × 3 anchor")
    log_print("=" * 60)

    # 1. 加载数据
    log_print("\n--- 加载 GloVe ---")
    word2vec, vocab = load_glove(max_vocab=50000)
    log_print(f"词表: {len(vocab)} 词")

    log_print("\n--- 构建词分类数据集 ---")
    train_x, train_y, test_x, test_y, class_names = build_word_classification_dataset(
        word2vec, vocab, SEED_WORDS
    )
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = train_x.shape[1]  # 300
    n_classes = len(class_names)  # 6
    log_print(f"数据: train={train_x.shape}, test={test_x.shape}, classes={n_classes}")
    for i, name in enumerate(class_names):
        log_print(f"  {name}: train={int((train_y==i).sum())}, test={int((test_y==i).sum())}")

    # 2. KNN 基线
    log_print("\n--- KNN 基线 ---")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    knn_acc = knn.score(test_x.cpu().numpy(), test_y.cpu().numpy())
    log_print(f"KNN(k=5) 精度: {knn_acc:.4f}")

    # 3. 配置
    D_SPACE = 16
    N_PARTICLES = 32
    D_HIDDEN = 16
    N_EPOCHS = 10000
    BATCH_SIZE = 256
    LR = 0.001
    SEED = 42

    base_cfg = dict(n_particles=N_PARTICLES, d_hidden=D_HIDDEN, radius=0.3,
                    perception_radius=0.15, d_space=D_SPACE, seed=SEED)

    results = {}

    # 4. 粒子-grid
    log_print(f"\n{'='*50}")
    log_print("粒子-grid")
    log_print(f"{'='*50}")
    grid_anchors = make_grid_anchors(d_in, D_SPACE)
    torch.manual_seed(SEED)
    model_grid = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, **base_cfg,
        custom_anchors=grid_anchors, learnable_anchors=False
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model_grid)}")
    results['particle-grid'] = train_and_eval(
        model_grid, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="grid")

    # 5. 粒子-MDS
    log_print(f"\n{'='*50}")
    log_print("粒子-MDS")
    log_print(f"{'='*50}")
    mds_anchors = compute_mds_anchors(train_x, d_space=D_SPACE)
    torch.manual_seed(SEED)
    model_mds = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, **base_cfg,
        custom_anchors=mds_anchors, learnable_anchors=False
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model_mds)}")
    results['particle-mds'] = train_and_eval(
        model_mds, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="mds")

    # 6. 粒子-learnable
    log_print(f"\n{'='*50}")
    log_print("粒子-learnable")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model_learn = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, **base_cfg,
        custom_anchors=mds_anchors, learnable_anchors=True
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model_learn)}")
    results['particle-learnable'] = train_and_eval(
        model_learn, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="learn")

    # 7. MLP（匹配 fixed anchor 参数量）
    log_print(f"\n{'='*50}")
    log_print("MLP-fixed（匹配 grid/MDS 参数量）")
    log_print(f"{'='*50}")
    target_fixed = results['particle-grid']['n_params']
    h_fixed = find_mlp_hidden_1layer(d_in, n_classes, target_fixed)
    torch.manual_seed(SEED)
    model_mlp_fixed = BaselineMLP1Layer(d_in, h_fixed, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model_mlp_fixed)} (h={h_fixed})")
    results['mlp-fixed'] = train_and_eval(
        model_mlp_fixed, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-f")

    # 8. MLP（匹配 learnable anchor 参数量）
    log_print(f"\n{'='*50}")
    log_print("MLP-learnable（匹配 learnable 参数量）")
    log_print(f"{'='*50}")
    target_learn = results['particle-learnable']['n_params']
    h_learn = find_mlp_hidden_1layer(d_in, n_classes, target_learn)
    torch.manual_seed(SEED)
    model_mlp_learn = BaselineMLP1Layer(d_in, h_learn, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model_mlp_learn)} (h={h_learn})")
    results['mlp-learnable'] = train_and_eval(
        model_mlp_learn, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-l")

    # 9. 行为分析
    log_print(f"\n{'='*50}")
    log_print("行为分析")
    log_print(f"{'='*50}")
    behavior = {}
    for name, model in [('grid', model_grid), ('mds', model_mds), ('learnable', model_learn)]:
        log_print(f"\n--- {name} ---")
        behavior[name] = analyze_perception_behavior(model, train_x, class_names)

    # 10. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总结果:")
    log_print(f"{'模型':<25} {'参数量':>8} {'最终精度':>10} {'最佳精度':>10} {'时间(s)':>10}")
    log_print("-" * 65)
    log_print(f"{'KNN(k=5)':<25} {'—':>8} {knn_acc:>10.4f} {'—':>10} {'—':>10}")
    for name, r in results.items():
        log_print(f"{name:<25} {r['n_params']:>8} {r['final_acc']:>10.4f} "
                  f"{r['best_acc']:>10.4f} {r['time_sec']:>10.1f}")

    log_print(f"\nSpearman 相关:")
    for name, b in behavior.items():
        log_print(f"  {name}: rho={b['spearman_rho']:.4f} (p={b['spearman_pval']:.2e})")

    # 11. JSON
    save_data = {
        'knn_acc': knn_acc,
        'config': {
            'd_space': D_SPACE, 'n_particles': N_PARTICLES,
            'd_hidden': D_HIDDEN, 'n_epochs': N_EPOCHS, 'lr': LR,
            'n_classes': n_classes, 'd_in': d_in,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
        'behavior': behavior,
    }
    with open('devlog/log/step55a-word-classification.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nJSON → devlog/log/step55a-word-classification.json")

    # 12. 曲线图
    plt.figure(figsize=(12, 6))
    colors_map = {
        'particle-grid': '#d62728',
        'particle-mds': '#2ca02c',
        'particle-learnable': '#1f77b4',
        'mlp-fixed': '#ff7f0e',
        'mlp-learnable': '#9467bd',
    }
    for name, r in results.items():
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            plt.plot(epochs, accs, label=f"{name} ({r['n_params']}p, best={r['best_acc']:.3f})",
                     color=colors_map.get(name, '#333'), alpha=0.8)
    plt.axhline(y=knn_acc, color='gray', linestyle=':', label=f'KNN={knn_acc:.3f}')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Step 55A: Word Classification — Particle vs MLP × Anchor Strategies')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step55a-word-curves.png', dpi=150)
    log_print(f"曲线 → devlog/log/step55a-word-curves.png")

    log_print(f"\n{'='*60}")
    log_print("Step 55A 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
