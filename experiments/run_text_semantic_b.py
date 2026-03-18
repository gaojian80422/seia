"""Step 55B: 句子级别分类 — AG News 均值池化 GloVe 300D

4 类新闻分类（World/Sports/Business/Sci-Tech），5K 样本。
三种 anchor 策略（grid / MDS / learnable）+ 1层 MLP 对比。
含 KNN 表示质量预检。

输出：
- devlog/log/step55b-sentence-classification.log
- devlog/log/step55b-sentence-classification.json
- devlog/log/step55b-sentence-curves.png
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

sys.path.insert(0, os.path.dirname(__file__))
from utils_glove import load_glove, load_agnews_glove

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step55b-sentence-classification.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


# === 模型（与 run_text_semantic_a.py 相同） ===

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
    def __init__(self, d_in, n_classes, n_particles, d_hidden, radius,
                 perception_radius, d_space=2, learnable_pos=True,
                 n_mp_rounds=2, seed=42, custom_anchors=None,
                 learnable_anchors=False):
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
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def _get_perception_weights(self):
        diff = self.positions.unsqueeze(1) - self.input_anchors.unsqueeze(0)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.perception_radius * 0.3
        return torch.softmax(-dist / temperature, dim=1)

    def _get_adjacency(self):
        diff = self.positions.unsqueeze(0) - self.positions.unsqueeze(1)
        dist = torch.norm(diff + 1e-8, dim=-1)
        temperature = self.radius * 0.15
        adj = torch.sigmoid((self.radius - dist) / temperature)
        adj = adj * (1 - torch.eye(self.n_particles, device=adj.device))
        return adj

    def forward(self, x):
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
    def __init__(self, d_in, hidden_size, n_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_size), nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def find_mlp_hidden_1layer(d_in, n_classes, target_params):
    return max(1, (target_params - n_classes) // (d_in + 1 + n_classes))


def train_and_eval(model, train_x, train_y, test_x, test_y,
                   n_epochs=1000, batch_size=256, lr=0.001,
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

    return {
        'final_acc': acc,
        'best_acc': best_acc,
        'n_params': n_params,
        'time_sec': time.time() - t0,
        'acc_history': acc_history,
    }


def main():
    log_print("=" * 60)
    log_print("Step 55B: 句子级别分类 — AG News 均值池化 GloVe")
    log_print("=" * 60)

    # 1. 加载数据
    log_print("\n--- 加载 GloVe + AG News ---")
    word2vec, vocab = load_glove(max_vocab=50000)
    train_x, train_y, test_x, test_y, class_names = load_agnews_glove(
        word2vec, n_samples=5000
    )
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = 300
    n_classes = 4
    log_print(f"数据: train={train_x.shape}, test={test_x.shape}")
    for i, name in enumerate(class_names):
        log_print(f"  {name}: train={int((train_y==i).sum())}, test={int((test_y==i).sum())}")

    # 2. KNN 表示质量预检
    log_print("\n--- KNN 表示质量预检 ---")
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(train_x.cpu().numpy(), train_y.cpu().numpy())
    knn_acc = knn.score(test_x.cpu().numpy(), test_y.cpu().numpy())
    log_print(f"KNN(k=5) 精度: {knn_acc:.4f}")
    if knn_acc < 0.65:
        log_print("警告：KNN < 65%，GloVe 均值池化表示可分性差")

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
    grid_anchors = make_grid_anchors(d_in, D_SPACE)
    torch.manual_seed(SEED)
    model = ParticleClassifier(d_in=d_in, n_classes=n_classes, **base_cfg,
                               custom_anchors=grid_anchors, learnable_anchors=False).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['particle-grid'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="grid")

    # 5. 粒子-MDS
    log_print(f"\n{'='*50}")
    log_print("粒子-MDS")
    mds_anchors = compute_mds_anchors(train_x, d_space=D_SPACE)
    torch.manual_seed(SEED)
    model = ParticleClassifier(d_in=d_in, n_classes=n_classes, **base_cfg,
                               custom_anchors=mds_anchors, learnable_anchors=False).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['particle-mds'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="mds")

    # 6. 粒子-learnable
    log_print(f"\n{'='*50}")
    log_print("粒子-learnable")
    torch.manual_seed(SEED)
    model = ParticleClassifier(d_in=d_in, n_classes=n_classes, **base_cfg,
                               custom_anchors=mds_anchors, learnable_anchors=True).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['particle-learnable'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="learn")

    # 7. MLP-fixed
    log_print(f"\n{'='*50}")
    log_print("MLP-fixed")
    target_fixed = results['particle-grid']['n_params']
    h_fixed = find_mlp_hidden_1layer(d_in, n_classes, target_fixed)
    torch.manual_seed(SEED)
    model = BaselineMLP1Layer(d_in, h_fixed, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model)} (h={h_fixed})")
    results['mlp-fixed'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-f")

    # 8. MLP-learnable
    log_print(f"\n{'='*50}")
    log_print("MLP-learnable")
    target_learn = results['particle-learnable']['n_params']
    h_learn = find_mlp_hidden_1layer(d_in, n_classes, target_learn)
    torch.manual_seed(SEED)
    model = BaselineMLP1Layer(d_in, h_learn, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model)} (h={h_learn})")
    results['mlp-learnable'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-l")

    # 9. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'模型':<25} {'参数量':>8} {'最终精度':>10} {'最佳精度':>10} {'时间(s)':>10}")
    log_print("-" * 65)
    log_print(f"{'KNN(k=5)':<25} {'—':>8} {knn_acc:>10.4f} {'—':>10} {'—':>10}")
    for name, r in results.items():
        log_print(f"{name:<25} {r['n_params']:>8} {r['final_acc']:>10.4f} "
                  f"{r['best_acc']:>10.4f} {r['time_sec']:>10.1f}")

    # 10. 与阶段 A 对比
    try:
        with open('devlog/log/step55a-word-classification.json', 'r') as f:
            a_data = json.load(f)
        log_print(f"\n--- 跨阶段对比 (A→B) ---")
        for name in ['particle-grid', 'particle-mds', 'particle-learnable']:
            a_acc = a_data['results'].get(name, {}).get('best_acc', 0)
            b_acc = results[name]['best_acc']
            log_print(f"  {name}: A={a_acc:.4f} → B={b_acc:.4f} ({(b_acc-a_acc)*100:+.1f}%)")
    except FileNotFoundError:
        log_print("\n（阶段 A 结果未找到，跳过跨阶段对比）")

    # 11. JSON
    save_data = {
        'knn_acc': knn_acc,
        'config': {
            'd_space': D_SPACE, 'n_particles': N_PARTICLES,
            'd_hidden': D_HIDDEN, 'n_epochs': N_EPOCHS,
            'n_classes': n_classes, 'd_in': d_in,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step55b-sentence-classification.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nJSON → devlog/log/step55b-sentence-classification.json")

    # 12. 曲线
    plt.figure(figsize=(12, 6))
    colors_map = {
        'particle-grid': '#d62728', 'particle-mds': '#2ca02c',
        'particle-learnable': '#1f77b4', 'mlp-fixed': '#ff7f0e',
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
    plt.title('Step 55B: Sentence Classification — AG News GloVe Mean Pooling')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step55b-sentence-curves.png', dpi=150)
    log_print(f"曲线 → devlog/log/step55b-sentence-curves.png")

    log_print(f"\n{'='*60}")
    log_print("Step 55B 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
