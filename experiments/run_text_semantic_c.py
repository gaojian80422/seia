"""Step 55C: 词序列聚合 — AG News 词向量序列 + 粒子编码器

每个样本为变长词向量序列(L=50)，粒子逐词编码 → 序列池化 → 分类。
三种 anchor 策略 + 序列 MLP 对比。

输出：
- devlog/log/step55c-sequence-classification.log
- devlog/log/step55c-sequence-classification.json
- devlog/log/step55c-sequence-curves.png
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

sys.path.insert(0, os.path.dirname(__file__))
from utils_glove import load_glove, load_agnews_sequences

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step55c-sequence-classification.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


# === MDS / Grid ===

def compute_mds_anchors(X_train: torch.Tensor, d_space: int = 2) -> torch.Tensor:
    """从训练数据的特征相关性计算 MDS 嵌入位置。

    对序列数据：先展平为 (N*L, D) 再计算特征相关性。
    """
    X = X_train.cpu().float()
    if X.dim() == 3:
        # (N, L, D) → (N*L, D)，过滤零填充行
        X = X.reshape(-1, X.shape[-1])
        mask = X.abs().sum(dim=1) > 0
        X = X[mask]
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


# === 粒子编码器（从 ParticleClassifier 拆分） ===

class ParticleEncoder(nn.Module):
    """粒子编码器：输入 (B, d_in) → 输出 (B, d_hidden)。

    保留 positions + anchors + perception + mp_layers。
    最后对粒子维度做均值池化。
    """

    def __init__(self, d_in: int, n_particles: int = 32, d_hidden: int = 16,
                 radius: float = 0.3, perception_radius: float = 0.15,
                 d_space: int = 2, n_mp_rounds: int = 2, seed: int = 42,
                 custom_anchors: torch.Tensor | None = None,
                 learnable_anchors: bool = False):
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.perception_radius = perception_radius
        self.n_mp_rounds = n_mp_rounds

        rng = torch.Generator().manual_seed(seed)
        self.positions = nn.Parameter(
            torch.rand(n_particles, d_space, generator=rng).clone())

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
        """(B, d_in) → (B, d_hidden)"""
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

        return h.mean(dim=1)  # (B, d_hidden)


class SequenceParticleClassifier(nn.Module):
    """序列粒子分类器：逐词编码 → 序列池化 → readout。"""

    def __init__(self, d_in: int, n_classes: int, n_particles: int = 32,
                 d_hidden: int = 16, radius: float = 0.3,
                 perception_radius: float = 0.15, d_space: int = 2,
                 seed: int = 42, custom_anchors: torch.Tensor | None = None,
                 learnable_anchors: bool = False):
        super().__init__()
        self.encoder = ParticleEncoder(
            d_in, n_particles, d_hidden, radius, perception_radius,
            d_space, seed=seed, custom_anchors=custom_anchors,
            learnable_anchors=learnable_anchors
        )
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        """(B, L, d_in) → (B, n_classes)"""
        B, L, D = x_seq.shape
        x_flat = x_seq.reshape(B * L, D)
        h = self.encoder(x_flat)          # (B*L, d_hidden)
        h = h.reshape(B, L, -1)           # (B, L, d_hidden)
        # 忽略零填充
        mask = (x_seq.abs().sum(dim=-1) > 0).float()  # (B, L)
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1)
        h = (h * mask.unsqueeze(-1)).sum(dim=1) / mask_sum  # (B, d_hidden)
        return self.readout(h)


class SequenceBaselineMLP(nn.Module):
    """序列 MLP 基线：逐词变换 → 池化 → 分类。"""

    def __init__(self, d_in: int, hidden_size: int, n_classes: int):
        super().__init__()
        self.word_proj = nn.Sequential(
            nn.Linear(d_in, hidden_size),
            nn.ReLU(),
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x_seq: torch.Tensor) -> torch.Tensor:
        B, L, D = x_seq.shape
        h = self.word_proj(x_seq.reshape(B * L, D))
        h = h.reshape(B, L, -1)
        mask = (x_seq.abs().sum(dim=-1) > 0).float()
        mask_sum = mask.sum(dim=1, keepdim=True).clamp(min=1)
        h = (h * mask.unsqueeze(-1)).sum(dim=1) / mask_sum
        return self.readout(h)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def find_mlp_hidden_seq(d_in: int, n_classes: int, target_params: int) -> int:
    """序列 MLP 匹配参数量：word_proj(d_in*h+h) + readout(h*h+h+h*C+C)。"""
    for h in range(1, 500):
        p = d_in * h + h + h * h + h + h * n_classes + n_classes
        if p >= target_params:
            return h
    return 500


def train_and_eval_seq(model, train_x, train_y, test_x, test_y,
                       n_epochs=2000, batch_size=64, lr=0.001,
                       clamp_positions=False, log_prefix=""):
    """序列数据训练循环。"""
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
                    enc = model.encoder if hasattr(model, 'encoder') else model
                    if isinstance(getattr(enc, 'positions', None), nn.Parameter):
                        enc.positions.clamp_(0, 1)
                    if isinstance(getattr(enc, 'input_anchors', None), nn.Parameter):
                        enc.input_anchors.clamp_(0, 1)
            epoch_loss += loss.item()
            n_batches += 1

        do_eval = (epoch == 0 or
                   (epoch + 1) <= 100 and (epoch + 1) % 10 == 0 or
                   (epoch + 1) > 100 and (epoch + 1) % 100 == 0)
        if do_eval:
            model.eval()
            with torch.no_grad():
                preds = []
                for i in range(0, len(test_x), batch_size):
                    preds.append(model(test_x[i:i + batch_size]).argmax(1))
                preds = torch.cat(preds)
                acc = (preds == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0 or epoch == 0:
                elapsed = time.time() - t0
                log_print(f"  {log_prefix} ep={epoch+1:5d}: "
                          f"loss={epoch_loss/n_batches:.4f}, acc={acc:.4f}, "
                          f"best={best_acc:.4f}, time={elapsed:.0f}s")

    return {
        'final_acc': acc,
        'best_acc': best_acc,
        'n_params': n_params,
        'time_sec': time.time() - t0,
        'acc_history': acc_history,
    }


def main():
    log_print("=" * 60)
    log_print("Step 55C: 词序列聚合 — AG News 词向量序列")
    log_print("=" * 60)

    # 1. 加载数据
    log_print("\n--- 加载 GloVe + AG News 序列 ---")
    word2vec, vocab = load_glove(max_vocab=50000)
    train_x, train_y, test_x, test_y, class_names = load_agnews_sequences(
        word2vec, n_samples=5000, max_len=50
    )
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = 300
    n_classes = 4
    log_print(f"数据: train={train_x.shape}, test={test_x.shape}")
    # 实际词数统计
    actual_lens = (train_x.abs().sum(dim=-1) > 0).sum(dim=1).float()
    log_print(f"实际词数: mean={actual_lens.mean():.1f}, "
              f"median={actual_lens.median():.0f}, "
              f"min={actual_lens.min():.0f}, max={actual_lens.max():.0f}")

    # 2. 配置
    D_SPACE = 16
    N_PARTICLES = 32
    D_HIDDEN = 16
    N_EPOCHS = 2000  # 序列 forward 慢 50x，减少 epochs
    BATCH_SIZE = 64
    LR = 0.001
    SEED = 42

    enc_cfg = dict(n_particles=N_PARTICLES, d_hidden=D_HIDDEN, radius=0.3,
                   perception_radius=0.15, d_space=D_SPACE, seed=SEED)

    results = {}

    # 3. MDS anchors（用序列数据计算）
    log_print("\n--- 计算 MDS anchors ---")
    mds_anchors = compute_mds_anchors(train_x, d_space=D_SPACE)
    log_print(f"MDS anchors: {mds_anchors.shape}")
    grid_anchors = make_grid_anchors(d_in, D_SPACE)

    # 4. 序列粒子-grid
    log_print(f"\n{'='*50}")
    log_print("序列粒子-grid")
    torch.manual_seed(SEED)
    model = SequenceParticleClassifier(
        d_in=d_in, n_classes=n_classes, **enc_cfg,
        custom_anchors=grid_anchors, learnable_anchors=False
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['seq-particle-grid'] = train_and_eval_seq(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="grid")

    # 5. 序列粒子-MDS
    log_print(f"\n{'='*50}")
    log_print("序列粒子-MDS")
    torch.manual_seed(SEED)
    model = SequenceParticleClassifier(
        d_in=d_in, n_classes=n_classes, **enc_cfg,
        custom_anchors=mds_anchors, learnable_anchors=False
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['seq-particle-mds'] = train_and_eval_seq(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="mds")

    # 6. 序列粒子-learnable
    log_print(f"\n{'='*50}")
    log_print("序列粒子-learnable")
    torch.manual_seed(SEED)
    model = SequenceParticleClassifier(
        d_in=d_in, n_classes=n_classes, **enc_cfg,
        custom_anchors=mds_anchors, learnable_anchors=True
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['seq-particle-learnable'] = train_and_eval_seq(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="learn")

    # 7. 序列 MLP（匹配 fixed 参数量）
    log_print(f"\n{'='*50}")
    log_print("序列 MLP-fixed")
    target_fixed = results['seq-particle-grid']['n_params']
    h_fixed = find_mlp_hidden_seq(d_in, n_classes, target_fixed)
    torch.manual_seed(SEED)
    model = SequenceBaselineMLP(d_in, h_fixed, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model)} (h={h_fixed})")
    results['seq-mlp-fixed'] = train_and_eval_seq(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-f")

    # 8. 序列 MLP（匹配 learnable 参数量）
    log_print(f"\n{'='*50}")
    log_print("序列 MLP-learnable")
    target_learn = results['seq-particle-learnable']['n_params']
    h_learn = find_mlp_hidden_seq(d_in, n_classes, target_learn)
    torch.manual_seed(SEED)
    model = SequenceBaselineMLP(d_in, h_learn, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model)} (h={h_learn})")
    results['seq-mlp-learnable'] = train_and_eval_seq(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp-l")

    # 9. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'模型':<30} {'参数量':>8} {'最终精度':>10} {'最佳精度':>10} {'时间(s)':>10}")
    log_print("-" * 70)
    for name, r in results.items():
        log_print(f"{name:<30} {r['n_params']:>8} {r['final_acc']:>10.4f} "
                  f"{r['best_acc']:>10.4f} {r['time_sec']:>10.1f}")

    # 10. 与阶段 B 对比
    try:
        with open('devlog/log/step55b-sentence-classification.json', 'r') as f:
            b_data = json.load(f)
        log_print(f"\n--- 跨阶段对比 (B→C) ---")
        mapping = {
            'seq-particle-grid': 'particle-grid',
            'seq-particle-mds': 'particle-mds',
            'seq-particle-learnable': 'particle-learnable',
        }
        for c_name, b_name in mapping.items():
            b_acc = b_data['results'].get(b_name, {}).get('best_acc', 0)
            c_acc = results[c_name]['best_acc']
            log_print(f"  {b_name}: B={b_acc:.4f} → C={c_acc:.4f} ({(c_acc-b_acc)*100:+.1f}%)")
        log_print(f"\n  C > B = 粒子从词级别提取了比简单均值更好的表示")
        log_print(f"  C ≈ B = 粒子编码 ≈ 均值池化")
        log_print(f"  C < B = 序列处理引入了噪声")
    except FileNotFoundError:
        log_print("\n（阶段 B 结果未找到，跳过跨阶段对比）")

    # 11. JSON
    save_data = {
        'config': {
            'd_space': D_SPACE, 'n_particles': N_PARTICLES,
            'd_hidden': D_HIDDEN, 'n_epochs': N_EPOCHS,
            'max_len': 50, 'n_classes': n_classes,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step55c-sequence-classification.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nJSON → devlog/log/step55c-sequence-classification.json")

    # 12. 曲线
    plt.figure(figsize=(12, 6))
    colors_map = {
        'seq-particle-grid': '#d62728', 'seq-particle-mds': '#2ca02c',
        'seq-particle-learnable': '#1f77b4', 'seq-mlp-fixed': '#ff7f0e',
        'seq-mlp-learnable': '#9467bd',
    }
    for name, r in results.items():
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            plt.plot(epochs, accs, label=f"{name} ({r['n_params']}p, best={r['best_acc']:.3f})",
                     color=colors_map.get(name, '#333'), alpha=0.8)
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Step 55C: Sequence Classification — AG News Word Sequences')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step55c-sequence-curves.png', dpi=150)
    log_print(f"曲线 → devlog/log/step55c-sequence-curves.png")

    log_print(f"\n{'='*60}")
    log_print("Step 55C 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
