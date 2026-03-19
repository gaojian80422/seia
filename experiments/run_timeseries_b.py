"""Step 56B: Spoken Digits MFCC 分类 — 粒子 2D-grid(时频) vs random vs MLP

13 MFCC × 20 帧 = 260D 展平，10 类数字。
2D-grid anchor 按时间×频率排列，利用时频双轴局部性。

输出：
- devlog/log/step56b-mfcc-classification.log
- devlog/log/step56b-mfcc-classification.json
- devlog/log/step56b-mfcc-curves.png
"""
import sys
import os
import glob
import json
import time
import math
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step56b-mfcc-classification.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


# === 模型（与 run_timeseries_a.py 相同）===

def make_grid_anchors(d_in: int, d_space: int = 2) -> torch.Tensor:
    if d_space == 1:
        return torch.linspace(0, 1, d_in).unsqueeze(1)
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
    model.eval()
    with torch.no_grad():
        train_pred = model(train_x).argmax(dim=1)
        train_acc = (train_pred == train_y).float().mean().item()
    return {
        'final_acc': acc, 'best_acc': best_acc, 'train_acc': train_acc,
        'n_params': n_params, 'time_sec': time.time() - t0,
        'acc_history': acc_history,
    }


# === 数据加载 ===

def load_fsdd_mfcc(data_dir='data/fsdd/recordings', n_mfcc=13, max_frames=20):
    """加载 FSDD 并提取 MFCC，展平为 (n_mfcc × max_frames) 向量。"""
    mfcc_transform = torchaudio.transforms.MFCC(
        sample_rate=8000, n_mfcc=n_mfcc,
        melkwargs={'n_fft': 512, 'hop_length': 160}
    )

    all_x, all_y = [], []
    frame_lengths = []
    for wav_path in sorted(glob.glob(f'{data_dir}/*.wav')):
        filename = os.path.basename(wav_path)
        digit = int(filename.split('_')[0])

        waveform, sr = torchaudio.load(wav_path)
        if sr != 8000:
            waveform = torchaudio.functional.resample(waveform, sr, 8000)

        mfcc = mfcc_transform(waveform).squeeze(0)  # (n_mfcc, n_frames)
        n_frames = mfcc.shape[1]
        frame_lengths.append(n_frames)

        if n_frames >= max_frames:
            mfcc = mfcc[:, :max_frames]
        else:
            pad = torch.zeros(n_mfcc, max_frames - n_frames)
            mfcc = torch.cat([mfcc, pad], dim=1)

        # 展平：帧优先 → (max_frames, n_mfcc) → (max_frames * n_mfcc,)
        flat = mfcc.T.reshape(-1)
        all_x.append(flat)
        all_y.append(digit)

    all_x = torch.stack(all_x)
    all_y = torch.tensor(all_y, dtype=torch.long)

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

    log_print(f"MFCC 帧数统计: mean={np.mean(frame_lengths):.1f}, "
              f"median={np.median(frame_lengths):.0f}, "
              f"min={min(frame_lengths)}, max={max(frame_lengths)}")
    log_print(f"截断/填充到 {max_frames} 帧 → {n_mfcc * max_frames}D")

    return all_x[train_idx], all_y[train_idx], all_x[test_idx], all_y[test_idx]


def make_2d_grid_time_freq(n_frames: int, n_mfcc: int) -> torch.Tensor:
    """时间×频率 2D 网格 anchor。展平顺序与数据一致（帧优先）。"""
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_frames),   # 时间轴
        torch.linspace(0, 1, n_mfcc),     # 频率轴
        indexing='ij')
    return torch.stack([gy.flatten(), gx.flatten()], dim=1)


# === 主实验 ===

def main():
    log_print("=" * 60)
    log_print("Step 56B: Spoken Digits MFCC — 粒子 2D-grid(时频) vs random vs MLP")
    log_print("=" * 60)

    # 1. 加载数据
    log_print("\n--- 加载 FSDD MFCC ---")
    N_MFCC, MAX_FRAMES = 13, 20
    train_x, train_y, test_x, test_y = load_fsdd_mfcc(
        n_mfcc=N_MFCC, max_frames=MAX_FRAMES
    )
    train_x, train_y = train_x.to(DEVICE), train_y.to(DEVICE)
    test_x, test_y = test_x.to(DEVICE), test_y.to(DEVICE)

    d_in = train_x.shape[1]  # 260
    n_classes = 10
    log_print(f"数据: train={train_x.shape}, test={test_x.shape}")
    for c in range(n_classes):
        log_print(f"  数字 {c}: train={int((train_y==c).sum())}, test={int((test_y==c).sum())}")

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

    # 4. 粒子 2D-grid (时频网格)
    log_print(f"\n{'='*50}")
    log_print(f"粒子 2D-grid (时频 {MAX_FRAMES}×{N_MFCC})")
    log_print(f"{'='*50}")
    anchors_tf = make_2d_grid_time_freq(MAX_FRAMES, N_MFCC)
    torch.manual_seed(SEED)
    model = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=2, seed=SEED, custom_anchors=anchors_tf
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['particle-2d-grid'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="2d-grid")

    # 5. 粒子 random-grid
    log_print(f"\n{'='*50}")
    log_print("粒子 random-grid")
    log_print(f"{'='*50}")
    rng_anchor = torch.Generator().manual_seed(12345)
    anchors_rand = torch.rand(d_in, 2, generator=rng_anchor)
    torch.manual_seed(SEED)
    model = ParticleClassifier(
        d_in=d_in, n_classes=n_classes, n_particles=N_PARTICLES,
        d_hidden=D_HIDDEN, radius=0.3, perception_radius=0.15,
        d_space=2, seed=SEED, custom_anchors=anchors_rand
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['particle-random'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR,
        clamp_positions=True, log_prefix="random")

    # 6. MLP 基线
    log_print(f"\n{'='*50}")
    log_print("MLP 基线")
    log_print(f"{'='*50}")
    target_params = results['particle-2d-grid']['n_params']
    h = find_mlp_hidden_1layer(d_in, n_classes, target_params)
    torch.manual_seed(SEED)
    model = BaselineMLP1Layer(d_in, h, n_classes).to(DEVICE)
    log_print(f"参数量: {count_params(model)} (h={h})")
    results['mlp'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, batch_size=BATCH_SIZE, lr=LR, log_prefix="mlp")

    # 7. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'模型':<25} {'参数量':>8} {'测试精度':>10} {'最佳精度':>10} {'训练精度':>10} {'时间(s)':>10}")
    log_print("-" * 75)
    log_print(f"{'KNN(k=5)':<25} {'—':>8} {knn_acc:>10.4f} {'—':>10} {'—':>10} {'—':>10}")
    for name, r in results.items():
        log_print(f"{name:<25} {r['n_params']:>8} {r['final_acc']:>10.4f} "
                  f"{r['best_acc']:>10.4f} {r['train_acc']:>10.4f} {r['time_sec']:>10.1f}")

    # 核心比较
    grid_acc = results['particle-2d-grid']['best_acc']
    rand_acc = results['particle-random']['best_acc']
    mlp_acc = results['mlp']['best_acc']
    log_print(f"\n核心比较:")
    log_print(f"  2D-grid vs random: {(grid_acc-rand_acc)*100:+.1f}%")
    log_print(f"  2D-grid vs MLP:    {(grid_acc-mlp_acc)*100:+.1f}%")
    if grid_acc > rand_acc + 0.02:
        log_print(f"  → 时频局部性假设成立（2D-grid 显著优于 random）")
    elif abs(grid_acc - rand_acc) <= 0.02:
        log_print(f"  → 2D-grid ≈ random（差异不显著）")
    else:
        log_print(f"  → 2D-grid 不如 random")

    # 8. JSON
    save_data = {
        'knn_acc': knn_acc,
        'config': {
            'd_in': d_in, 'n_classes': n_classes,
            'n_mfcc': N_MFCC, 'max_frames': MAX_FRAMES,
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'n_epochs': N_EPOCHS,
        },
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step56b-mfcc-classification.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nJSON → devlog/log/step56b-mfcc-classification.json")

    # 9. 曲线
    plt.figure(figsize=(12, 6))
    colors_map = {'particle-2d-grid': '#1f77b4', 'particle-random': '#d62728', 'mlp': '#ff7f0e'}
    for name, r in results.items():
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            plt.plot(epochs, accs, label=f"{name} ({r['n_params']}p, best={r['best_acc']:.3f})",
                     color=colors_map.get(name, '#333'), alpha=0.8)
    plt.axhline(y=knn_acc, color='gray', linestyle=':', label=f'KNN={knn_acc:.3f}')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Step 56B: Spoken Digits MFCC — 2D-grid(time×freq) vs Random vs MLP')
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step56b-mfcc-curves.png', dpi=150)
    log_print(f"曲线 → devlog/log/step56b-mfcc-curves.png")

    log_print(f"\n{'='*60}")
    log_print("Step 56B 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
