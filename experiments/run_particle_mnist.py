"""粒子 vs MLP — MNIST 参数对齐 + 100 epochs

上次快速验证的问题：参数不对齐（粒子 2106 vs MLP 3210）。
本次调整粒子 d_hidden=21 使参数接近（~3250 vs ~3210）。
100 epochs 给粒子足够收敛时间。

额外加一个 MLP-large (hidden=16, ~13K params) 作为参考上界。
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
LOG_PATH = 'devlog/log/v6-particle-mnist.log'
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

        # 像素锚点：28×28 → [0,1]²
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


# === MLP ===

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

def train_and_eval(model, train_x, train_y, test_x, test_y,
                   n_epochs=100, batch_size=256, lr=0.001):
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

            if isinstance(getattr(model, 'positions', None), nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        # 每 100 epoch 测试（2000 轮用更大间隔）
        if (epoch + 1) % 100 == 0 or epoch == 0 or (epoch + 1) in [10, 50]:
            model.eval()
            with torch.no_grad():
                logits = model(test_x)
                pred = logits.argmax(dim=1)
                acc = (pred == test_y).float().mean().item()
            acc_history.append((epoch + 1, acc))
            elapsed = time.time() - t0
            log_print(f"    epoch {epoch+1:3d}: loss={epoch_loss/n_batches:.4f}, "
                      f"acc={acc:.4f}, time={elapsed:.0f}s")

    total_time = time.time() - t0
    return {
        'final_acc': acc,
        'n_params': n_params,
        'time_sec': total_time,
        'acc_history': acc_history,
    }


# === 主函数 ===

def main():
    N_PARTICLES = 32
    D_HIDDEN = 21  # 调整使参数量匹配 MLP hidden=4
    RADIUS = 0.3
    PERCEPTION_RADIUS = 0.15
    N_EPOCHS = 2000
    SEED = 42
    LR = 0.001
    MLP_HIDDEN_MATCH = 4   # 参数匹配
    MLP_HIDDEN_REF = 16    # 参考上界

    log_print("=" * 70)
    log_print("粒子 vs MLP — MNIST 参数对齐 + 2000 epochs")
    log_print("=" * 70)

    train_x, train_y, test_x, test_y = load_mnist()

    # 参数量验证
    torch.manual_seed(SEED)
    ref_p = ParticleMNIST(N_PARTICLES, D_HIDDEN, 10, RADIUS,
                          learnable_pos=True, seed=SEED,
                          perception_radius=PERCEPTION_RADIUS)
    p_params = sum(p.numel() for p in ref_p.parameters())

    ref_m = BaselineMLP(784, 10, MLP_HIDDEN_MATCH)
    m_params = sum(p.numel() for p in ref_m.parameters())

    ref_m2 = BaselineMLP(784, 10, MLP_HIDDEN_REF)
    m2_params = sum(p.numel() for p in ref_m2.parameters())

    log_print(f"learnable-spatial: {p_params} params (N={N_PARTICLES}, d_h={D_HIDDEN})")
    log_print(f"mlp-matched:       {m_params} params (hidden={MLP_HIDDEN_MATCH})")
    log_print(f"mlp-reference:     {m2_params} params (hidden={MLP_HIDDEN_REF})")
    log_print(f"N_EPOCHS={N_EPOCHS}\n")

    results = {}

    # (1) learnable-spatial
    log_print("--- learnable-spatial ---")
    torch.manual_seed(SEED)
    model = ParticleMNIST(N_PARTICLES, D_HIDDEN, 10, RADIUS,
                          learnable_pos=True, seed=SEED,
                          perception_radius=PERCEPTION_RADIUS)
    results['learnable-spatial'] = train_and_eval(
        model, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS, lr=LR)

    # (2) fixed-spatial
    log_print("\n--- fixed-spatial ---")
    torch.manual_seed(SEED)
    model = ParticleMNIST(N_PARTICLES, D_HIDDEN, 10, RADIUS,
                          learnable_pos=False, seed=SEED,
                          perception_radius=PERCEPTION_RADIUS)
    results['fixed-spatial'] = train_and_eval(
        model, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS, lr=LR)

    # (3) MLP matched
    log_print("\n--- mlp-matched ---")
    torch.manual_seed(SEED)
    model = BaselineMLP(784, 10, MLP_HIDDEN_MATCH)
    results['mlp-matched'] = train_and_eval(
        model, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS, lr=LR)

    # (4) MLP reference
    log_print("\n--- mlp-reference ---")
    torch.manual_seed(SEED)
    model = BaselineMLP(784, 10, MLP_HIDDEN_REF)
    results['mlp-reference'] = train_and_eval(
        model, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS, lr=LR)

    # 汇总
    log_print(f"\n{'='*70}")
    log_print("Summary (100 epochs)")
    log_print(f"{'='*70}")
    for name, r in results.items():
        log_print(f"  {name:20s}: acc={r['final_acc']:.4f}, "
                  f"params={r['n_params']}, time={r['time_sec']:.0f}s")

    # 关键对比
    log_print(f"\n--- Key Comparisons ---")
    ls = results['learnable-spatial']['final_acc']
    fs = results['fixed-spatial']['final_acc']
    mm = results['mlp-matched']['final_acc']
    mr = results['mlp-reference']['final_acc']
    log_print(f"  learnable vs mlp-matched: {ls:.4f} vs {mm:.4f} "
              f"({'particle wins' if ls > mm else 'mlp wins'})")
    log_print(f"  learnable vs fixed:       {ls:.4f} vs {fs:.4f} "
              f"(self-org gain: {(ls-fs)*100:+.1f}%)")
    log_print(f"  mlp-reference (upper):    {mr:.4f} ({m2_params} params)")

    # 保存
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'n_epochs': N_EPOCHS, 'seed': SEED,
        },
        'results': {k: {'final_acc': v['final_acc'], 'n_params': v['n_params'],
                        'time_sec': v['time_sec'], 'acc_history': v['acc_history']}
                    for k, v in results.items()},
    }
    with open('devlog/log/v6-particle-mnist.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/v6-particle-mnist.json")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        style = {
            'learnable-spatial': ('#2ca02c', '-', 'o'),
            'fixed-spatial':     ('#ff7f0e', '-.', 's'),
            'mlp-matched':       ('#1f77b4', '--', '^'),
            'mlp-reference':     ('#9467bd', ':', 'D'),
        }
        for name, (color, ls, marker) in style.items():
            hist = results[name]['acc_history']
            epochs = [h[0] for h in hist]
            accs = [h[1] for h in hist]
            params = results[name]['n_params']
            ax.plot(epochs, accs, color=color, linestyle=ls, marker=marker,
                    markersize=5, label=f"{name} ({params}p)", alpha=0.8)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('Particle vs MLP on MNIST (parameter-aligned)')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)

        fig.tight_layout()
        fig.savefig('devlog/log/v6-particle-mnist.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/v6-particle-mnist.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
