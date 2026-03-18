"""Step 51: 粒子 vs MLP — Fashion-MNIST 3000 epochs

在 Fashion-MNIST 上验证粒子方案的参数效率优势。
Fashion-MNIST 比 MNIST 更难（衣物 vs 数字），但同样 28×28 有空间结构。

配置与 Step 47 对齐：
- learnable-spatial: N=32, d=21, ~3266 参数
- mlp-matched: hidden=4, ~3210 参数
- mlp-reference: hidden=16, ~13002 参数
- 3000 epochs, batch=256, lr=0.001
"""
import sys
import os
import json
import logging
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/step51-particle-fashion.log'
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

def load_fashion_mnist():
    train_set = datasets.FashionMNIST('data', train=True, download=True)
    test_set = datasets.FashionMNIST('data', train=False, download=True)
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
                   n_epochs=3000, batch_size=256, lr=0.001,
                   clamp_positions=False):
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

            if clamp_positions and isinstance(getattr(model, 'positions', None), nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        # 评估间隔：前 100 epoch 每 10 次，之后每 100 次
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


# === 主函数 ===

def main():
    N_PARTICLES = 32
    D_HIDDEN = 21
    RADIUS = 0.3
    PERCEPTION_RADIUS = 0.15
    N_EPOCHS = 3000
    SEED = 42
    LR = 0.001
    MLP_HIDDEN_MATCH = 4
    MLP_HIDDEN_REF = 16

    log_print("=" * 70)
    log_print("Step 51: 粒子 vs MLP — Fashion-MNIST 3000 epochs")
    log_print("=" * 70)

    train_x, train_y, test_x, test_y = load_fashion_mnist()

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

    log_print(f"learnable-spatial: {p_params} params")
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
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, lr=LR, clamp_positions=True)

    # (2) MLP matched
    log_print("\n--- mlp-matched ---")
    torch.manual_seed(SEED)
    model = BaselineMLP(784, 10, MLP_HIDDEN_MATCH)
    results['mlp-matched'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, lr=LR)

    # (3) MLP reference
    log_print("\n--- mlp-reference ---")
    torch.manual_seed(SEED)
    model = BaselineMLP(784, 10, MLP_HIDDEN_REF)
    results['mlp-reference'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, lr=LR)

    # 汇总
    log_print(f"\n{'='*70}")
    log_print("Summary")
    log_print(f"{'='*70}")
    for name, r in results.items():
        log_print(f"  {name:20s}: acc={r['final_acc']:.4f}, "
                  f"params={r['n_params']}, time={r['time_sec']:.0f}s")

    ls = results['learnable-spatial']['final_acc']
    mm = results['mlp-matched']['final_acc']
    mr = results['mlp-reference']['final_acc']
    log_print(f"\n--- Key Comparisons ---")
    log_print(f"  particle vs mlp-matched: {ls:.4f} vs {mm:.4f} "
              f"({'+' if ls > mm else ''}{(ls-mm)*100:.1f}%)")
    log_print(f"  particle vs mlp-ref:     {ls:.4f} vs {mr:.4f} "
              f"({'+' if ls > mr else ''}{(ls-mr)*100:.1f}%)")

    # 保存
    save_data = {
        'config': {
            'dataset': 'Fashion-MNIST',
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'n_epochs': N_EPOCHS, 'seed': SEED,
        },
        'results': {k: {'final_acc': v['final_acc'], 'n_params': v['n_params'],
                        'time_sec': v['time_sec'], 'acc_history': v['acc_history']}
                    for k, v in results.items()},
    }
    json_path = 'devlog/log/step51-particle-fashion.json'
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

        fig, ax = plt.subplots(1, 1, figsize=(10, 6))
        style = {
            'learnable-spatial': ('#2ca02c', '-', 'o'),
            'mlp-matched':       ('#1f77b4', '--', '^'),
            'mlp-reference':     ('#9467bd', ':', 'D'),
        }
        for name, (color, ls, marker) in style.items():
            hist = results[name]['acc_history']
            epochs = [h[0] for h in hist]
            accs = [h[1] for h in hist]
            params = results[name]['n_params']
            ax.plot(epochs, accs, color=color, linestyle=ls, marker=marker,
                    markersize=4, label=f"{name} ({params}p)", alpha=0.8)

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Test Accuracy')
        ax.set_title('Particle vs MLP on Fashion-MNIST (3000 epochs)')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        fig.savefig('devlog/log/step51-particle-fashion.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/step51-particle-fashion.png")
    except ImportError:
        log_print("matplotlib unavailable")

    log_print(f"\n{'='*70}")
    log_print("Step 51 complete")
    log_print(f"{'='*70}")


if __name__ == '__main__':
    main()
