"""粒子 vs MLP — MNIST 快速验证

1 seed, 10 epochs, 看趋势。
MNIST d_in=784, 局部感知 = 每个粒子看一个 patch。
"""
import sys
import os
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/v6-particle-mnist-quick.log'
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
    """局部感知粒子网络 for MNIST。

    784 维输入映射到 2D 空间（28×28 像素网格归一化到 [0,1]²）。
    每个粒子根据位置感知附近像素。
    """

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

        # 粒子位置
        init_pos = torch.rand(n_particles, 2, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        # 像素锚点：28×28 像素映射到 [0,1]² 网格
        gy, gx = torch.meshgrid(
            torch.linspace(0, 1, 28), torch.linspace(0, 1, 28), indexing='ij')
        anchors = torch.stack([gx.flatten(), gy.flatten()], dim=1)  # (784, 2)
        self.register_buffer('input_anchors', anchors)

        # 粒子嵌入
        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)

        # 输入投影
        self.dim_proj = nn.Linear(1, d_hidden)

        # 消息传递
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(n_mp_rounds)
        ])

        # 分类头
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, n_classes),
        )

    def _get_perception_weights(self) -> torch.Tensor:
        """(N, 784) 感知权重。"""
        pos = self.positions
        anchors = self.input_anchors
        diff = pos.unsqueeze(1) - anchors.unsqueeze(0)  # (N, 784, 2)
        dist = torch.norm(diff + 1e-8, dim=-1)  # (N, 784)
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
        """x: (batch, 784) -> (batch, n_classes)"""
        # 每维投影
        x_per_dim = x.unsqueeze(-1)  # (batch, 784, 1)
        dim_features = self.dim_proj(x_per_dim)  # (batch, 784, d_hidden)

        # 感知加权
        pw = self._get_perception_weights()  # (N, 784)
        h = torch.einsum('nd,bde->bne', pw, dim_features)  # (batch, N, d_hidden)
        h = h + self.particle_embed.unsqueeze(0)
        h = F.relu(h)

        # 消息传递
        adj = self._get_adjacency()
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj_norm = adj / degree

        for mp_layer in self.mp_layers:
            neighbor_h = torch.matmul(adj_norm, h)
            combined = torch.cat([h, neighbor_h], dim=-1)
            h = F.relu(mp_layer(combined))

        # 分类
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
                   n_epochs=10, batch_size=256, lr=0.001):
    import time
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    n_params = sum(p.numel() for p in model.parameters())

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

        # 每 epoch 测试
        model.eval()
        with torch.no_grad():
            logits = model(test_x)
            pred = logits.argmax(dim=1)
            acc = (pred == test_y).float().mean().item()
        elapsed = time.time() - t0
        log_print(f"    epoch {epoch+1}: loss={epoch_loss/n_batches:.4f}, "
                  f"acc={acc:.4f}, time={elapsed:.1f}s")

    total_time = time.time() - t0
    return {
        'final_acc': acc,
        'n_params': n_params,
        'time_sec': total_time,
    }


# === 主函数 ===

def main():
    N_PARTICLES = 32
    D_HIDDEN = 16
    RADIUS = 0.3
    PERCEPTION_RADIUS = 0.15  # 像素密集，需要更小的感知半径
    N_EPOCHS = 10
    SEED = 42
    LR = 0.001

    log_print("=" * 70)
    log_print("粒子 vs MLP — MNIST 快速验证")
    log_print("=" * 70)

    train_x, train_y, test_x, test_y = load_mnist()
    log_print(f"MNIST: train={len(train_x)}, test={len(test_x)}")

    # 参数量计算
    torch.manual_seed(SEED)
    ref = ParticleMNIST(N_PARTICLES, D_HIDDEN, 10, RADIUS,
                        learnable_pos=True, seed=SEED,
                        perception_radius=PERCEPTION_RADIUS)
    particle_params = sum(p.numel() for p in ref.parameters())

    # MLP: 匹配参数量
    # 784*h + h + h*h + h + h*10 + 10 = h² + 795h + 10
    # 解 h² + 795h + 10 ≈ particle_params
    import math
    a, b, c = 1, 795, 10 - particle_params
    mlp_h = int((-b + math.sqrt(b * b - 4 * a * c)) / (2 * a))
    mlp_h = max(mlp_h, 4)

    ref_mlp = BaselineMLP(784, 10, mlp_h)
    mlp_params = sum(p.numel() for p in ref_mlp.parameters())

    log_print(f"Particle params: {particle_params} (N={N_PARTICLES}, d_h={D_HIDDEN})")
    log_print(f"MLP params: {mlp_params} (hidden={mlp_h})")
    log_print(f"N_EPOCHS={N_EPOCHS}")
    log_print("")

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

    # (3) MLP
    log_print("\n--- mlp ---")
    torch.manual_seed(SEED)
    model = BaselineMLP(784, 10, mlp_h)
    results['mlp'] = train_and_eval(
        model, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS, lr=LR)

    # 汇总
    log_print(f"\n{'='*70}")
    log_print("Summary")
    log_print(f"{'='*70}")
    for name, r in results.items():
        log_print(f"  {name:20s}: acc={r['final_acc']:.4f}, "
                  f"params={r['n_params']}, time={r['time_sec']:.1f}s")

    # 保存
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN,
            'n_epochs': N_EPOCHS, 'seed': SEED,
            'perception_radius': PERCEPTION_RADIUS,
        },
        'results': {k: {kk: vv for kk, vv in v.items()}
                    for k, v in results.items()},
    }
    with open('devlog/log/v6-particle-mnist-quick.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/v6-particle-mnist-quick.json")


if __name__ == '__main__':
    main()
