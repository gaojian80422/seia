"""Step 59: 粒子训练速度优化 — 稀疏感知 + 网格初始化 + 两阶段学习率

三项优化组合：
A. 稀疏感知 top-K：每个粒子只关注最近的 K 个输入特征（而非 softmax 全连接）
B. 位置网格初始化：粒子初始位置按均匀网格排列（而非随机）
C. 两阶段学习率：前 200ep 位置 lr×5 加速重组，之后正常 lr

对比：
1. baseline: 原始粒子（随机位置，全连接感知，统一 lr）
2. optimized: A+B+C 全部优化
3. 各项 ablation

在 MNIST 上对比收敛速度和最终精度。

输出：
- devlog/log/step59-speed-optimize.log
- devlog/log/step59-speed-optimize.json
- devlog/log/step59-speed-optimize.png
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

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step59-speed-optimize.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


def load_mnist():
    from torchvision import datasets
    train_set = datasets.MNIST('data', train=True, download=True)
    test_set = datasets.MNIST('data', train=False, download=True)
    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)
    return train_x, train_y, test_x, test_y


# === 优化版粒子模型 ===

def make_grid_anchors(d_in: int) -> torch.Tensor:
    n_side = int(math.ceil(math.sqrt(d_in)))
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_side),
        torch.linspace(0, 1, n_side), indexing='ij')
    return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]


def make_grid_positions(n_particles: int) -> torch.Tensor:
    """优化B：粒子初始位置按均匀网格排列。"""
    n_side = int(math.ceil(math.sqrt(n_particles)))
    gy, gx = torch.meshgrid(
        torch.linspace(0.05, 0.95, n_side),
        torch.linspace(0.05, 0.95, n_side), indexing='ij')
    pos = torch.stack([gx.flatten(), gy.flatten()], dim=1)[:n_particles]
    return pos


class FastParticleClassifier(nn.Module):
    """优化版粒子分类器。

    优化 A: 稀疏感知 top-K（每个粒子只关注最近 K 个输入）
    优化 B: 网格初始化（可选）
    """

    def __init__(self, d_in: int = 784, n_classes: int = 10,
                 n_particles: int = 32, d_hidden: int = 16,
                 radius: float = 0.3, perception_radius: float = 0.15,
                 seed: int = 42,
                 top_k: int = 0,  # 0 = 不使用稀疏感知（原始 softmax）
                 grid_init: bool = False):  # True = 网格初始化
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.perception_radius = perception_radius
        self.top_k = top_k

        rng = torch.Generator().manual_seed(seed)

        # 优化 B: 位置初始化
        if grid_init:
            init_pos = make_grid_positions(n_particles)
        else:
            init_pos = torch.rand(n_particles, 2, generator=rng)
        self.positions = nn.Parameter(init_pos.clone())

        self.register_buffer('input_anchors', make_grid_anchors(d_in))

        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)
        self.dim_proj = nn.Linear(1, d_hidden)
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(2)])
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, n_classes))

    def _get_perception_weights(self) -> torch.Tensor:
        """感知权重，支持 top-K 稀疏化。"""
        diff = self.positions.unsqueeze(1) - self.input_anchors.unsqueeze(0)
        dist = torch.norm(diff + 1e-8, dim=-1)  # (N, d_in)
        temperature = self.perception_radius * 0.3

        if self.top_k > 0 and self.top_k < dist.shape[1]:
            # 稀疏感知：只保留最近的 K 个，其余设为 -inf
            _, top_indices = dist.topk(self.top_k, dim=1, largest=False)
            mask = torch.zeros_like(dist, dtype=torch.bool)
            mask.scatter_(1, top_indices, True)
            dist_masked = dist.clone()
            dist_masked[~mask] = float('inf')
            return torch.softmax(-dist_masked / temperature, dim=1)
        else:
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
        return self.readout(h.mean(dim=1))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_and_eval(model, train_x, train_y, test_x, test_y,
                   n_epochs=2000, batch_size=256, lr=0.001,
                   two_stage_lr=False, pos_lr_mult=5.0, phase1_epochs=200,
                   log_prefix=""):
    """训练循环，支持两阶段学习率（优化C）。"""

    if two_stage_lr:
        # 位置参数用更大 lr
        pos_params = [model.positions]
        other_params = [p for n, p in model.named_parameters() if n != 'positions']
        optimizer = torch.optim.Adam([
            {'params': pos_params, 'lr': lr * pos_lr_mult},
            {'params': other_params, 'lr': lr},
        ])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_train = len(train_x)
    n_params = count_params(model)
    acc_history = []
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        # 优化 C: 两阶段学习率切换
        if two_stage_lr and epoch == phase1_epochs:
            # Phase 2: 降低位置学习率
            for pg in optimizer.param_groups:
                pg['lr'] = lr
            log_print(f"  [{log_prefix}] Phase 2 开始: 位置 lr 从 {lr*pos_lr_mult} 降到 {lr}")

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
            with torch.no_grad():
                model.positions.clamp_(0, 1)
            epoch_loss += loss.item()
            n_batches += 1

        # 评估频率：前 100ep 每 10ep，之后每 50ep
        do_eval = (epoch == 0 or
                   (epoch + 1) <= 100 and (epoch + 1) % 10 == 0 or
                   (epoch + 1) > 100 and (epoch + 1) % 50 == 0)
        if do_eval:
            model.eval()
            with torch.no_grad():
                pred = model(test_x).argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            elapsed = time.time() - t0
            if (epoch + 1) % 200 == 0 or epoch == 0:
                log_print(f"  {log_prefix} ep={epoch+1:5d}: loss={epoch_loss/n_batches:.4f}, "
                          f"acc={acc:.4f}, best={best_acc:.4f}, time={elapsed:.0f}s")

    total_time = time.time() - t0
    return {
        'best_acc': best_acc, 'final_acc': acc, 'n_params': n_params,
        'time_sec': total_time, 'acc_history': acc_history,
        'time_per_epoch': total_time / n_epochs,
    }


def main():
    log_print("=" * 60)
    log_print("Step 59: 粒子训练速度优化 A+B+C")
    log_print("=" * 60)

    train_x, train_y, test_x, test_y = load_mnist()
    SEED = 42
    # 跑更少 epoch 来公平比较收敛速度
    N_EPOCHS = 500
    results = {}

    # 1. 基线：原始粒子（随机位置，全连接，统一 lr）
    log_print(f"\n{'='*50}")
    log_print("1. 基线（原始粒子）")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = FastParticleClassifier(
        seed=SEED, top_k=0, grid_init=False
    ).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['baseline'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, two_stage_lr=False, log_prefix="baseline")

    # 2. 只优化 A: 稀疏感知 top-K=50
    log_print(f"\n{'='*50}")
    log_print("2. 优化 A: top-K=50 稀疏感知")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = FastParticleClassifier(
        seed=SEED, top_k=50, grid_init=False
    ).to(DEVICE)
    results['topk50'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, two_stage_lr=False, log_prefix="topk50")

    # 3. 只优化 B: 网格初始化
    log_print(f"\n{'='*50}")
    log_print("3. 优化 B: 网格初始化")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = FastParticleClassifier(
        seed=SEED, top_k=0, grid_init=True
    ).to(DEVICE)
    results['grid_init'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, two_stage_lr=False, log_prefix="grid_init")

    # 4. 只优化 C: 两阶段学习率
    log_print(f"\n{'='*50}")
    log_print("4. 优化 C: 两阶段 lr（前200ep 位置lr×5）")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = FastParticleClassifier(
        seed=SEED, top_k=0, grid_init=False
    ).to(DEVICE)
    results['two_stage_lr'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, two_stage_lr=True, log_prefix="2stage")

    # 5. A+B+C 全部组合
    log_print(f"\n{'='*50}")
    log_print("5. 全部优化: top-K=50 + 网格初始化 + 两阶段 lr")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = FastParticleClassifier(
        seed=SEED, top_k=50, grid_init=True
    ).to(DEVICE)
    results['all_optimized'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, two_stage_lr=True, log_prefix="all_opt")

    # 6. A+B+C 跑 2000ep 看最终精度
    log_print(f"\n{'='*50}")
    log_print("6. 全部优化 2000ep（最终精度对比）")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = FastParticleClassifier(
        seed=SEED, top_k=50, grid_init=True
    ).to(DEVICE)
    results['all_opt_2000'] = train_and_eval(
        model, train_x, train_y, test_x, test_y,
        n_epochs=2000, two_stage_lr=True, log_prefix="all2000")

    # 7. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总（500ep 对比）:")
    log_print(f"{'方法':<25} {'500ep精度':>10} {'最佳精度':>10} {'时间(s)':>10} {'每ep(s)':>8}")
    log_print("-" * 65)
    for name in ['baseline', 'topk50', 'grid_init', 'two_stage_lr', 'all_optimized']:
        r = results[name]
        log_print(f"{name:<25} {r['final_acc']:>10.4f} {r['best_acc']:>10.4f} "
                  f"{r['time_sec']:>10.1f} {r['time_per_epoch']:>8.3f}")

    log_print(f"\n2000ep 最终精度:")
    r = results['all_opt_2000']
    log_print(f"  all_optimized 2000ep: {r['best_acc']:.4f} ({r['time_sec']:.0f}s)")
    log_print(f"  (参考: Step 47 原始粒子 2000ep: 94.7%, ~6500s)")

    # 加速比
    base_time = results['baseline']['time_sec']
    opt_time = results['all_optimized']['time_sec']
    base_acc = results['baseline']['best_acc']
    opt_acc = results['all_optimized']['best_acc']
    log_print(f"\n加速分析（500ep）:")
    log_print(f"  基线: {base_acc:.4f} in {base_time:.0f}s")
    log_print(f"  优化: {opt_acc:.4f} in {opt_time:.0f}s")
    log_print(f"  时间加速: {base_time/opt_time:.2f}x")
    log_print(f"  精度变化: {(opt_acc-base_acc)*100:+.1f}%")

    # 找到基线达到某精度的时间 vs 优化达到同精度的时间
    target_acc = 0.85
    def find_time_to_acc(acc_history, target):
        for ep, acc in acc_history:
            if acc >= target:
                return ep
        return None

    base_ep = find_time_to_acc(results['baseline']['acc_history'], target_acc)
    opt_ep = find_time_to_acc(results['all_optimized']['acc_history'], target_acc)
    if base_ep and opt_ep:
        log_print(f"\n  达到 {target_acc*100:.0f}% 所需 epoch: 基线={base_ep}, 优化={opt_ep} ({base_ep/opt_ep:.1f}x)")

    target_acc = 0.90
    base_ep = find_time_to_acc(results['baseline']['acc_history'], target_acc)
    opt_ep = find_time_to_acc(results['all_optimized']['acc_history'], target_acc)
    if base_ep and opt_ep:
        log_print(f"  达到 {target_acc*100:.0f}% 所需 epoch: 基线={base_ep}, 优化={opt_ep} ({base_ep/opt_ep:.1f}x)")

    # JSON
    save_data = {
        'config': {'n_particles': 32, 'd_hidden': 16},
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step59-speed-optimize.json', 'w') as f:
        json.dump(save_data, f, indent=2)

    # 曲线：按时间绘制（而非 epoch）
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：按 epoch
    ax = axes[0]
    colors = {'baseline': '#d62728', 'topk50': '#ff7f0e', 'grid_init': '#2ca02c',
              'two_stage_lr': '#9467bd', 'all_optimized': '#1f77b4'}
    for name in ['baseline', 'topk50', 'grid_init', 'two_stage_lr', 'all_optimized']:
        r = results[name]
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            ax.plot(epochs, accs, label=f"{name} (best={r['best_acc']:.3f})",
                    color=colors.get(name, '#333'), alpha=0.8)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Convergence by Epoch (500ep)')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # 右图：按时间
    ax = axes[1]
    for name in ['baseline', 'topk50', 'grid_init', 'two_stage_lr', 'all_optimized']:
        r = results[name]
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            tpe = r['time_per_epoch']
            times = [ep * tpe for ep in epochs]
            ax.plot(times, accs, label=f"{name} (best={r['best_acc']:.3f})",
                    color=colors.get(name, '#333'), alpha=0.8)
    ax.set_xlabel('Time (seconds)')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Convergence by Wall Time (500ep)')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('devlog/log/step59-speed-optimize.png', dpi=150)

    log_print(f"\nJSON → devlog/log/step59-speed-optimize.json")
    log_print(f"曲线 → devlog/log/step59-speed-optimize.png")
    log_print(f"\n{'='*60}")
    log_print("Step 59 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
