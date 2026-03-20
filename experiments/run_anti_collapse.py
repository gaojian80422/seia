"""Step 58: 反坍缩预测编码 — variance reg + stop-gradient

解决 Step 57 发现的 trivial solution 问题。
三种反坍缩策略在纯局部学习上的效果。

策略：
1. variance_reg: 惩罚 h 在 batch 内方差过低
2. stop_grad: predictor 预测 sg(h_neighbor)，encoder 不从预测 loss 获得梯度
3. combined: variance_reg + stop_grad
4. 对照：Step 57 的 hybrid α=0.1（已知可行的基线）

输出：
- devlog/log/step58-anti-collapse.log
- devlog/log/step58-anti-collapse.json
- devlog/log/step58-anti-collapse.png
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
LOG_FILE = 'devlog/log/step58-anti-collapse.log'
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


def make_grid_anchors(d_in: int) -> torch.Tensor:
    n_side = int(math.ceil(math.sqrt(d_in)))
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_side),
        torch.linspace(0, 1, n_side), indexing='ij')
    return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]


class AntiCollapseParticle(nn.Module):
    """粒子模型 + 预测编码 + 反坍缩机制。"""

    def __init__(self, d_in=784, n_classes=10, n_particles=32, d_hidden=16,
                 radius=0.3, perception_radius=0.15, seed=42):
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.perception_radius = perception_radius

        rng = torch.Generator().manual_seed(seed)
        self.positions = nn.Parameter(
            torch.rand(n_particles, 2, generator=rng).clone())
        self.register_buffer('input_anchors', make_grid_anchors(d_in))
        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)
        self.dim_proj = nn.Linear(1, d_hidden)
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(2)])
        self.predictor = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden))
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden), nn.ReLU(),
            nn.Linear(d_hidden, n_classes))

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

    def encode(self, x):
        """返回粒子级表示 h: (B, N, d_hidden)。"""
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
        return h, adj_norm

    def forward(self, x):
        h, adj_norm = self.encode(x)
        logits = self.readout(h.mean(dim=1))
        return logits, h, adj_norm

    def get_internal_params(self):
        params = [self.positions, self.particle_embed]
        params += list(self.dim_proj.parameters())
        params += list(self.mp_layers.parameters())
        params += list(self.predictor.parameters())
        return params

    def get_readout_params(self):
        return list(self.readout.parameters())


def compute_prediction_loss(model, h, adj_norm, use_stop_grad=False):
    """粒子间预测误差。"""
    h_pred = model.predictor(h)  # (B, N, d)
    h_target = torch.matmul(adj_norm, h)  # (B, N, d)
    if use_stop_grad:
        h_target = h_target.detach()
    return ((h_pred - h_target) ** 2).mean()


def compute_variance_loss(h, threshold=1.0):
    """VICReg 风格：惩罚 h 在 batch 维度上方差过低。

    h: (B, N, d_hidden)
    对每个粒子的每个 hidden 维度，计算 batch 内标准差。
    如果 std < threshold，产生惩罚。
    """
    std = h.std(dim=0)  # (N, d_hidden)
    var_loss = F.relu(threshold - std).mean()
    return var_loss


def compute_covariance_loss(h):
    """VICReg 风格：去相关不同 hidden 维度。

    h: (B, N, d_hidden) → 对每个粒子，计算 d_hidden 维度间的协方差矩阵，
    惩罚对角线以外的元素。
    """
    B, N, D = h.shape
    # 对 batch 维度中心化
    h_centered = h - h.mean(dim=0, keepdim=True)  # (B, N, D)
    # 对每个粒子计算协方差
    # (B, N, D) → (N, D, D)
    cov = torch.einsum('bnd,bne->nde', h_centered, h_centered) / (B - 1)
    # 惩罚非对角元素
    off_diag = cov - torch.diagonal(cov, dim1=1, dim2=2).diag_embed()
    return (off_diag ** 2).mean()


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def train_local_with_strategy(model, train_x, train_y, test_x, test_y,
                              strategy='variance_reg', n_epochs=2000,
                              batch_size=256, lr=0.001,
                              var_weight=1.0, cov_weight=0.1):
    """纯局部学习 + 反坍缩策略。

    内部参数只用局部 loss 更新（不经过 readout 反传）。
    readout 用 detached h + 标签更新。
    """
    local_optimizer = torch.optim.Adam(model.get_internal_params(), lr=lr)
    global_optimizer = torch.optim.Adam(model.get_readout_params(), lr=lr)
    acc_history = []
    best_acc = 0.0
    t0 = time.time()

    use_stop_grad = strategy in ('stop_grad', 'combined')
    use_variance = strategy in ('variance_reg', 'combined')

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_pred = 0.0
        epoch_var = 0.0
        epoch_global = 0.0
        n_batches = 0

        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            bx, by = train_x[idx], train_y[idx]

            # Forward
            logits, h, adj_norm = model(bx)

            # 局部 loss
            pred_loss = compute_prediction_loss(model, h, adj_norm,
                                                use_stop_grad=use_stop_grad)
            local_loss = pred_loss

            if use_variance:
                var_loss = compute_variance_loss(h, threshold=1.0)
                cov_loss = compute_covariance_loss(h)
                local_loss = pred_loss + var_weight * var_loss + cov_weight * cov_loss
                epoch_var += var_loss.item()

            # 更新内部参数
            local_optimizer.zero_grad()
            local_loss.backward()
            local_optimizer.step()

            # readout: 用 detached h
            with torch.no_grad():
                _, h_new, _ = model(bx)
                h_mean = h_new.mean(dim=1)
            logits_ro = model.readout(h_mean)
            global_loss = F.cross_entropy(logits_ro, by)
            global_optimizer.zero_grad()
            global_loss.backward()
            global_optimizer.step()

            with torch.no_grad():
                model.positions.clamp_(0, 1)

            epoch_pred += pred_loss.item()
            epoch_global += global_loss.item()
            n_batches += 1

        if epoch == 0 or (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x)[0].argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0 or epoch == 0:
                var_str = f", var={epoch_var/n_batches:.4f}" if use_variance else ""
                log_print(f"  {strategy} ep={epoch+1:5d}: pred={epoch_pred/n_batches:.4f}"
                          f"{var_str}, global={epoch_global/n_batches:.4f}, "
                          f"acc={acc:.4f}, best={best_acc:.4f}")

    return {
        'best_acc': best_acc, 'final_acc': acc,
        'time_sec': time.time() - t0, 'acc_history': acc_history,
        'n_params': count_params(model),
    }


def train_hybrid_baseline(model, train_x, train_y, test_x, test_y,
                           n_epochs=2000, batch_size=256, lr=0.001, alpha=0.1):
    """对照：Step 57 的 hybrid 方案。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    acc_history = []
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            logits, h, adj_norm = model(train_x[idx])
            pred_loss = compute_prediction_loss(model, h, adj_norm)
            global_loss = F.cross_entropy(logits, train_y[idx])
            total = pred_loss + alpha * global_loss
            optimizer.zero_grad()
            total.backward()
            optimizer.step()
            with torch.no_grad():
                model.positions.clamp_(0, 1)
            epoch_loss += total.item()
            n_batches += 1

        if epoch == 0 or (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x)[0].argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0 or epoch == 0:
                log_print(f"  hybrid ep={epoch+1:5d}: loss={epoch_loss/n_batches:.4f}, "
                          f"acc={acc:.4f}, best={best_acc:.4f}")

    return {
        'best_acc': best_acc, 'final_acc': acc,
        'time_sec': time.time() - t0, 'acc_history': acc_history,
        'n_params': count_params(model),
    }


def main():
    log_print("=" * 60)
    log_print("Step 58: 反坍缩预测编码")
    log_print("=" * 60)

    train_x, train_y, test_x, test_y = load_mnist()
    N_EPOCHS = 2000
    SEED = 42
    results = {}

    # 1. 对照：hybrid α=0.1
    log_print(f"\n{'='*50}")
    log_print("1. 对照: hybrid α=0.1（Step 57 基线）")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = AntiCollapseParticle(seed=SEED).to(DEVICE)
    log_print(f"参数量: {count_params(model)}")
    results['hybrid_0.1'] = train_hybrid_baseline(
        model, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS, alpha=0.1)

    # 2. 纯局部 + variance reg
    log_print(f"\n{'='*50}")
    log_print("2. 纯局部 + variance reg")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = AntiCollapseParticle(seed=SEED).to(DEVICE)
    results['variance_reg'] = train_local_with_strategy(
        model, train_x, train_y, test_x, test_y,
        strategy='variance_reg', n_epochs=N_EPOCHS)

    # 3. 纯局部 + stop-gradient
    log_print(f"\n{'='*50}")
    log_print("3. 纯局部 + stop-gradient")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = AntiCollapseParticle(seed=SEED).to(DEVICE)
    results['stop_grad'] = train_local_with_strategy(
        model, train_x, train_y, test_x, test_y,
        strategy='stop_grad', n_epochs=N_EPOCHS)

    # 4. 纯局部 + combined（variance + stop-grad）
    log_print(f"\n{'='*50}")
    log_print("4. 纯局部 + combined")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model = AntiCollapseParticle(seed=SEED).to(DEVICE)
    results['combined'] = train_local_with_strategy(
        model, train_x, train_y, test_x, test_y,
        strategy='combined', n_epochs=N_EPOCHS)

    # 5. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'方法':<20} {'最佳精度':>10} {'最终精度':>10} {'时间(s)':>10}")
    log_print("-" * 55)
    for name, r in results.items():
        log_print(f"{name:<20} {r['best_acc']:>10.4f} {r['final_acc']:>10.4f} {r['time_sec']:>10.1f}")

    log_print(f"\n对照（Step 57）:")
    log_print(f"  纯局部（无反坍缩）: 27.0%")
    log_print(f"  hybrid α=0.1:       {results['hybrid_0.1']['best_acc']:.4f}")

    best_local = max(results[k]['best_acc'] for k in ['variance_reg', 'stop_grad', 'combined'])
    log_print(f"\n纯局部最佳（反坍缩后）: {best_local:.4f}")
    if best_local > 0.80:
        log_print(f"  → 反坍缩成功！纯局部学习可行（>80%）")
    elif best_local > 0.50:
        log_print(f"  → 部分有效，需进一步改进")
    else:
        log_print(f"  → 反坍缩策略不足，需要更强的约束")

    # JSON
    save_data = {
        'config': {'n_epochs': N_EPOCHS, 'n_particles': 32, 'd_hidden': 16},
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step58-anti-collapse.json', 'w') as f:
        json.dump(save_data, f, indent=2)

    # 曲线
    plt.figure(figsize=(12, 6))
    colors = {'hybrid_0.1': '#ff7f0e', 'variance_reg': '#1f77b4',
              'stop_grad': '#2ca02c', 'combined': '#d62728'}
    for name, r in results.items():
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            plt.plot(epochs, accs, label=f"{name} (best={r['best_acc']:.3f})",
                     color=colors.get(name, '#333'), alpha=0.8)
    plt.axhline(y=0.27, color='gray', linestyle=':', alpha=0.5, label='Step57 local (27%)')
    plt.axhline(y=0.80, color='black', linestyle='--', alpha=0.3, label='80% target')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Step 58: Anti-Collapse Predictive Coding')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step58-anti-collapse.png', dpi=150)

    log_print(f"\nJSON → devlog/log/step58-anti-collapse.json")
    log_print(f"曲线 → devlog/log/step58-anti-collapse.png")
    log_print(f"\n{'='*60}")
    log_print("Step 58 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
