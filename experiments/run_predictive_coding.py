"""Step 57: 预测编码验证 — 局部预测误差学习 vs 全局反传

在 MNIST 上验证：粒子内部表示能否通过局部预测误差学习，
仅 readout 层使用全局标签信号。

方案：
- 每个粒子预测邻居粒子的激活值
- 内部权重（dim_proj, mp_layers, particle_embed, positions）用局部预测误差更新
- readout 层用 cross-entropy + 标签更新
- 两个优化器分离：local_optimizer + global_optimizer

对比：
1. backprop（基线）：全部参数用全局 cross-entropy 反传
2. predictive_coding：内部局部 + readout 全局
3. hybrid：local_loss + alpha * global_loss 联合

输出：
- devlog/log/step57-predictive-coding.log
- devlog/log/step57-predictive-coding.json
- devlog/log/step57-predictive-coding.png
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

# --- 设备 ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# --- 日志 ---
os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step57-predictive-coding.log'
logging.basicConfig(level=logging.INFO, format='%(message)s',
                    handlers=[logging.FileHandler(LOG_FILE, mode='w'),
                              logging.StreamHandler(sys.stdout)])
log = logging.getLogger(__name__)


def log_print(msg: str) -> None:
    log.info(msg)
    for h in log.handlers:
        h.flush()


log_print(f"Device: {DEVICE}")


# === 数据 ===

def load_mnist():
    from torchvision import datasets
    train_set = datasets.MNIST('data', train=True, download=True)
    test_set = datasets.MNIST('data', train=False, download=True)
    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)
    return train_x, train_y, test_x, test_y


# === 粒子模型（带预测编码支持）===

def make_grid_anchors(d_in: int) -> torch.Tensor:
    n_side = int(math.ceil(math.sqrt(d_in)))
    gy, gx = torch.meshgrid(
        torch.linspace(0, 1, n_side),
        torch.linspace(0, 1, n_side), indexing='ij')
    return torch.stack([gx.flatten(), gy.flatten()], dim=1)[:d_in]


class PredictiveCodingParticle(nn.Module):
    """粒子分类器 + 预测编码机制。

    新增：每个粒子有一个 predictor 预测邻居的激活值。
    local_loss = 所有粒子对之间的预测误差平方和。
    """

    def __init__(self, d_in: int = 784, n_classes: int = 10,
                 n_particles: int = 32, d_hidden: int = 16,
                 radius: float = 0.3, perception_radius: float = 0.15,
                 seed: int = 42):
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.perception_radius = perception_radius

        rng = torch.Generator().manual_seed(seed)

        # 粒子位置
        self.positions = nn.Parameter(
            torch.rand(n_particles, 2, generator=rng).clone())

        # 输入锚点（像素网格，固定）
        self.register_buffer('input_anchors', make_grid_anchors(d_in))

        # 内部参数（局部学习目标）
        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)
        self.dim_proj = nn.Linear(1, d_hidden)
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(2)
        ])

        # 预测器：每个粒子预测邻居的激活值
        # 共享权重（所有粒子用同一个 predictor）
        self.predictor = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
        )

        # readout（全局学习目标）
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

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """返回 (logits, local_loss)。

        local_loss = 粒子间预测误差，用于局部学习。
        """
        # 感知
        x_per_dim = x.unsqueeze(-1)
        dim_features = self.dim_proj(x_per_dim)
        pw = self._get_perception_weights()
        h = torch.einsum('nd,bde->bne', pw, dim_features)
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

        # 预测编码 loss：每个粒子预测邻居的 h
        # h: (B, N, d_hidden)
        # predicted: (B, N, d_hidden) — 每个粒子对自己 h 的预测值
        h_pred = self.predictor(h)  # (B, N, d_hidden)
        # 实际邻居的加权平均 h
        h_neighbor_actual = torch.matmul(adj_norm, h)  # (B, N, d_hidden)
        # 预测误差
        pred_error = (h_pred - h_neighbor_actual.detach()) ** 2
        # 按邻接权重加权，只对有连接的粒子算误差
        # 对 batch 和粒子取平均
        local_loss = pred_error.mean()

        # readout
        out = h.mean(dim=1)
        logits = self.readout(out)

        return logits, local_loss

    def get_internal_params(self) -> list:
        """内部参数（局部学习）。"""
        params = [self.positions, self.particle_embed]
        params += list(self.dim_proj.parameters())
        params += list(self.mp_layers.parameters())
        params += list(self.predictor.parameters())
        return params

    def get_readout_params(self) -> list:
        """readout 参数（全局学习）。"""
        return list(self.readout.parameters())


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# === 训练方式 ===

def train_backprop(model, train_x, train_y, test_x, test_y,
                   n_epochs=2000, batch_size=256, lr=0.001):
    """基线：全局反传。"""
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
            logits, _ = model(train_x[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.positions.clamp_(0, 1)
            epoch_loss += loss.item()
            n_batches += 1

        if epoch == 0 or (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x)[0].argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0 or epoch == 0:
                log_print(f"  backprop ep={epoch+1:5d}: loss={epoch_loss/n_batches:.4f}, "
                          f"acc={acc:.4f}, best={best_acc:.4f}")

    return {'best_acc': best_acc, 'final_acc': acc, 'time_sec': time.time() - t0,
            'acc_history': acc_history, 'n_params': count_params(model)}


def train_predictive_coding(model, train_x, train_y, test_x, test_y,
                            n_epochs=2000, batch_size=256, lr=0.001):
    """纯预测编码：内部参数用局部误差，readout 用全局标签。"""
    local_optimizer = torch.optim.Adam(model.get_internal_params(), lr=lr)
    global_optimizer = torch.optim.Adam(model.get_readout_params(), lr=lr)
    acc_history = []
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_local_loss = 0.0
        epoch_global_loss = 0.0
        n_batches = 0

        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            logits, local_loss = model(train_x[idx])

            # Step 1: 局部学习 — 内部参数用预测误差
            local_optimizer.zero_grad()
            local_loss.backward(retain_graph=True)
            local_optimizer.step()

            # Step 2: 全局学习 — 仅 readout 用标签
            global_loss = F.cross_entropy(logits.detach(), train_y[idx])
            # 需要重新 forward readout（因为 logits 已 detach）
            model.eval()
            with torch.no_grad():
                logits2, _ = model(train_x[idx])
            model.train()
            # 实际上需要让梯度只流过 readout
            # 更简洁的做法：用 h.detach() 过 readout
            h_detached = self._get_h_detached(model, train_x[idx])
            logits_readout = model.readout(h_detached)
            global_loss = F.cross_entropy(logits_readout, train_y[idx])
            global_optimizer.zero_grad()
            global_loss.backward()
            global_optimizer.step()

            with torch.no_grad():
                model.positions.clamp_(0, 1)

            epoch_local_loss += local_loss.item()
            epoch_global_loss += global_loss.item()
            n_batches += 1

        if epoch == 0 or (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x)[0].argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0 or epoch == 0:
                log_print(f"  pred_code ep={epoch+1:5d}: local={epoch_local_loss/n_batches:.4f}, "
                          f"global={epoch_global_loss/n_batches:.4f}, acc={acc:.4f}, best={best_acc:.4f}")

    return {'best_acc': best_acc, 'final_acc': acc, 'time_sec': time.time() - t0,
            'acc_history': acc_history, 'n_params': count_params(model)}


def train_hybrid(model, train_x, train_y, test_x, test_y,
                 n_epochs=2000, batch_size=256, lr=0.001, alpha=0.1):
    """混合：local_loss + alpha * global_loss 联合训练全部参数。"""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    acc_history = []
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_local = 0.0
        epoch_global = 0.0
        n_batches = 0

        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            logits, local_loss = model(train_x[idx])
            global_loss = F.cross_entropy(logits, train_y[idx])
            total_loss = local_loss + alpha * global_loss

            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
            with torch.no_grad():
                model.positions.clamp_(0, 1)

            epoch_local += local_loss.item()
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
                log_print(f"  hybrid ep={epoch+1:5d}: local={epoch_local/n_batches:.4f}, "
                          f"global={epoch_global/n_batches:.4f}, acc={acc:.4f}, best={best_acc:.4f}")

    return {'best_acc': best_acc, 'final_acc': acc, 'time_sec': time.time() - t0,
            'acc_history': acc_history, 'n_params': count_params(model)}


def train_local_only(model, train_x, train_y, test_x, test_y,
                     n_epochs=2000, batch_size=256, lr=0.001):
    """纯局部：内部参数用预测误差，readout 用 detached h + 标签。

    关键：反传不会穿过 readout 回到内部参数。
    """
    local_optimizer = torch.optim.Adam(model.get_internal_params(), lr=lr)
    global_optimizer = torch.optim.Adam(model.get_readout_params(), lr=lr)
    acc_history = []
    best_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_local = 0.0
        epoch_global = 0.0
        n_batches = 0

        for i in range(0, len(train_x), batch_size):
            idx = perm[i:i + batch_size]
            bx, by = train_x[idx], train_y[idx]

            # Forward
            logits, local_loss = model(bx)

            # Step 1: 内部参数 — 仅用局部预测误差
            local_optimizer.zero_grad()
            local_loss.backward()
            local_optimizer.step()

            # Step 2: readout — 用 detached h + 标签
            # 重新 forward 获取 h（已更新内部参数后）
            with torch.no_grad():
                x_per_dim = bx.unsqueeze(-1)
                dim_features = model.dim_proj(x_per_dim)
                pw = model._get_perception_weights()
                h = torch.einsum('nd,bde->bne', pw, dim_features)
                h = h + model.particle_embed.unsqueeze(0)
                h = F.relu(h)
                adj = model._get_adjacency()
                degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
                adj_norm = adj / degree
                for mp_layer in model.mp_layers:
                    neighbor_h = torch.matmul(adj_norm, h)
                    combined = torch.cat([h, neighbor_h], dim=-1)
                    h = F.relu(mp_layer(combined))
                h_mean = h.mean(dim=1)  # (B, d_hidden)

            # h_mean 是 detached 的，梯度不会回到内部参数
            logits_readout = model.readout(h_mean)
            global_loss = F.cross_entropy(logits_readout, by)
            global_optimizer.zero_grad()
            global_loss.backward()
            global_optimizer.step()

            with torch.no_grad():
                model.positions.clamp_(0, 1)

            epoch_local += local_loss.item()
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
                log_print(f"  local ep={epoch+1:5d}: local={epoch_local/n_batches:.4f}, "
                          f"global={epoch_global/n_batches:.4f}, acc={acc:.4f}, best={best_acc:.4f}")

    return {'best_acc': best_acc, 'final_acc': acc, 'time_sec': time.time() - t0,
            'acc_history': acc_history, 'n_params': count_params(model)}


# === 主实验 ===

def main():
    log_print("=" * 60)
    log_print("Step 57: 预测编码验证 — 局部预测误差 vs 全局反传")
    log_print("=" * 60)

    train_x, train_y, test_x, test_y = load_mnist()
    log_print(f"MNIST: train={train_x.shape}, test={test_x.shape}")

    N_EPOCHS = 2000
    SEED = 42
    results = {}

    # 1. 基线：全局反传
    log_print(f"\n{'='*50}")
    log_print("1. 基线：全局反传")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model_bp = PredictiveCodingParticle(seed=SEED).to(DEVICE)
    log_print(f"参数量: {count_params(model_bp)}")
    results['backprop'] = train_backprop(
        model_bp, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS)

    # 2. 纯局部：内部预测误差 + readout detached
    log_print(f"\n{'='*50}")
    log_print("2. 纯局部学习（预测编码）")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model_local = PredictiveCodingParticle(seed=SEED).to(DEVICE)
    results['local_only'] = train_local_only(
        model_local, train_x, train_y, test_x, test_y, n_epochs=N_EPOCHS)

    # 3. 混合：local + 0.1 * global
    log_print(f"\n{'='*50}")
    log_print("3. 混合：local + 0.1 * global")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model_hybrid = PredictiveCodingParticle(seed=SEED).to(DEVICE)
    results['hybrid_0.1'] = train_hybrid(
        model_hybrid, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, alpha=0.1)

    # 4. 混合：local + 1.0 * global
    log_print(f"\n{'='*50}")
    log_print("4. 混合：local + 1.0 * global")
    log_print(f"{'='*50}")
    torch.manual_seed(SEED)
    model_hybrid2 = PredictiveCodingParticle(seed=SEED).to(DEVICE)
    results['hybrid_1.0'] = train_hybrid(
        model_hybrid2, train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, alpha=1.0)

    # 5. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'方法':<20} {'最佳精度':>10} {'最终精度':>10} {'时间(s)':>10}")
    log_print("-" * 55)
    for name, r in results.items():
        log_print(f"{name:<20} {r['best_acc']:>10.4f} {r['final_acc']:>10.4f} {r['time_sec']:>10.1f}")

    log_print(f"\n关键比较:")
    bp_acc = results['backprop']['best_acc']
    local_acc = results['local_only']['best_acc']
    log_print(f"  全局反传: {bp_acc:.4f}")
    log_print(f"  纯局部:   {local_acc:.4f} ({(local_acc-bp_acc)*100:+.1f}%)")
    if local_acc > 0.80:
        log_print(f"  → 预测编码验证成功！局部学习可行（>80%）")
    elif local_acc > 0.50:
        log_print(f"  → 预测编码部分有效，但远不如反传")
    else:
        log_print(f"  → 预测编码失败，局部信号不足以学习有用表示")

    # 6. JSON
    save_data = {
        'config': {'n_epochs': N_EPOCHS, 'n_particles': 32, 'd_hidden': 16},
        'results': {k: {kk: vv for kk, vv in v.items() if kk != 'acc_history'}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
    }
    with open('devlog/log/step57-predictive-coding.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nJSON → devlog/log/step57-predictive-coding.json")

    # 7. 曲线
    plt.figure(figsize=(12, 6))
    colors = {'backprop': '#1f77b4', 'local_only': '#d62728',
              'hybrid_0.1': '#2ca02c', 'hybrid_1.0': '#ff7f0e'}
    for name, r in results.items():
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            plt.plot(epochs, accs, label=f"{name} (best={r['best_acc']:.3f})",
                     color=colors.get(name, '#333'), alpha=0.8)
    plt.axhline(y=0.80, color='gray', linestyle=':', alpha=0.5, label='80% 基准线')
    plt.xlabel('Epoch')
    plt.ylabel('Test Accuracy')
    plt.title('Step 57: Predictive Coding vs Backprop on MNIST')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('devlog/log/step57-predictive-coding.png', dpi=150)
    log_print(f"曲线 → devlog/log/step57-predictive-coding.png")

    log_print(f"\n{'='*60}")
    log_print("Step 57 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
