"""MLP vs GNN × fixed vs growing 对比

核心问题：GNN 结构 + 生长 是否比简单 MLP + 生长 更好？
如果 growing_gnn ≈ growing_mlp，消息传递没有额外价值。

四组对照：
(a) fixed MLP
(b) growing MLP（加神经元）
(c) fixed GNN
(d) growing GNN
"""
import sys
import os
import json
import logging
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import _knn_edges_with_weights, MessagePassLayer
from torchvision import datasets, transforms

# 日志
os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/v6-mlp-vs-gnn.log'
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


def load_mnist(data_dir='data'):
    train_set = datasets.MNIST(data_dir, train=True, download=False)
    test_set = datasets.MNIST(data_dir, train=False, download=False)
    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)
    return train_x, train_y, test_x, test_y


# === MLP 模型 ===

class FixedMLP(nn.Module):
    """固定大小 MLP。hidden_size 对标 GNN 的 n_nodes * d_hidden。"""

    def __init__(self, d_in: int, n_classes: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class GrowingMLP(nn.Module):
    """可生长 MLP：隐藏层宽度按需增加。

    从 init_hidden 开始，每次生长增加 grow_step 个神经元。
    通过 mask 实现：始终分配 max_hidden 大小，但只用前 n_active 个。
    """

    def __init__(self, d_in: int, n_classes: int, init_hidden: int,
                 max_hidden: int, grow_step: int = 16,
                 check_interval: int = 200, improve_threshold: float = 0.01):
        super().__init__()
        self.max_hidden = max_hidden
        self.grow_step = grow_step
        self.check_interval = check_interval
        self.improve_threshold = improve_threshold

        self.fc1 = nn.Linear(d_in, max_hidden)
        self.fc2 = nn.Linear(max_hidden, max_hidden)
        self.fc3 = nn.Linear(max_hidden, n_classes)

        self._n_active = init_hidden
        self._recent_losses = []
        self._step = 0
        self.growth_history = []

    @property
    def n_active(self):
        return self._n_active

    def forward(self, x):
        h = F.relu(self.fc1(x))[:self._n_active]
        # 填充零（未激活的神经元不参与）
        if self._n_active < self.max_hidden:
            h = F.pad(h, (0, self.max_hidden - self._n_active))
        h = F.relu(self.fc2(h))[:self._n_active]
        if self._n_active < self.max_hidden:
            h = F.pad(h, (0, self.max_hidden - self._n_active))
        return self.fc3(h)

    def step_and_maybe_grow(self, loss_val: float) -> bool:
        self._step += 1
        self._recent_losses.append(loss_val)

        if self._step % self.check_interval != 0:
            return False
        if self._n_active >= self.max_hidden:
            self._recent_losses = []
            return False

        losses = self._recent_losses
        half = len(losses) // 2
        if half < 10:
            self._recent_losses = []
            return False

        first_half = sum(losses[:half]) / half
        second_half = sum(losses[half:]) / (len(losses) - half)
        improvement = (first_half - second_half) / (first_half + 1e-8)
        self._recent_losses = []

        if improvement < self.improve_threshold:
            self._n_active = min(self._n_active + self.grow_step, self.max_hidden)
            self.growth_history.append((self._step, self._n_active))
            return True
        return False


# === GNN 模型（从 run_mnist_growing.py 复用） ===

class FixedGNN(nn.Module):
    def __init__(self, d_in, n_classes, d_hidden, n_nodes, k_neighbors, seed=42):
        super().__init__()
        self.d_hidden = d_hidden
        self.n_nodes = n_nodes
        self.input_proj = nn.Linear(d_in, d_hidden)
        self.mp1 = MessagePassLayer(d_hidden)
        self.mp2 = MessagePassLayer(d_hidden)
        self.readout = nn.Linear(d_hidden, n_classes)
        rng = torch.Generator().manual_seed(seed)
        pos = torch.randn(n_nodes, 3, generator=rng)
        edge_index, _ = _knn_edges_with_weights(pos, min(k_neighbors, n_nodes - 1))
        self.register_buffer('pos', pos)
        self.register_buffer('edge_index', edge_index)

    def forward(self, x):
        h = self.input_proj(x).unsqueeze(0).expand(self.n_nodes, -1)
        h = self.mp1(h, self.edge_index)
        h = self.mp2(h, self.edge_index)
        return self.readout(h.mean(dim=0))


class GrowingGNN(nn.Module):
    def __init__(self, d_in, n_classes, d_hidden, n_init, max_nodes,
                 k_neighbors, seed=42, check_interval=200, improve_threshold=0.01):
        super().__init__()
        self.d_hidden = d_hidden
        self.k = k_neighbors
        self.max_nodes = max_nodes
        self.check_interval = check_interval
        self.improve_threshold = improve_threshold
        self.input_proj = nn.Linear(d_in, d_hidden)
        self.mp1 = MessagePassLayer(d_hidden)
        self.mp2 = MessagePassLayer(d_hidden)
        self.readout = nn.Linear(d_hidden, n_classes)
        rng = torch.Generator().manual_seed(seed)
        self.register_buffer('all_pos', torch.randn(max_nodes, 3, generator=rng))
        self._n_active = n_init
        self._recent_losses = []
        self._step = 0
        self.growth_history = []

    @property
    def n_active(self):
        return self._n_active

    def forward(self, x):
        pos = self.all_pos[:self._n_active]
        k = min(self.k, self._n_active - 1)
        if k == 0:
            h = self.input_proj(x).unsqueeze(0)
            return self.readout(h.squeeze(0))
        edge_index, _ = _knn_edges_with_weights(pos, k)
        h = self.input_proj(x).unsqueeze(0).expand(self._n_active, -1)
        h = self.mp1(h, edge_index)
        h = self.mp2(h, edge_index)
        return self.readout(h.mean(dim=0))

    def step_and_maybe_grow(self, loss_val: float) -> bool:
        self._step += 1
        self._recent_losses.append(loss_val)
        if self._step % self.check_interval != 0:
            return False
        if self._n_active >= self.max_nodes:
            self._recent_losses = []
            return False
        losses = self._recent_losses
        half = len(losses) // 2
        if half < 10:
            self._recent_losses = []
            return False
        first_half = sum(losses[:half]) / half
        second_half = sum(losses[half:]) / (len(losses) - half)
        improvement = (first_half - second_half) / (first_half + 1e-8)
        self._recent_losses = []
        if improvement < self.improve_threshold:
            self._n_active += 1
            self.growth_history.append((self._step, self._n_active))
            return True
        return False


# === 实验 ===

def run_experiment(model, model_name, train_x, train_y, test_x, test_y,
                   phases, phase_samples, lr, is_growing):
    """通用训练循环。"""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    all_losses = []
    phase_accs = {}

    for phase_idx, n_classes in enumerate(phases):
        mask = train_y < n_classes
        phase_x, phase_y = train_x[mask], train_y[mask]
        perm = torch.randperm(len(phase_x))[:phase_samples]
        px, py = phase_x[perm], phase_y[perm]

        for i in range(phase_samples):
            optimizer.zero_grad()
            logits = model(px[i])
            loss = F.cross_entropy(logits, py[i])
            loss.backward()
            optimizer.step()
            all_losses.append(loss.item())

            if is_growing:
                grew = model.step_and_maybe_grow(loss.item())
                if grew:
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        # 评估
        test_mask = test_y < n_classes
        tx, ty = test_x[test_mask], test_y[test_mask]
        total_eval = min(1000, len(tx))
        correct = 0
        with torch.no_grad():
            for j in range(total_eval):
                logits = model(tx[j])
                pred = logits[:n_classes].argmax()
                if pred == ty[j]:
                    correct += 1
        acc = correct / total_eval
        phase_accs[f'{n_classes}cls'] = acc

        n_info = ""
        if is_growing:
            n_info = f", active={model.n_active}"
        log_print(f"    {model_name} Phase{phase_idx+1}({n_classes}cls): "
                  f"acc={acc:.3f}{n_info}")

    # 参数量
    n_params = sum(p.numel() for p in model.parameters())

    return {
        'losses': all_losses,
        'phase_accs': phase_accs,
        'n_params': n_params,
    }


def main():
    train_x, train_y, test_x, test_y = load_mnist()

    phases = [2, 4, 7, 10]
    phase_samples = 2000
    lr = 0.001
    N_SEEDS = 3

    # 参数量对齐：GNN 12节点×32hidden = 384 有效维度
    # MLP hidden_size 取 192（两层各 192，总参数近似）
    GNN_NODES = 12
    GNN_HIDDEN = 32
    MLP_HIDDEN = 192  # 对标 GNN 总参数量
    MLP_INIT = 32     # growing MLP 起始

    results = {
        'fixed_mlp': [], 'growing_mlp': [],
        'fixed_gnn': [], 'growing_gnn': [],
    }

    for seed in range(N_SEEDS):
        log_print(f"\n=== seed={seed} ===")
        torch.manual_seed(seed)

        # (a) fixed MLP
        model = FixedMLP(784, 10, MLP_HIDDEN)
        r = run_experiment(model, 'fixed_mlp', train_x, train_y,
                          test_x, test_y, phases, phase_samples, lr, False)
        results['fixed_mlp'].append(r)

        # (b) growing MLP
        model = GrowingMLP(784, 10, MLP_INIT, MLP_HIDDEN, grow_step=16,
                          check_interval=200, improve_threshold=0.01)
        r = run_experiment(model, 'growing_mlp', train_x, train_y,
                          test_x, test_y, phases, phase_samples, lr, True)
        results['growing_mlp'].append(r)

        # (c) fixed GNN
        model = FixedGNN(784, 10, GNN_HIDDEN, GNN_NODES, 3, seed)
        r = run_experiment(model, 'fixed_gnn', train_x, train_y,
                          test_x, test_y, phases, phase_samples, lr, False)
        results['fixed_gnn'].append(r)

        # (d) growing GNN
        model = GrowingGNN(784, 10, GNN_HIDDEN, 2, GNN_NODES, 3, seed,
                          check_interval=200, improve_threshold=0.01)
        r = run_experiment(model, 'growing_gnn', train_x, train_y,
                          test_x, test_y, phases, phase_samples, lr, True)
        results['growing_gnn'].append(r)

    # 保存
    save = {}
    for name, runs in results.items():
        save[name] = [{'phase_accs': r['phase_accs'], 'n_params': r['n_params']}
                      for r in runs]
    with open('devlog/log/v6-mlp-vs-gnn.json', 'w') as f:
        json.dump(save, f, indent=2)

    # 汇总
    log_print(f"\n{'='*80}")
    log_print("MLP vs GNN × fixed vs growing")
    log_print(f"{'='*80}")
    line = f"{'Model':<16} {'Params':>8}"
    for nc in [2, 4, 7, 10]:
        line += f"  {nc}cls{'':>5}"
    log_print(line)
    log_print("-" * 80)

    for name in ['fixed_mlp', 'growing_mlp', 'fixed_gnn', 'growing_gnn']:
        runs = results[name]
        params = runs[0]['n_params']
        line = f"{name:<16} {params:>8}"
        for nc in [2, 4, 7, 10]:
            acc = np.mean([r['phase_accs'][f'{nc}cls'] for r in runs])
            line += f"  {acc:>8.3f}"
        log_print(line)

    # 关键对比
    log_print(f"\n--- Key Comparisons ---")
    for nc in [10]:
        gmlp = np.mean([r['phase_accs'][f'{nc}cls'] for r in results['growing_mlp']])
        ggnn = np.mean([r['phase_accs'][f'{nc}cls'] for r in results['growing_gnn']])
        fmlp = np.mean([r['phase_accs'][f'{nc}cls'] for r in results['fixed_mlp']])
        fgnn = np.mean([r['phase_accs'][f'{nc}cls'] for r in results['fixed_gnn']])
        log_print(f"{nc}cls: fixed_mlp={fmlp:.3f} growing_mlp={gmlp:.3f} "
                  f"fixed_gnn={fgnn:.3f} growing_gnn={ggnn:.3f}")
        log_print(f"  GNN vs MLP (fixed):  {(fgnn-fmlp)*100:+.1f}%")
        log_print(f"  GNN vs MLP (growing): {(ggnn-gmlp)*100:+.1f}%")
        log_print(f"  Growing vs Fixed (MLP): {(gmlp-fmlp)*100:+.1f}%")
        log_print(f"  Growing vs Fixed (GNN): {(ggnn-fgnn)*100:+.1f}%")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 1, figsize=(8, 5))
        x = np.arange(4)
        w = 0.2
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        for i, name in enumerate(['fixed_mlp', 'growing_mlp', 'fixed_gnn', 'growing_gnn']):
            accs = [np.mean([r['phase_accs'][f'{nc}cls'] for r in results[name]])
                    for nc in [2, 4, 7, 10]]
            ax.bar(x + i * w, accs, w, label=name, color=colors[i])
        ax.set_xticks(x + 1.5 * w)
        ax.set_xticklabels(['2cls', '4cls', '7cls', '10cls'])
        ax.set_ylabel('Accuracy')
        ax.set_title('MLP vs GNN x Fixed vs Growing (MNIST)')
        ax.legend(fontsize=8)
        ax.set_ylim(0.7, 1.0)

        fig.tight_layout()
        fig.savefig('devlog/log/v6-mlp-vs-gnn.png', dpi=150, bbox_inches='tight')
        log_print("\nPlot -> devlog/log/v6-mlp-vs-gnn.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
