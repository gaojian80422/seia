"""MNIST 渐进生长验证

渐进任务：先学 2 类(0-1)，再学 4 类(0-3)，再 7 类(0-6)，最后 10 类(0-9)。
对比：fixed-small / fixed-large / growing
"""
import sys
import os
import json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import _knn_edges_with_weights, MessagePassLayer
from torchvision import datasets, transforms

# 日志：同时输出到 stdout 和文件
os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/v6-mnist-growing.log'
logging.basicConfig(
    level=logging.INFO,
    format='%(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH, mode='w'),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger(__name__)


def log_print(msg: str):
    """同时输出到 stdout 和日志文件，立即 flush。"""
    log.info(msg)
    for h in log.handlers:
        h.flush()


DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
log_print(f"Device: {DEVICE}")
log_print(f"Log file: {LOG_PATH}")


def load_mnist(data_dir='data'):
    """加载 MNIST 到 GPU。"""
    train_set = datasets.MNIST(data_dir, train=True, download=False)
    test_set = datasets.MNIST(data_dir, train=False, download=False)

    train_x = train_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    train_y = train_set.targets.to(DEVICE)
    test_x = test_set.data.float().view(-1, 784).to(DEVICE) / 255.0
    test_y = test_set.targets.to(DEVICE)

    return train_x, train_y, test_x, test_y


class ClassificationGNN(nn.Module):
    """分类版固定 GNN。pos 和 edge_index 用 register_buffer 保证跟随设备。"""

    def __init__(self, d_in: int, n_classes: int, d_hidden: int,
                 n_nodes: int, k_neighbors: int, seed: int = 42):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x).unsqueeze(0).expand(self.n_nodes, -1)
        h = self.mp1(h, self.edge_index)
        h = self.mp2(h, self.edge_index)
        return self.readout(h.mean(dim=0))


class GrowingClassificationGNN(nn.Module):
    """分类版可生长 GNN。all_pos 用 register_buffer。"""

    def __init__(self, d_in: int, n_classes: int, d_hidden: int,
                 n_init: int, max_nodes: int, k_neighbors: int, seed: int = 42,
                 check_interval: int = 200, improve_threshold: float = 0.01):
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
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


def run_mnist_experiment(model_type: str, n_nodes: int,
                         phase_samples: int = 2000, seed: int = 42):
    """运行 MNIST 渐进分类实验。"""
    torch.manual_seed(seed)
    train_x, train_y, test_x, test_y = load_mnist()

    phases = [2, 4, 7, 10]
    d_hidden = 32
    k = min(3, n_nodes - 1) if model_type != 'growing' else 3
    lr = 0.001

    if model_type == 'fixed':
        model = ClassificationGNN(d_in=784, n_classes=10, d_hidden=d_hidden,
                                  n_nodes=n_nodes, k_neighbors=k, seed=seed)
    elif model_type == 'growing':
        model = GrowingClassificationGNN(
            d_in=784, n_classes=10, d_hidden=d_hidden,
            n_init=2, max_nodes=12, k_neighbors=3, seed=seed,
            check_interval=200, improve_threshold=0.01)
    else:
        raise ValueError(model_type)

    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    all_losses = []
    phase_accs = {}
    node_history = []

    for phase_idx, n_classes in enumerate(phases):
        mask = train_y < n_classes
        phase_x = train_x[mask]
        phase_y = train_y[mask]

        perm = torch.randperm(len(phase_x), generator=torch.Generator().manual_seed(seed + phase_idx))
        idx = perm[:phase_samples]
        px, py = phase_x[idx], phase_y[idx]

        for i in range(phase_samples):
            optimizer.zero_grad()
            logits = model(px[i])
            loss = F.cross_entropy(logits, py[i])
            loss.backward()
            optimizer.step()

            all_losses.append(loss.item())

            if model_type == 'growing':
                node_history.append(model.n_active)
                grew = model.step_and_maybe_grow(loss.item())
                if grew:
                    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            else:
                node_history.append(n_nodes)

        # 评估
        test_mask = test_y < n_classes
        tx, ty = test_x[test_mask], test_y[test_mask]
        correct = 0
        total_eval = min(1000, len(tx))
        with torch.no_grad():
            for j in range(total_eval):
                logits = model(tx[j])
                pred = logits[:n_classes].argmax()
                if pred == ty[j]:
                    correct += 1
        acc = correct / total_eval
        phase_accs[f'phase{phase_idx+1}_{n_classes}cls'] = acc
        log_print(f"    Phase {phase_idx+1} ({n_classes} cls): acc={acc:.3f}, "
                  f"nodes={node_history[-1]}")

    return {
        'losses': all_losses,
        'phase_accs': phase_accs,
        'node_history': node_history,
        'avg_nodes': float(np.mean(node_history)),
        'final_nodes': node_history[-1],
        'growth_history': model.growth_history if model_type == 'growing' else [],
    }


def main():
    N_SEEDS = 3
    results = {'fixed-3': [], 'fixed-6': [], 'fixed-12': [], 'growing': []}

    for seed in range(N_SEEDS):
        log_print(f"\n=== seed={seed} ===")
        for name, mt, nn in [('fixed-3', 'fixed', 3), ('fixed-6', 'fixed', 6),
                              ('fixed-12', 'fixed', 12), ('growing', 'growing', 12)]:
            log_print(f"  {name}:")
            r = run_mnist_experiment(model_type=mt, n_nodes=nn, seed=seed)
            results[name].append(r)

    # 保存
    save = {}
    for name, runs in results.items():
        save[name] = [{'phase_accs': r['phase_accs'], 'avg_nodes': r['avg_nodes'],
                        'final_nodes': r['final_nodes']} for r in runs]
    with open('devlog/log/v6-mnist-growing.json', 'w') as f:
        json.dump(save, f, indent=2)

    # 汇总
    phase_keys = ['phase1_2cls', 'phase2_4cls', 'phase3_7cls', 'phase4_10cls']
    header = f"\n{'='*90}\nMNIST Progressive Growing Validation\n{'='*90}\n"
    line = f"{'Model':<12} {'AvgN':>6}"
    for pk in phase_keys:
        line += f"  {pk:>14}"
    header += line + "\n" + "-" * 90
    log_print(header)

    for name in ['fixed-3', 'fixed-6', 'fixed-12', 'growing']:
        runs = results[name]
        avg_n = np.mean([r['avg_nodes'] for r in runs])
        line = f"{name:<12} {avg_n:>6.1f}"
        for pk in phase_keys:
            acc = np.mean([r['phase_accs'][pk] for r in runs])
            line += f"  {acc:>14.3f}"
        log_print(line)

    g_acc = np.mean([r['phase_accs']['phase4_10cls'] for r in results['growing']])
    g_n = np.mean([r['avg_nodes'] for r in results['growing']])
    f12_acc = np.mean([r['phase_accs']['phase4_10cls'] for r in results['fixed-12']])
    log_print(f"\n--- Efficiency ---")
    log_print(f"growing:  10cls acc={g_acc:.3f}, avg nodes={g_n:.1f}")
    log_print(f"fixed-12: 10cls acc={f12_acc:.3f}, avg nodes=12.0")
    log_print(f"Node ratio: {g_n/12*100:.0f}%  Acc gap: {(f12_acc-g_acc)*100:+.1f}%")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        ax = axes[0]
        x = np.arange(4)
        w = 0.2
        for i, name in enumerate(['fixed-3', 'fixed-6', 'fixed-12', 'growing']):
            accs = [np.mean([r['phase_accs'][pk] for r in results[name]])
                    for pk in phase_keys]
            ax.bar(x + i * w, accs, w, label=name)
        ax.set_xticks(x + 1.5 * w)
        ax.set_xticklabels(['2cls', '4cls', '7cls', '10cls'])
        ax.set_ylabel('Accuracy')
        ax.set_title('MNIST Progressive Classification')
        ax.legend(fontsize=8)
        ax.set_ylim(0, 1)

        ax = axes[1]
        smooth_w = 100
        for name in ['fixed-3', 'fixed-12', 'growing']:
            all_l = np.array([r['losses'] for r in results[name]])
            mean = all_l.mean(axis=0)
            smooth = np.convolve(mean, np.ones(smooth_w)/smooth_w, mode='valid')
            ax.plot(smooth, label=name)
        for i in range(1, 4):
            ax.axvline(x=i*2000, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend(fontsize=8)

        ax = axes[2]
        for name in ['fixed-3', 'fixed-12', 'growing']:
            all_n = np.array([r['node_history'] for r in results[name]])
            mean_n = all_n.mean(axis=0)
            ax.plot(mean_n, label=name)
        for i in range(1, 4):
            ax.axvline(x=i*2000, color='gray', linestyle='--', alpha=0.3)
        ax.set_xlabel('Step')
        ax.set_ylabel('Active Nodes')
        ax.set_title('Node Count')
        ax.legend(fontsize=8)

        fig.tight_layout()
        fig.savefig('devlog/log/v6-mnist-growing.png', dpi=150, bbox_inches='tight')
        log_print("\nPlot -> devlog/log/v6-mnist-growing.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
