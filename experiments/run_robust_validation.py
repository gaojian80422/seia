"""跨配置验证：按需生长的资源效率优势是否普遍成立？

在多种不同配置下重复 growing vs fixed 对比：
- 不同输入维度 (d_data: 2, 4, 8)
- 不同模式数 (max_patterns: 2, 4, 6)
- 不同非线性 (tanh, relu, sin)
- 不同 phase_length (100, 200, 400)

每种配置对比 growing vs fixed-small vs fixed-large。
成功标准：在多数配置下，growing 用显著更少资源（<60%）达到接近性能（<15% 差距）。
"""
import sys
import json
import os
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import FixedGNN
from src.growing_model import GrowingGNN
from src.losses import task_loss


class FlexibleProgressiveTask:
    """灵活的渐进任务：支持不同非线性。"""

    def __init__(self, max_patterns: int, d_data: int, d_out: int,
                 phase_length: int, nonlinearity: str = 'tanh', seed: int = 42):
        self.max_patterns = max_patterns
        self.d_data = d_data
        self.d_out = d_out
        self.d_in = max_patterns + d_data
        self.phase_length = phase_length
        self.nonlinearity = nonlinearity
        self.seed = seed

        rng = torch.Generator().manual_seed(seed)
        self.weights = []
        self.biases = []
        for _ in range(max_patterns):
            W = torch.randn(d_data, d_out, generator=rng) * 0.5
            b = torch.randn(d_out, generator=rng) * 0.3
            self.weights.append(W)
            self.biases.append(b)

        self._nl = {
            'tanh': torch.tanh,
            'relu': torch.relu,
            'sin': torch.sin,
        }[nonlinearity]

    def generate(self, total_steps: int):
        rng = torch.Generator().manual_seed(self.seed + 1000)
        pattern_ids = torch.zeros(total_steps, dtype=torch.long)
        for t in range(total_steps):
            phase = min(t // self.phase_length + 1, self.max_patterns)
            pattern_ids[t] = torch.randint(0, phase, (1,), generator=rng).item()

        data = torch.randn(total_steps, self.d_data, generator=rng)
        one_hot = torch.zeros(total_steps, self.max_patterns)
        one_hot.scatter_(1, pattern_ids.unsqueeze(1), 1.0)
        x = torch.cat([one_hot, data], dim=1)

        y = torch.zeros(total_steps, self.d_out)
        for k in range(self.max_patterns):
            mask = pattern_ids == k
            if mask.any():
                y[mask] = self._nl(data[mask] @ self.weights[k] + self.biases[k])
        return x, y


def run_one(task, model, lr, total_steps):
    """训练一个模型，返回损失列表和节点历史。"""
    x_all, y_all = task.generate(total_steps)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    node_counts = []

    is_growing = isinstance(model, GrowingGNN)

    for t in range(total_steps):
        optimizer.zero_grad()
        y_hat = model(x_all[t])
        loss = task_loss(y_hat, y_all[t])
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        losses.append(loss_val)

        if is_growing:
            node_counts.append(model.n_active)
            grew = model.step_and_maybe_grow(loss_val)
            if grew:
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        else:
            node_counts.append(model.pos.shape[0] if hasattr(model, 'pos') else 0)

    return losses, node_counts


# 实验配置矩阵
CONFIGS = [
    # 基础配置变体
    {'name': 'd2-p4-tanh',   'd_data': 2, 'max_patterns': 4, 'nl': 'tanh', 'phase': 200},
    {'name': 'd4-p4-tanh',   'd_data': 4, 'max_patterns': 4, 'nl': 'tanh', 'phase': 200},
    {'name': 'd8-p4-tanh',   'd_data': 8, 'max_patterns': 4, 'nl': 'tanh', 'phase': 200},
    # 模式数变体
    {'name': 'd4-p2-tanh',   'd_data': 4, 'max_patterns': 2, 'nl': 'tanh', 'phase': 200},
    {'name': 'd4-p6-tanh',   'd_data': 4, 'max_patterns': 6, 'nl': 'tanh', 'phase': 200},
    # 非线性变体
    {'name': 'd4-p4-relu',   'd_data': 4, 'max_patterns': 4, 'nl': 'relu', 'phase': 200},
    {'name': 'd4-p4-sin',    'd_data': 4, 'max_patterns': 4, 'nl': 'sin',  'phase': 200},
    # phase_length 变体
    {'name': 'd4-p4-fast',   'd_data': 4, 'max_patterns': 4, 'nl': 'tanh', 'phase': 100},
    {'name': 'd4-p4-slow',   'd_data': 4, 'max_patterns': 4, 'nl': 'tanh', 'phase': 400},
]

N_SEEDS = 3
N_FIXED_LARGE = 12
D_OUT = 4
D_HIDDEN = 16
K = 3
LR = 0.005


def main():
    all_results = {}

    for cfg in CONFIGS:
        name = cfg['name']
        total_steps = cfg['phase'] * cfg['max_patterns']
        n_fixed_small = max(2, cfg['max_patterns'] - 1)

        print(f"\n{'='*60}")
        print(f"配置: {name} (d={cfg['d_data']}, p={cfg['max_patterns']}, "
              f"nl={cfg['nl']}, phase={cfg['phase']}, T={total_steps})")
        print(f"{'='*60}")

        cfg_results = {'fixed_small': [], 'fixed_large': [], 'growing': []}

        for seed in range(N_SEEDS):
            task = FlexibleProgressiveTask(
                max_patterns=cfg['max_patterns'], d_data=cfg['d_data'],
                d_out=D_OUT, phase_length=cfg['phase'],
                nonlinearity=cfg['nl'], seed=seed)
            d_in = task.d_in

            # fixed-small
            model = FixedGNN(d_in=d_in, d_out=D_OUT, d_hidden=D_HIDDEN,
                             n_nodes=n_fixed_small,
                             k_neighbors=min(K, n_fixed_small-1), seed=seed)
            losses, nodes = run_one(task, model, LR, total_steps)
            final = np.mean(losses[-50:])
            cfg_results['fixed_small'].append({
                'final': final, 'avg_nodes': float(n_fixed_small), 'losses': losses})
            print(f"  fixed-{n_fixed_small} seed={seed}: {final:.4f}")

            # fixed-large
            model = FixedGNN(d_in=d_in, d_out=D_OUT, d_hidden=D_HIDDEN,
                             n_nodes=N_FIXED_LARGE,
                             k_neighbors=K, seed=seed)
            losses, nodes = run_one(task, model, LR, total_steps)
            final = np.mean(losses[-50:])
            cfg_results['fixed_large'].append({
                'final': final, 'avg_nodes': 12.0, 'losses': losses})
            print(f"  fixed-12 seed={seed}: {final:.4f}")

            # growing
            model = GrowingGNN(d_in=d_in, d_out=D_OUT, d_hidden=D_HIDDEN,
                               n_init=2, max_nodes=N_FIXED_LARGE,
                               k_neighbors=K, seed=seed,
                               check_interval=50, improve_threshold=0.02)
            losses, nodes = run_one(task, model, LR, total_steps)
            final = np.mean(losses[-50:])
            avg_n = np.mean(nodes)
            cfg_results['growing'].append({
                'final': final, 'avg_nodes': avg_n, 'losses': losses,
                'final_nodes': nodes[-1]})
            print(f"  growing seed={seed}: {final:.4f} (avg_n={avg_n:.1f}, final_n={nodes[-1]})")

        all_results[name] = cfg_results

    # 保存
    os.makedirs('devlog/log', exist_ok=True)
    save_data = {}
    for name, cr in all_results.items():
        save_data[name] = {
            mt: [{'final': r['final'], 'avg_nodes': r['avg_nodes']}
                 for r in runs]
            for mt, runs in cr.items()
        }
    with open('devlog/log/v6-robust-validation.json', 'w') as f:
        json.dump(save_data, f, indent=2)

    # 汇总表
    print("\n" + "=" * 90)
    print("跨配置验证汇总")
    print("=" * 90)
    print(f"{'配置':<16} {'fixed-S':>9} {'fixed-12':>9} {'growing':>9} "
          f"{'grow_n':>7} {'效率':>12} {'判定':<10}")
    print("-" * 90)

    wins = 0
    total = 0
    for cfg in CONFIGS:
        name = cfg['name']
        cr = all_results[name]

        fs = np.mean([r['final'] for r in cr['fixed_small']])
        fl = np.mean([r['final'] for r in cr['fixed_large']])
        gf = np.mean([r['final'] for r in cr['growing']])
        gn = np.mean([r['avg_nodes'] for r in cr['growing']])

        perf_gap = (gf - fl) / fl * 100  # 正=growing更差
        node_ratio = gn / N_FIXED_LARGE * 100

        # 判定标准：资源<60% 且 性能差距<15%
        efficient = node_ratio < 60 and perf_gap < 15
        verdict = "PASS" if efficient else "FAIL"
        if efficient:
            wins += 1
        total += 1

        print(f"{name:<16} {fs:>9.4f} {fl:>9.4f} {gf:>9.4f} "
              f"{gn:>6.1f}  {perf_gap:>+5.1f}%/{node_ratio:.0f}%n  {verdict:<10}")

    print(f"\n通过率: {wins}/{total} ({wins/total*100:.0f}%)")
    if wins / total >= 0.7:
        print("=> 结论：按需生长的资源效率优势在多数配置下成立")
    elif wins / total >= 0.4:
        print("=> 结论：部分成立，需分析失败配置的特征")
    else:
        print("=> 结论：不成立，Step 41 的结果可能是偶然")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        # 左图：效率散点图
        ax = axes[0]
        for cfg in CONFIGS:
            name = cfg['name']
            cr = all_results[name]
            for r in cr['growing']:
                ax.scatter(r['avg_nodes'], r['final'], alpha=0.5, color='red', s=40)
            for r in cr['fixed_large']:
                ax.scatter(r['avg_nodes'], r['final'], alpha=0.5, color='blue', s=40)
            for r in cr['fixed_small']:
                ax.scatter(r['avg_nodes'], r['final'], alpha=0.5, color='green', s=40)

        ax.scatter([], [], color='red', label='growing')
        ax.scatter([], [], color='blue', label='fixed-12')
        ax.scatter([], [], color='green', label='fixed-small')
        ax.set_xlabel('Avg Nodes')
        ax.set_ylabel('Final Loss')
        ax.set_title('Efficiency: All Configs')
        ax.legend()

        # 右图：每个配置的性能差距和节点比
        ax = axes[1]
        names = [c['name'] for c in CONFIGS]
        perf_gaps = []
        node_ratios = []
        for cfg in CONFIGS:
            cr = all_results[cfg['name']]
            fl = np.mean([r['final'] for r in cr['fixed_large']])
            gf = np.mean([r['final'] for r in cr['growing']])
            gn = np.mean([r['avg_nodes'] for r in cr['growing']])
            perf_gaps.append((gf - fl) / fl * 100)
            node_ratios.append(gn / N_FIXED_LARGE * 100)

        x = np.arange(len(names))
        ax.bar(x - 0.2, perf_gaps, 0.4, label='Perf Gap % (lower=better)', color='salmon')
        ax.bar(x + 0.2, node_ratios, 0.4, label='Node Ratio % (lower=better)', color='skyblue')
        ax.axhline(y=15, color='red', linestyle='--', alpha=0.5, label='15% perf threshold')
        ax.axhline(y=60, color='blue', linestyle='--', alpha=0.5, label='60% node threshold')
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=45, fontsize=7)
        ax.set_ylabel('%')
        ax.set_title('Performance Gap vs Node Savings')
        ax.legend(fontsize=7)

        fig.tight_layout()
        fig.savefig('devlog/log/v6-robust-validation.png', dpi=150, bbox_inches='tight')
        print("Plot -> devlog/log/v6-robust-validation.png")
    except ImportError:
        print("matplotlib unavailable")


if __name__ == '__main__':
    main()
