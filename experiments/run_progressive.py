"""渐进生长实验：从小长大 vs 固定大小

核心问题：自生长能否用更少的平均资源达到固定大模型的性能？
"""
import sys
import json
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.task import ProgressiveTask
from src.models import FixedGNN
from src.growing_model import GrowingGNN
from src.losses import task_loss
import torch

CONFIG = dict(
    max_patterns=4,
    d_data=4,
    d_out=4,
    phase_length=200,
    total_steps=800,
    d_hidden=16,
    k_neighbors=3,
    lr=0.005,
)
N_SEEDS = 5


def run_fixed(n_nodes: int, seed: int) -> dict:
    """运行固定大小模型。"""
    task = ProgressiveTask(
        max_patterns=CONFIG['max_patterns'], d_data=CONFIG['d_data'],
        d_out=CONFIG['d_out'], phase_length=CONFIG['phase_length'], seed=seed)
    d_in = task.d_in
    x_all, y_all, pids, active = task.generate(CONFIG['total_steps'])

    model = FixedGNN(d_in=d_in, d_out=CONFIG['d_out'], d_hidden=CONFIG['d_hidden'],
                     n_nodes=n_nodes, k_neighbors=min(CONFIG['k_neighbors'], n_nodes-1),
                     seed=seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])

    losses = []
    for t in range(CONFIG['total_steps']):
        optimizer.zero_grad()
        y_hat = model(x_all[t])
        loss = task_loss(y_hat, y_all[t])
        loss.backward()
        optimizer.step()
        losses.append(loss.item())

    return {
        'losses': losses,
        'n_nodes': [n_nodes] * CONFIG['total_steps'],
        'avg_nodes': float(n_nodes),
    }


def run_growing(seed: int) -> dict:
    """运行可生长模型。"""
    task = ProgressiveTask(
        max_patterns=CONFIG['max_patterns'], d_data=CONFIG['d_data'],
        d_out=CONFIG['d_out'], phase_length=CONFIG['phase_length'], seed=seed)
    d_in = task.d_in
    x_all, y_all, pids, active = task.generate(CONFIG['total_steps'])

    model = GrowingGNN(
        d_in=d_in, d_out=CONFIG['d_out'], d_hidden=CONFIG['d_hidden'],
        n_init=2, max_nodes=12, k_neighbors=CONFIG['k_neighbors'],
        seed=seed, check_interval=50, improve_threshold=0.02,
        mutation_scale=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])

    losses = []
    node_counts = []
    for t in range(CONFIG['total_steps']):
        optimizer.zero_grad()
        y_hat = model(x_all[t])
        loss = task_loss(y_hat, y_all[t])
        loss.backward()
        optimizer.step()

        loss_val = loss.item()
        losses.append(loss_val)
        node_counts.append(model.n_active)

        # 检查是否需要生长
        grew = model.step_and_maybe_grow(loss_val)
        if grew:
            # 重建优化器（参数没变，但新节点可能改变计算图）
            optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['lr'])

    return {
        'losses': losses,
        'n_nodes': node_counts,
        'avg_nodes': float(np.mean(node_counts)),
        'growth_history': model.growth_history,
    }


def main():
    results = {
        'fixed-3': [],
        'fixed-6': [],
        'fixed-12': [],
        'growing': [],
    }

    for seed in range(N_SEEDS):
        print(f"\n--- seed={seed} ---")

        print("  fixed-3...", end=" ", flush=True)
        r = run_fixed(3, seed)
        print(f"final={np.mean(r['losses'][-50:]):.4f}")
        results['fixed-3'].append(r)

        print("  fixed-6...", end=" ", flush=True)
        r = run_fixed(6, seed)
        print(f"final={np.mean(r['losses'][-50:]):.4f}")
        results['fixed-6'].append(r)

        print("  fixed-12...", end=" ", flush=True)
        r = run_fixed(12, seed)
        print(f"final={np.mean(r['losses'][-50:]):.4f}")
        results['fixed-12'].append(r)

        print("  growing...", end=" ", flush=True)
        r = run_growing(seed)
        print(f"final={np.mean(r['losses'][-50:]):.4f} "
              f"nodes={r['n_nodes'][-1]} avg={r['avg_nodes']:.1f} "
              f"growth={r['growth_history']}")
        results['growing'].append(r)

    # 保存
    os.makedirs('devlog/log', exist_ok=True)
    log_path = 'devlog/log/v6-progressive.json'
    serializable = {}
    for name, runs in results.items():
        serializable[name] = [{
            'losses': r['losses'],
            'avg_nodes': r['avg_nodes'],
            'n_nodes_final': r['n_nodes'][-1],
        } for r in runs]
    with open(log_path, 'w') as f:
        json.dump(serializable, f, indent=2)

    # 汇总
    print("\n" + "=" * 80)
    print("渐进生长实验汇总")
    print("=" * 80)

    # 每阶段损失
    phases = ['Phase1(1p)', 'Phase2(2p)', 'Phase3(3p)', 'Phase4(4p)']
    phase_ranges = [(0, 200), (200, 400), (400, 600), (600, 800)]

    print(f"\n{'模型':<12} {'平均节点':>8}", end="")
    for p in phases:
        print(f" {p:>12}", end="")
    print(f" {'最终50步':>10}")
    print("-" * 80)

    for name in ['fixed-3', 'fixed-6', 'fixed-12', 'growing']:
        runs = results[name]
        avg_n = np.mean([r['avg_nodes'] for r in runs])
        print(f"{name:<12} {avg_n:>8.1f}", end="")

        for start, end in phase_ranges:
            phase_loss = np.mean([np.mean(r['losses'][start:end]) for r in runs])
            print(f" {phase_loss:>12.4f}", end="")

        final = np.mean([np.mean(r['losses'][-50:]) for r in runs])
        print(f" {final:>10.4f}")

    # 效率对比
    print("\n--- 效率对比 ---")
    growing_final = np.mean([np.mean(r['losses'][-50:]) for r in results['growing']])
    growing_avg_n = np.mean([r['avg_nodes'] for r in results['growing']])
    fixed12_final = np.mean([np.mean(r['losses'][-50:]) for r in results['fixed-12']])

    print(f"growing  最终损失: {growing_final:.4f}, 平均节点: {growing_avg_n:.1f}")
    print(f"fixed-12 最终损失: {fixed12_final:.4f}, 平均节点: 12.0")
    if growing_final > 0 and fixed12_final > 0:
        perf_ratio = growing_final / fixed12_final
        node_ratio = growing_avg_n / 12.0
        print(f"性能比: {perf_ratio:.2f}x (>1 = growing 更差)")
        print(f"节点比: {node_ratio:.2f}x (<1 = growing 更省)")
        if perf_ratio < 1.2 and node_ratio < 0.8:
            print("=> growing 用更少资源达到接近性能 — 自生长有价值!")
        elif perf_ratio > 1.5:
            print("=> growing 性能明显更差 — 自生长无优势")
        else:
            print("=> 结果不明确，需进一步实验")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 左图：损失曲线
        ax = axes[0]
        w = 30
        for name in ['fixed-3', 'fixed-6', 'fixed-12', 'growing']:
            all_l = np.array([r['losses'] for r in results[name]])
            mean = all_l.mean(axis=0)
            smooth = np.convolve(mean, np.ones(w)/w, mode='valid')
            ax.plot(smooth, label=name)
        for i in range(1, CONFIG['max_patterns']):
            ax.axvline(x=i*CONFIG['phase_length'], color='gray',
                       linestyle='--', alpha=0.3)
        ax.set_xlabel('Step')
        ax.set_ylabel('Loss (MSE)')
        ax.set_title('Loss Curves')
        ax.legend()
        ax.set_yscale('log')

        # 中图：节点数变化
        ax = axes[1]
        for name in ['fixed-3', 'fixed-12', 'growing']:
            all_n = np.array([r['n_nodes'] for r in results[name]])
            mean_n = all_n.mean(axis=0)
            ax.plot(mean_n, label=name)
        for i in range(1, CONFIG['max_patterns']):
            ax.axvline(x=i*CONFIG['phase_length'], color='gray',
                       linestyle='--', alpha=0.3)
        ax.set_xlabel('Step')
        ax.set_ylabel('Active Nodes')
        ax.set_title('Node Count Over Time')
        ax.legend()

        # 右图：效率散点图（损失 vs 平均节点）
        ax = axes[2]
        for name in ['fixed-3', 'fixed-6', 'fixed-12', 'growing']:
            for r in results[name]:
                final = np.mean(r['losses'][-50:])
                ax.scatter(r['avg_nodes'], final,
                          label=name if r == results[name][0] else None,
                          alpha=0.6, s=60)
        ax.set_xlabel('Avg Nodes')
        ax.set_ylabel('Final Loss')
        ax.set_title('Efficiency: Loss vs Resources')
        ax.legend()

        fig.tight_layout()
        fig_path = 'devlog/log/v6-progressive.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot -> {fig_path}")
    except ImportError:
        print("matplotlib unavailable")


if __name__ == '__main__':
    main()
