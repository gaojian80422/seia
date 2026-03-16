"""多模式专化消融实验

验证假设：动态图 + 约束在需要专化的任务上优于固定图。
"""
import sys
import json
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiment import run_multi_pattern

CONFIG = dict(
    n_patterns=3,
    n_nodes=20,
    d_hidden=16,
    d_data=4,
    d_out=4,
    k_neighbors=4,
    total_steps=600,
    lr=0.005,
    mdl_weight=0.005,
)

MODEL_TYPES = ['fixed', 'dynamic', 'dynamic_mdl', 'dynamic_sym_mdl']
N_SEEDS = 5


def main():
    results = {}

    for model_type in MODEL_TYPES:
        results[model_type] = []
        for seed in range(N_SEEDS):
            print(f"  {model_type} seed={seed}...", end=" ", flush=True)
            metrics = run_multi_pattern(model_type=model_type, seed=seed, **CONFIG)
            print(f"final={metrics['final_loss']:.4f}")
            results[model_type].append(metrics)

    # 保存
    os.makedirs('devlog/log', exist_ok=True)
    log_path = 'devlog/log/v6-multi-pattern.json'
    serializable = {}
    for mt, runs in results.items():
        serializable[mt] = [{
            'losses': r['losses'],
            'early_loss': r['early_loss'],
            'final_loss': r['final_loss'],
            'pattern_final': {str(k): v for k, v in r['pattern_final'].items()},
            'pos_drift': r['pos_drift'],
        } for r in runs]

    with open(log_path, 'w') as f:
        json.dump(serializable, f, indent=2)

    # 汇总
    print("\n" + "=" * 80)
    print("多模式专化实验结果（5 seeds 均值）")
    print("=" * 80)
    print(f"{'模型':<20} {'早期损失':>10} {'最终损失':>10} {'位置漂移':>10} ", end="")
    for k in range(CONFIG['n_patterns']):
        print(f"{'P'+str(k)+'损失':>10}", end="")
    print()
    print("-" * 80)

    for mt in MODEL_TYPES:
        runs = results[mt]
        early = sum(r['early_loss'] for r in runs) / len(runs)
        final = sum(r['final_loss'] for r in runs) / len(runs)
        drift = sum(r['pos_drift'] for r in runs) / len(runs)
        print(f"{mt:<20} {early:>10.4f} {final:>10.4f} {drift:>10.4f} ", end="")
        for k in range(CONFIG['n_patterns']):
            pk = sum(r['pattern_final'][k] for r in runs) / len(runs)
            print(f"{pk:>10.4f}", end="")
        print()

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np

        fig, axes = plt.subplots(1, 3, figsize=(18, 5))

        # 左图：损失曲线
        ax = axes[0]
        for mt in MODEL_TYPES:
            all_losses = np.array([r['losses'] for r in results[mt]])
            mean = all_losses.mean(axis=0)
            std = all_losses.std(axis=0)
            # 平滑
            w = 20
            if len(mean) > w:
                smooth = np.convolve(mean, np.ones(w)/w, mode='valid')
                ax.plot(smooth, label=mt)
            else:
                ax.plot(mean, label=mt)
        ax.set_xlabel('Step')
        ax.set_ylabel('Task Loss (MSE)')
        ax.set_title('Loss Curves (smoothed)')
        ax.legend(fontsize=8)
        ax.set_yscale('log')

        # 中图：最终损失柱状图
        ax = axes[1]
        finals = [sum(r['final_loss'] for r in results[mt]) / len(results[mt])
                  for mt in MODEL_TYPES]
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
        ax.bar(MODEL_TYPES, finals, color=colors)
        ax.set_ylabel('Final Loss (MSE)')
        ax.set_title('Final Loss Comparison')
        ax.tick_params(axis='x', rotation=15)

        # 右图：每种模式的最终损失
        ax = axes[2]
        x_pos = np.arange(CONFIG['n_patterns'])
        width = 0.18
        for i, mt in enumerate(MODEL_TYPES):
            runs = results[mt]
            vals = [sum(r['pattern_final'][k] for r in runs) / len(runs)
                    for k in range(CONFIG['n_patterns'])]
            ax.bar(x_pos + i * width, vals, width, label=mt, color=colors[i])
        ax.set_xticks(x_pos + width * 1.5)
        ax.set_xticklabels([f'Pattern {k}' for k in range(CONFIG['n_patterns'])])
        ax.set_ylabel('Loss (MSE)')
        ax.set_title('Per-Pattern Final Loss')
        ax.legend(fontsize=8)

        fig.tight_layout()
        fig_path = 'devlog/log/v6-multi-pattern.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot -> {fig_path}")
    except ImportError:
        print("matplotlib unavailable")


if __name__ == '__main__':
    main()
