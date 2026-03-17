"""消融实验：四组对照 × 多种子运行

用法: python3 experiments/run_ablation.py
"""
import sys
import json
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiment import run_experiment

CONFIG = dict(
    n_nodes=20,
    d_hidden=16,
    k_neighbors=4,
    total_steps=200,
    switch_at=100,
    lr=0.005,
    mdl_weight=0.01,
    d_in=4,
    d_out=4,
)

MODEL_TYPES = ['fixed', 'dynamic', 'dynamic_mdl', 'dynamic_sym_mdl']
N_SEEDS = 5


def main():
    results = {}

    for model_type in MODEL_TYPES:
        results[model_type] = []
        for seed in range(N_SEEDS):
            print(f"  运行 {model_type} seed={seed}...")
            metrics = run_experiment(model_type=model_type, seed=seed, **CONFIG)
            results[model_type].append(metrics)

    # 保存原始数据
    os.makedirs('devlog/log', exist_ok=True)
    log_path = 'devlog/log/v6-ablation.json'
    serializable = {}
    for mt, runs in results.items():
        serializable[mt] = [{
            'losses': r['losses'],
            'pre_switch_final_loss': r['pre_switch_final_loss'],
            'post_switch_peak_loss': r['post_switch_peak_loss'],
            'post_switch_final_loss': r['post_switch_final_loss'],
        } for r in runs]

    with open(log_path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"\n原始数据 → {log_path}")

    # 打印汇总
    print("\n" + "=" * 70)
    print("消融实验结果汇总（5 seeds 均值）")
    print("=" * 70)
    print(f"{'模型':<20} {'切换前损失':>12} {'切换后峰值':>12} {'切换后最终':>12}")
    print("-" * 70)
    for mt in MODEL_TYPES:
        runs = results[mt]
        pre = sum(r['pre_switch_final_loss'] for r in runs) / len(runs)
        peak = sum(r['post_switch_peak_loss'] for r in runs) / len(runs)
        post = sum(r['post_switch_final_loss'] for r in runs) / len(runs)
        print(f"{mt:<20} {pre:>12.4f} {peak:>12.4f} {post:>12.4f}")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        import numpy as np

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 左图：损失曲线
        ax = axes[0]
        for mt in MODEL_TYPES:
            runs = results[mt]
            all_losses = np.array([r['losses'] for r in runs])
            mean = all_losses.mean(axis=0)
            std = all_losses.std(axis=0)
            ax.plot(mean, label=mt)
            ax.fill_between(range(len(mean)), mean - std, mean + std, alpha=0.15)

        ax.axvline(x=CONFIG['switch_at'], color='red', linestyle='--',
                   alpha=0.5, label='模式切换')
        ax.set_xlabel('步数')
        ax.set_ylabel('任务损失 (MSE)')
        ax.set_title('损失曲线对比')
        ax.legend(fontsize=8)
        ax.set_yscale('log')

        # 右图：切换后恢复对比（柱状图）
        ax = axes[1]
        metrics_names = ['pre_switch_final_loss', 'post_switch_peak_loss', 'post_switch_final_loss']
        labels = ['切换前', '切换后峰值', '切换后最终']
        x_pos = np.arange(len(labels))
        width = 0.18

        for i, mt in enumerate(MODEL_TYPES):
            runs = results[mt]
            vals = [
                np.mean([r[m] for r in runs]) for m in metrics_names
            ]
            ax.bar(x_pos + i * width, vals, width, label=mt)

        ax.set_xticks(x_pos + width * 1.5)
        ax.set_xticklabels(labels)
        ax.set_ylabel('损失 (MSE)')
        ax.set_title('模式切换适应对比')
        ax.legend(fontsize=8)

        fig.tight_layout()
        fig_path = 'devlog/log/v6-ablation.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"图表 → {fig_path}")
    except ImportError:
        print("matplotlib 不可用，跳过图表生成")


if __name__ == '__main__':
    main()
