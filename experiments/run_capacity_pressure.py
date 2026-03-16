"""容量压力实验：少节点 + 多模式，迫使结构适应

核心假设：当模型容量不足时，动态图通过结构重组获得优势。
对照：节点数 5/8/12/20 × 模式数 3/5/8
"""
import sys
import json
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiment import run_multi_pattern

MODEL_TYPES = ['fixed', 'dynamic', 'dynamic_mdl', 'dynamic_sym_mdl']
N_SEEDS = 3  # 减少 seed 数加速，重点看趋势

# 容量压力梯度：节点少+模式多 = 压力大
CONFIGS = [
    {'n_nodes': 5,  'n_patterns': 5, 'label': '5n/5p (高压)'},
    {'n_nodes': 8,  'n_patterns': 5, 'label': '8n/5p (中压)'},
    {'n_nodes': 20, 'n_patterns': 5, 'label': '20n/5p (低压)'},
    {'n_nodes': 5,  'n_patterns': 3, 'label': '5n/3p (中压)'},
    {'n_nodes': 20, 'n_patterns': 3, 'label': '20n/3p (基线)'},
]

BASE_CONFIG = dict(
    d_hidden=16,
    d_data=4,
    d_out=4,
    k_neighbors=3,
    total_steps=800,
    lr=0.003,
    mdl_weight=0.001,  # 大幅降低 MDL 权重，避免上轮的欠拟合
)


def main():
    all_results = {}

    for cfg in CONFIGS:
        label = cfg['label']
        all_results[label] = {}
        print(f"\n=== {label} ===")

        for mt in MODEL_TYPES:
            runs = []
            for seed in range(N_SEEDS):
                print(f"  {mt} seed={seed}...", end=" ", flush=True)
                metrics = run_multi_pattern(
                    model_type=mt, seed=seed,
                    n_nodes=cfg['n_nodes'],
                    n_patterns=cfg['n_patterns'],
                    **BASE_CONFIG,
                )
                print(f"final={metrics['final_loss']:.4f}")
                runs.append(metrics)
            all_results[label][mt] = runs

    # 保存
    os.makedirs('devlog/log', exist_ok=True)
    log_path = 'devlog/log/v6-capacity-pressure.json'
    serializable = {}
    for label, models in all_results.items():
        serializable[label] = {}
        for mt, runs in models.items():
            serializable[label][mt] = [{
                'final_loss': r['final_loss'],
                'early_loss': r['early_loss'],
                'pos_drift': r['pos_drift'],
                'pattern_final': {str(k): v for k, v in r['pattern_final'].items()},
            } for r in runs]
    with open(log_path, 'w') as f:
        json.dump(serializable, f, indent=2)

    # 汇总表
    print("\n" + "=" * 90)
    print("容量压力实验汇总（3 seeds 均值）")
    print("=" * 90)
    print(f"{'配置':<16} {'fixed':>10} {'dynamic':>10} {'dyn_mdl':>10} {'dyn_sym':>10}  {'dyn优势':>8}")
    print("-" * 90)

    for cfg in CONFIGS:
        label = cfg['label']
        vals = {}
        for mt in MODEL_TYPES:
            runs = all_results[label][mt]
            vals[mt] = np.mean([r['final_loss'] for r in runs])

        advantage = (vals['fixed'] - vals['dynamic']) / vals['fixed'] * 100
        print(f"{label:<16} {vals['fixed']:>10.4f} {vals['dynamic']:>10.4f} "
              f"{vals['dynamic_mdl']:>10.4f} {vals['dynamic_sym_mdl']:>10.4f}  "
              f"{advantage:>+7.1f}%")

    # 画图
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # 左图：不同配置下 fixed vs dynamic 的最终损失
        ax = axes[0]
        labels = [c['label'] for c in CONFIGS]
        fixed_vals = [np.mean([r['final_loss'] for r in all_results[l]['fixed']]) for l in labels]
        dynamic_vals = [np.mean([r['final_loss'] for r in all_results[l]['dynamic']]) for l in labels]
        x = np.arange(len(labels))
        w = 0.35
        ax.bar(x - w/2, fixed_vals, w, label='fixed', color='#1f77b4')
        ax.bar(x + w/2, dynamic_vals, w, label='dynamic', color='#ff7f0e')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, fontsize=8)
        ax.set_ylabel('Final Loss (MSE)')
        ax.set_title('Fixed vs Dynamic under Capacity Pressure')
        ax.legend()

        # 右图：四种模型在最高压力配置下的损失曲线
        ax = axes[1]
        high_pressure = CONFIGS[0]['label']
        for mt in MODEL_TYPES:
            runs = all_results[high_pressure][mt]
            all_losses = np.array([r['losses'] for r in runs])
            mean = all_losses.mean(axis=0)
            w_smooth = 30
            smooth = np.convolve(mean, np.ones(w_smooth)/w_smooth, mode='valid')
            ax.plot(smooth, label=mt)
        ax.set_xlabel('Step')
        ax.set_ylabel('Task Loss (MSE)')
        ax.set_title(f'Loss Curves: {high_pressure}')
        ax.legend(fontsize=8)
        ax.set_yscale('log')

        fig.tight_layout()
        fig_path = 'devlog/log/v6-capacity-pressure.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot -> {fig_path}")
    except ImportError:
        print("matplotlib unavailable")


if __name__ == '__main__':
    main()
