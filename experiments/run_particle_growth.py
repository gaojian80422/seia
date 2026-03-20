"""Step 60: 粒子自动生长验证 — growing vs fixed-4/16/32

验证粒子按需生长的自适应能力。growing 从 N=4 出发，
基于验证精度停滞触发生长，误差归因引导新粒子放置。

配置：网格初始化 + 两阶段学习率（Step 59 最优）。

输出：
- devlog/log/step60-particle-growth.log
- devlog/log/step60-particle-growth.json
- devlog/log/step60-particle-growth.png

Spec: docs/superpowers/specs/2026-03-20-particle-growth-design.md
"""
import sys
import os
import json
import time
import logging
import torch
import torch.nn.functional as F
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.growing_particle import (
    GrowingParticleClassifier, GrowthController, _make_grid_positions)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

os.makedirs('devlog/log', exist_ok=True)
LOG_FILE = 'devlog/log/step60-particle-growth.log'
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


# === 固定粒子模型（直接用 GrowingParticleClassifier 但不生长）===

def train_fixed(n_particles: int, train_x, train_y, test_x, test_y,
                n_epochs: int = 4000, seed: int = 42, label: str = ""):
    """训练固定粒子数的模型。"""
    torch.manual_seed(seed)
    model = GrowingParticleClassifier(
        n_init=n_particles, d_hidden=16, seed=seed
    ).to(DEVICE)

    # 两阶段学习率
    lr = 0.001
    pos_lr_mult = 5.0
    phase1_epochs = 200
    optimizer = torch.optim.Adam([
        {'params': [model.positions], 'lr': lr * pos_lr_mult},
        {'params': [p for n, p in model.named_parameters() if n != 'positions'],
         'lr': lr},
    ])

    n_params = sum(p.numel() for p in model.parameters())
    acc_history = []
    best_acc = 0.0
    t0 = time.time()
    batch_size = 256

    for epoch in range(n_epochs):
        if epoch == phase1_epochs:
            for pg in optimizer.param_groups:
                pg['lr'] = lr

        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_x), batch_size):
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

        # 每 10 epoch 评估
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x).argmax(1)
                acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, acc)
            acc_history.append((epoch + 1, acc))
            if (epoch + 1) % 500 == 0:
                log_print(f"  [{label}] ep={epoch+1}: acc={acc:.4f}, "
                          f"best={best_acc:.4f}, time={time.time()-t0:.0f}s")

    return {
        'best_acc': best_acc,
        'final_acc': acc_history[-1][1] if acc_history else 0,
        'n_params': n_params,
        'n_particles': n_particles,
        'acc_history': acc_history,
        'time_sec': time.time() - t0,
    }


def train_growing(train_x, train_y, test_x, test_y,
                  n_epochs: int = 4000, seed: int = 42):
    """训练可生长粒子模型。"""
    torch.manual_seed(seed)
    model = GrowingParticleClassifier(
        n_init=4, d_hidden=16, seed=seed
    ).to(DEVICE)

    ctrl = GrowthController(
        check_interval=100, cooldown=200,
        improve_threshold=0.01, max_fail=2,
        max_nodes=64, acc_delta=0.005,
    )

    lr = 0.001
    pos_lr_mult = 5.0
    phase1_duration = 200  # Phase 1 持续 epoch 数
    batch_size = 256

    def make_optimizer(high_lr: bool = True):
        pos_lr = lr * pos_lr_mult if high_lr else lr
        return torch.optim.Adam([
            {'params': [model.positions], 'lr': pos_lr},
            {'params': [p for n, p in model.named_parameters()
                        if n != 'positions'], 'lr': lr},
        ])

    optimizer = make_optimizer(high_lr=True)
    phase1_end_epoch = phase1_duration  # 绝对 epoch，Phase 1 结束时刻

    acc_history = []
    n_particles_history = [(0, model.n_particles)]
    best_acc = 0.0
    current_acc = 0.0
    t0 = time.time()

    for epoch in range(n_epochs):
        # 两阶段 lr：到 phase1_end_epoch 时降低位置 lr
        # phase1_end_epoch 在每次生长后更新为 growth_epoch + phase1_duration
        if epoch == phase1_end_epoch:
            for pg in optimizer.param_groups:
                pg['lr'] = lr

        model.train()
        perm = torch.randperm(len(train_x), device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0
        for i in range(0, len(train_x), batch_size):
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

        # 每 10 epoch 评估
        if (epoch + 1) % 10 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(test_x).argmax(1)
                current_acc = (pred == test_y).float().mean().item()
            best_acc = max(best_acc, current_acc)
            acc_history.append((epoch + 1, current_acc))
            ctrl.record_acc(epoch=epoch + 1, acc=current_acc)

            if (epoch + 1) % 100 == 0:
                log_print(f"  [growing] ep={epoch+1}: N={model.n_particles}, "
                          f"acc={current_acc:.4f}, best={best_acc:.4f}, "
                          f"stopped={ctrl.growth_stopped}, "
                          f"time={time.time()-t0:.0f}s")

        # 生长检查
        if (ctrl.should_check(epoch + 1) and
                model.n_particles < ctrl.max_nodes):
            # cooldown 刚结束？评估上次生长效果
            if ctrl._last_growth_epoch > 0 and not ctrl._in_cooldown:
                effective = ctrl.is_growth_effective(current_acc)
                ctrl.record_growth_result(effective=effective)
                log_print(f"  [growth eval] ep={epoch+1}: "
                          f"acc={current_acc:.4f} vs before={ctrl._acc_before_growth:.4f}, "
                          f"effective={effective}, fails={ctrl._consecutive_fails}")
                if ctrl.growth_stopped:
                    log_print(f"  [growth STOPPED] 连续 {ctrl.max_fail} 次无效生长")
                    continue

            if ctrl.should_grow():
                # 误差归因
                parent_idx = model.find_worst_particle(train_x, train_y)
                acc_before = current_acc
                model.grow(parent_idx=parent_idx, epoch=epoch + 1)
                n_particles_history.append((epoch + 1, model.n_particles))

                # 重建 optimizer（高 lr Phase 1 给新粒子位置重组）
                optimizer = make_optimizer(high_lr=True)
                phase1_end_epoch = epoch + 1 + phase1_duration

                ctrl.record_growth(epoch=epoch + 1, acc_before=acc_before)
                log_print(f"  [GROW] ep={epoch+1}: N={model.n_particles}, "
                          f"parent={parent_idx}, acc_before={acc_before:.4f}")

    return {
        'best_acc': best_acc,
        'final_acc': acc_history[-1][1] if acc_history else 0,
        'n_params': sum(p.numel() for p in model.parameters()),
        'final_n_particles': model.n_particles,
        'acc_history': acc_history,
        'n_particles_history': n_particles_history,
        'growth_history': model.growth_history,
        'time_sec': time.time() - t0,
    }


def main():
    log_print("=" * 60)
    log_print("Step 60: 粒子自动生长验证")
    log_print("=" * 60)

    train_x, train_y, test_x, test_y = load_mnist()
    N_EPOCHS = 4000
    SEED = 42
    results = {}

    # 1. Fixed baselines
    for n in [4, 16, 32]:
        label = f"fixed-{n}"
        log_print(f"\n{'='*50}")
        log_print(f"{label}")
        log_print(f"{'='*50}")
        results[label] = train_fixed(
            n, train_x, train_y, test_x, test_y,
            n_epochs=N_EPOCHS, seed=SEED, label=label)
        log_print(f"  → best_acc={results[label]['best_acc']:.4f}")

    # 2. Growing
    log_print(f"\n{'='*50}")
    log_print("growing (N_init=4)")
    log_print(f"{'='*50}")
    results['growing'] = train_growing(
        train_x, train_y, test_x, test_y,
        n_epochs=N_EPOCHS, seed=SEED)
    gr = results['growing']
    log_print(f"  → best_acc={gr['best_acc']:.4f}, "
              f"final_N={gr['final_n_particles']}, "
              f"growth_events={len(gr['growth_history'])}")

    # 3. 汇总
    log_print(f"\n{'='*60}")
    log_print("汇总:")
    log_print(f"{'组':<15} {'N':>5} {'best_acc':>10} {'时间(s)':>10}")
    log_print("-" * 45)
    for name in ['fixed-4', 'fixed-16', 'fixed-32', 'growing']:
        r = results[name]
        n = r.get('final_n_particles', r.get('n_particles', '?'))
        log_print(f"{name:<15} {n:>5} {r['best_acc']:>10.4f} {r['time_sec']:>10.0f}")

    # 成功标准评估
    final_n = gr['final_n_particles']
    # 找到最接近的 fixed baseline
    fixed_key = f"fixed-{final_n}" if f"fixed-{final_n}" in results else None
    if fixed_key is None:
        # 用最近的
        fixed_key = min(['fixed-4', 'fixed-16', 'fixed-32'],
                        key=lambda k: abs(results[k]['n_particles'] - final_n))
    target_acc = results[fixed_key]['best_acc'] * 0.9
    growing_acc = gr['best_acc']
    success = growing_acc >= target_acc
    log_print(f"\n成功标准: growing({growing_acc:.4f}) >= "
              f"90% of {fixed_key}({results[fixed_key]['best_acc']:.4f}) = {target_acc:.4f}")
    log_print(f"结果: {'✓ 通过' if success else '✗ 未通过'}")

    # 生长事件详情
    log_print(f"\n生长事件:")
    for gh in gr['growth_history']:
        log_print(f"  ep={gh['epoch']}: parent={gh['parent_idx']}, "
                  f"pos=({gh['new_pos'][0]:.2f},{gh['new_pos'][1]:.2f})")

    # JSON
    save_data = {
        'config': {
            'n_epochs': N_EPOCHS, 'seed': SEED,
            'growth': {'check_interval': 100, 'cooldown': 200,
                       'improve_threshold': 0.01, 'max_fail': 2,
                       'max_nodes': 64, 'acc_delta': 0.005},
        },
        'results': {k: {kk: vv for kk, vv in v.items()
                        if kk not in ('acc_history', 'n_particles_history')}
                    for k, v in results.items()},
        'acc_history': {k: v['acc_history'] for k, v in results.items()},
        'growing_particles': gr.get('n_particles_history', []),
    }
    with open('devlog/log/step60-particle-growth.json', 'w') as f:
        json.dump(save_data, f, indent=2)

    # 图
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左：精度曲线
    ax = axes[0]
    colors = {'fixed-4': '#d62728', 'fixed-16': '#ff7f0e',
              'fixed-32': '#2ca02c', 'growing': '#1f77b4'}
    for name in ['fixed-4', 'fixed-16', 'fixed-32', 'growing']:
        r = results[name]
        if r['acc_history']:
            epochs, accs = zip(*r['acc_history'])
            ax.plot(epochs, accs, label=f"{name} (best={r['best_acc']:.3f})",
                    color=colors[name], alpha=0.8)
    # 生长事件标记
    for gh in gr['growth_history']:
        ax.axvline(x=gh['epoch'], color='#1f77b4', linestyle='--', alpha=0.3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Test Accuracy')
    ax.set_title('Accuracy: Growing vs Fixed')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # 右：粒子数量变化
    ax = axes[1]
    if gr.get('n_particles_history'):
        eps, ns = zip(*gr['n_particles_history'])
        # 阶梯图
        ax.step(eps, ns, where='post', color='#1f77b4', linewidth=2)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Number of Particles')
        ax.set_title('Particle Count Over Training')
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('devlog/log/step60-particle-growth.png', dpi=150)

    log_print(f"\nJSON → devlog/log/step60-particle-growth.json")
    log_print(f"曲线 → devlog/log/step60-particle-growth.png")
    log_print(f"\n{'='*60}")
    log_print("Step 60 完成")
    log_print(f"{'='*60}")


if __name__ == '__main__':
    main()
