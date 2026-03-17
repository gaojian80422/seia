"""粒子自组织最小验证实验 (Step 45)

核心问题：连续空间中的粒子通过位置漂移+局部交互，
能否自组织出比固定连接更有效的计算结构？

三组对照（相同参数量）：
(1) fixed-random: 固定位置 + 随机连接 → 基线
(2) fixed-spatial: 固定位置 + 邻近连接 → 空间结构但不漂移
(3) learnable-spatial: 可学习位置 + 邻近连接 → 完整粒子系统

任务：2D → 1D 多模式回归
如果 (3) > (2) > (1)，说明空间自组织有计算价值。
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

# 日志
os.makedirs('devlog/log', exist_ok=True)
LOG_PATH = 'devlog/log/v6-particle-selforg.log'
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


# === 数据 ===

def make_regression_data(n_train: int = 2000, n_test: int = 500,
                         seed: int = 42) -> tuple:
    """多模式回归：y = 0.5*sin(3x1) + 0.5*cos(3x2) + 0.3*sin(5*x1*x2)"""
    rng = np.random.RandomState(seed)

    def f(x: np.ndarray) -> np.ndarray:
        return (0.5 * np.sin(3 * x[:, 0])
                + 0.5 * np.cos(3 * x[:, 1])
                + 0.3 * np.sin(5 * x[:, 0] * x[:, 1]))

    x_train = rng.uniform(-1, 1, (n_train, 2)).astype(np.float32)
    y_train = f(x_train).astype(np.float32)
    x_test = rng.uniform(-1, 1, (n_test, 2)).astype(np.float32)
    y_test = f(x_test).astype(np.float32)

    return (torch.from_numpy(x_train).to(DEVICE),
            torch.from_numpy(y_train).to(DEVICE),
            torch.from_numpy(x_test).to(DEVICE),
            torch.from_numpy(y_test).to(DEVICE))


# === 模型 ===

class ParticleNetwork(nn.Module):
    """粒子网络：N 个粒子在 2D 空间中，通过局部交互计算。

    每个粒子有：
    - 2D 位置（可学习或固定）
    - 可学习嵌入向量（专化机制）

    共享参数：输入投影、消息传递变换、输出读出。
    """

    def __init__(self, n_particles: int, d_in: int, d_out: int, d_hidden: int,
                 radius: float, connectivity: str = 'spatial',
                 learnable_pos: bool = False, n_mp_rounds: int = 2,
                 random_edge_prob: float = 0.2, seed: int = 42):
        super().__init__()
        self.n_particles = n_particles
        self.d_hidden = d_hidden
        self.radius = radius
        self.connectivity = connectivity
        self.n_mp_rounds = n_mp_rounds

        rng = torch.Generator().manual_seed(seed)

        # 粒子位置
        init_pos = torch.rand(n_particles, 2, generator=rng)
        if learnable_pos:
            self.positions = nn.Parameter(init_pos.clone())
        else:
            self.register_buffer('positions', init_pos)

        # 粒子嵌入（专化机制）
        self.particle_embed = nn.Parameter(
            torch.randn(n_particles, d_hidden, generator=rng) * 0.1)

        # 共享参数
        self.input_proj = nn.Linear(d_in, d_hidden)

        # 消息传递层（每轮独立参数）
        self.mp_layers = nn.ModuleList([
            nn.Linear(d_hidden * 2, d_hidden) for _ in range(n_mp_rounds)
        ])

        # 读出
        self.readout = nn.Sequential(
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_out),
        )

        # 随机连接矩阵（仅 fixed-random 用）
        if connectivity == 'random':
            rand_adj = torch.rand(n_particles, n_particles, generator=rng)
            rand_adj = (rand_adj < random_edge_prob).float()
            rand_adj = rand_adj * (1 - torch.eye(n_particles))
            # 对称化
            rand_adj = ((rand_adj + rand_adj.t()) > 0).float()
            self.register_buffer('random_adj', rand_adj)

    def _get_adjacency(self) -> torch.Tensor:
        """计算邻接矩阵。空间连接使用可微的 sigmoid 软阈值。"""
        if self.connectivity == 'random':
            return self.random_adj

        pos = self.positions
        diff = pos.unsqueeze(0) - pos.unsqueeze(1)  # (N, N, 2)
        dist = torch.norm(diff + 1e-8, dim=-1)  # (N, N), +eps 防止零距离梯度问题
        # 可微软阈值：sigmoid((radius - dist) / temperature)
        # temperature 控制过渡带宽度，越小越接近硬阈值
        temperature = self.radius * 0.15
        adj = torch.sigmoid((self.radius - dist) / temperature)
        adj = adj * (1 - torch.eye(self.n_particles, device=adj.device))
        return adj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (batch, d_in) -> (batch, d_out)"""
        # 输入投影 + 粒子嵌入
        h = self.input_proj(x)  # (batch, d_hidden)
        h = h.unsqueeze(1) + self.particle_embed.unsqueeze(0)  # (batch, N, d_hidden)
        h = F.relu(h)

        # 邻接矩阵
        adj = self._get_adjacency()  # (N, N)
        degree = adj.sum(dim=1, keepdim=True).clamp(min=1)
        adj_norm = adj / degree  # (N, N)

        # 消息传递
        for mp_layer in self.mp_layers:
            neighbor_h = torch.matmul(adj_norm, h)  # (batch, N, d_hidden)
            combined = torch.cat([h, neighbor_h], dim=-1)  # (batch, N, d_hidden*2)
            h = F.relu(mp_layer(combined))  # (batch, N, d_hidden)

        # 读出：均值池化
        out = h.mean(dim=1)  # (batch, d_hidden)
        return self.readout(out).squeeze(-1)  # (batch,)


# === 训练 ===

def train_and_eval(model: nn.Module, train_x: torch.Tensor, train_y: torch.Tensor,
                   test_x: torch.Tensor, test_y: torch.Tensor,
                   n_epochs: int = 500, batch_size: int = 128,
                   lr: float = 0.003) -> dict:
    """训练并返回结果。"""
    model = model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    n_train = len(train_x)
    train_losses = []
    test_checkpoints = []

    for epoch in range(n_epochs):
        model.train()
        perm = torch.randperm(n_train, device=DEVICE)
        epoch_loss = 0.0
        n_batches = 0

        for i in range(0, n_train, batch_size):
            idx = perm[i:i + batch_size]
            bx, by = train_x[idx], train_y[idx]

            optimizer.zero_grad()
            pred = model(bx)
            loss = F.mse_loss(pred, by)
            loss.backward()
            optimizer.step()

            # 位置限制在 [0,1]²
            if isinstance(getattr(model, 'positions', None), nn.Parameter):
                with torch.no_grad():
                    model.positions.clamp_(0, 1)

            epoch_loss += loss.item()
            n_batches += 1

        train_losses.append(epoch_loss / n_batches)

        # 定期测试
        if (epoch + 1) % 100 == 0:
            model.eval()
            with torch.no_grad():
                test_loss = F.mse_loss(model(test_x), test_y).item()
            test_checkpoints.append((epoch + 1, test_loss))

    # 最终测试
    model.eval()
    with torch.no_grad():
        final_mse = F.mse_loss(model(test_x), test_y).item()

    pos = model.positions.detach().cpu().numpy()

    return {
        'train_losses': train_losses,
        'test_checkpoints': test_checkpoints,
        'final_test_mse': final_mse,
        'final_positions': pos.tolist(),
    }


def analyze_connectivity(model: ParticleNetwork) -> dict:
    """分析粒子连接情况。"""
    adj = model._get_adjacency().detach().cpu().numpy()
    degrees = adj.sum(axis=1)
    return {
        'avg_degree': float(degrees.mean()),
        'min_degree': float(degrees.min()),
        'max_degree': float(degrees.max()),
        'n_edges': int(adj.sum()),
    }


# === 主函数 ===

def main():
    N_PARTICLES = 32
    D_HIDDEN = 16
    RADIUS = 0.25
    N_EPOCHS = 500
    N_SEEDS = 5
    LR = 0.003
    RANDOM_EDGE_PROB = 0.2  # 匹配空间连接的平均密度 (pi*0.25^2 ~ 0.20)

    log_print("=" * 70)
    log_print("粒子自组织最小验证实验 (Step 45)")
    log_print("=" * 70)
    log_print(f"N_PARTICLES={N_PARTICLES}, D_HIDDEN={D_HIDDEN}, RADIUS={RADIUS}")
    log_print(f"N_EPOCHS={N_EPOCHS}, N_SEEDS={N_SEEDS}, LR={LR}")
    log_print(f"RANDOM_EDGE_PROB={RANDOM_EDGE_PROB}")

    conditions = {
        'fixed-random':     {'connectivity': 'random',  'learnable_pos': False},
        'fixed-spatial':    {'connectivity': 'spatial',  'learnable_pos': False},
        'learnable-spatial': {'connectivity': 'spatial', 'learnable_pos': True},
    }

    all_results = {name: [] for name in conditions}

    for seed in range(N_SEEDS):
        log_print(f"\n--- Seed {seed} ---")
        train_x, train_y, test_x, test_y = make_regression_data(seed=seed)

        for cond_name, cond_params in conditions.items():
            torch.manual_seed(seed)
            model = ParticleNetwork(
                n_particles=N_PARTICLES, d_in=2, d_out=1, d_hidden=D_HIDDEN,
                radius=RADIUS, seed=seed,
                random_edge_prob=RANDOM_EDGE_PROB,
                **cond_params,
            )

            result = train_and_eval(
                model, train_x, train_y, test_x, test_y,
                n_epochs=N_EPOCHS, lr=LR,
            )

            conn = analyze_connectivity(model)
            result['connectivity'] = conn
            all_results[cond_name].append(result)

            log_print(f"  {cond_name:20s}: MSE={result['final_test_mse']:.6f}, "
                      f"avg_degree={conn['avg_degree']:.1f}")

    # === 汇总 ===
    log_print(f"\n{'=' * 70}")
    log_print("Summary (mean +/- std over seeds)")
    log_print(f"{'=' * 70}")

    summary = {}
    for name in conditions:
        mses = [r['final_test_mse'] for r in all_results[name]]
        mean_mse = float(np.mean(mses))
        std_mse = float(np.std(mses))
        summary[name] = {'mean_mse': mean_mse, 'std_mse': std_mse,
                         'all_mse': [float(m) for m in mses]}
        log_print(f"  {name:20s}: MSE = {mean_mse:.6f} +/- {std_mse:.6f}")

    # 参数量
    torch.manual_seed(0)
    sample = ParticleNetwork(N_PARTICLES, 2, 1, D_HIDDEN, RADIUS,
                             learnable_pos=True, seed=0)
    n_params = sum(p.numel() for p in sample.parameters())
    log_print(f"\nTotal parameters (learnable-spatial): {n_params}")
    log_print(f"  其中 positions: {N_PARTICLES * 2} ({N_PARTICLES * 2 / n_params * 100:.1f}%)")

    # 关键对比
    log_print(f"\n--- Key Comparisons ---")
    fr = summary['fixed-random']['mean_mse']
    fs = summary['fixed-spatial']['mean_mse']
    ls = summary['learnable-spatial']['mean_mse']

    log_print(f"  fixed-spatial vs fixed-random:  {((fr - fs) / fr * 100):+.1f}% "
              f"({'spatial helps' if fs < fr else 'spatial hurts'})")
    log_print(f"  learnable vs fixed-spatial:     {((fs - ls) / fs * 100):+.1f}% "
              f"({'learning helps' if ls < fs else 'learning hurts'})")
    log_print(f"  learnable vs fixed-random:      {((fr - ls) / fr * 100):+.1f}% "
              f"({'overall better' if ls < fr else 'overall worse'})")

    # 判定
    log_print(f"\n--- Verdict ---")
    if ls < fs < fr:
        verdict = "positive"
        log_print("POSITIVE: (3) < (2) < (1) — 空间自组织有计算价值")
    elif ls < fs and ls < fr:
        verdict = "partial-positive"
        log_print("PARTIAL: learnable-spatial 最好，但固定空间未胜过随机")
    elif ls < fr:
        verdict = "weak-positive"
        log_print("WEAK: learnable-spatial 优于随机基线，但差异可能不显著")
    else:
        verdict = "negative"
        log_print("NEGATIVE: 可学习位置没有优势，空间自组织在此任务上无效")

    # 位置漂移分析
    log_print(f"\n--- Position Drift Analysis (last seed) ---")
    rng = torch.Generator().manual_seed(N_SEEDS - 1)
    init_pos = torch.rand(N_PARTICLES, 2, generator=rng).numpy()
    final_pos = np.array(all_results['learnable-spatial'][-1]['final_positions'])
    drift = np.linalg.norm(final_pos - init_pos, axis=1)
    log_print(f"  mean drift: {drift.mean():.4f}")
    log_print(f"  max drift:  {drift.max():.4f}")
    log_print(f"  min drift:  {drift.min():.4f}")

    # 保存 JSON
    save_data = {
        'config': {
            'n_particles': N_PARTICLES, 'd_hidden': D_HIDDEN, 'radius': RADIUS,
            'n_epochs': N_EPOCHS, 'n_seeds': N_SEEDS, 'lr': LR,
            'random_edge_prob': RANDOM_EDGE_PROB,
        },
        'summary': summary,
        'verdict': verdict,
        'n_params': n_params,
    }
    with open('devlog/log/v6-particle-selforg.json', 'w') as f:
        json.dump(save_data, f, indent=2)
    log_print(f"\nData -> devlog/log/v6-particle-selforg.json")

    # === 画图 ===
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # (1) 学习曲线
        ax = axes[0]
        style = {'fixed-random': ('#d62728', '--'),
                 'fixed-spatial': ('#ff7f0e', '-.'),
                 'learnable-spatial': ('#2ca02c', '-')}
        for name, (color, ls) in style.items():
            curves = [r['train_losses'] for r in all_results[name]]
            mean_curve = np.mean(curves, axis=0)
            ax.plot(mean_curve, label=name, color=color, linestyle=ls, alpha=0.8)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Train MSE')
        ax.set_title('Learning Curves')
        ax.legend(fontsize=8)
        ax.set_yscale('log')

        # (2) 最终 MSE 柱状图
        ax = axes[1]
        names = list(conditions.keys())
        means = [summary[n]['mean_mse'] for n in names]
        stds = [summary[n]['std_mse'] for n in names]
        colors = ['#d62728', '#ff7f0e', '#2ca02c']
        bars = ax.bar(range(3), means, yerr=stds, color=colors, alpha=0.8,
                      capsize=5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(['fixed\nrandom', 'fixed\nspatial', 'learnable\nspatial'],
                           fontsize=9)
        ax.set_ylabel('Test MSE')
        ax.set_title('Final Test MSE (lower = better)')
        # 数值标注
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f'{m:.5f}', ha='center', va='bottom', fontsize=8)

        # (3) 粒子位置漂移
        ax = axes[2]
        ax.scatter(init_pos[:, 0], init_pos[:, 1], c='gray', alpha=0.4,
                   s=30, label='initial', zorder=2)
        ax.scatter(final_pos[:, 0], final_pos[:, 1], c='#2ca02c',
                   s=50, label='learned', zorder=3)
        for i in range(N_PARTICLES):
            ax.annotate('', xy=(final_pos[i, 0], final_pos[i, 1]),
                        xytext=(init_pos[i, 0], init_pos[i, 1]),
                        arrowprops=dict(arrowstyle='->', color='gray',
                                        alpha=0.3, lw=0.8))
        # 画邻近连接
        for i in range(N_PARTICLES):
            for j in range(i + 1, N_PARTICLES):
                d = np.linalg.norm(final_pos[i] - final_pos[j])
                if d < RADIUS:
                    ax.plot([final_pos[i, 0], final_pos[j, 0]],
                            [final_pos[i, 1], final_pos[j, 1]],
                            color='#2ca02c', alpha=0.15, lw=0.5, zorder=1)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(-0.05, 1.05)
        ax.set_aspect('equal')
        ax.set_title('Particle Position Drift')
        ax.legend(fontsize=8)

        fig.suptitle(f'Particle Self-Organization (verdict: {verdict})',
                     fontsize=12, fontweight='bold')
        fig.tight_layout()
        fig.savefig('devlog/log/v6-particle-selforg.png', dpi=150,
                    bbox_inches='tight')
        log_print(f"Plot -> devlog/log/v6-particle-selforg.png")
    except ImportError:
        log_print("matplotlib unavailable")


if __name__ == '__main__':
    main()
