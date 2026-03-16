"""Step 38: 验证稳态可塑性对 tanh 饱和的改善效果

复现 Step 34 场景（单 Cell + randn 信号 + tanh），对比有/无 gain 调节。

实验矩阵:
  A) tanh 无 gain（基线，应复现 Step 34 的 ~1.39）
  B) tanh + gain 更新（稳态可塑性）
  C) tanh + gain + 多种信号类型（randn*1, randn*3, ones*2）

成功标准:
  H1: gain 组最终误差 < 无 gain 组最终误差（显著改善）
  H2: gain 值在实验结束时 < 1.0（说明确实在压缩饱和输入）
  H3: 误差曲线呈下降趋势（而非 Step 34 的平坦）
"""
import sys
sys.path.insert(0, "/root/gaojian/working/seia")

import torch
from src.cell import Cell
from src.genome import Genome, SEED_GENOME
from src.receptor import Receptor, ObservationFrame
import copy


def make_cell(width: int = 32, activation: str = "tanh") -> Cell:
    """创建测试用单 Cell"""
    genome = copy.deepcopy(SEED_GENOME)
    genome.width = width
    genome.activation = activation
    genome.inference_steps = 10
    genome.inference_alpha = 0.1
    genome.lr = 0.01
    genome.developmental.homeo_tau = 50.0  # 加快调节速度，便于观察
    genome.developmental.homeo_target = 0.3
    receptor = Receptor(offset=0, length=width, stride=1)
    return Cell(genome, receptor)


def run_single_experiment(signal: torch.Tensor, use_gain: bool,
                          steps: int = 200, label: str = "") -> dict:
    """运行单次实验

    Args:
        signal: 固定观测信号
        use_gain: 是否启用 gain 更新
        steps: 训练步数
        label: 实验标签
    """
    cell = make_cell(width=signal.shape[0])
    errors = []

    for t in range(steps):
        obs = ObservationFrame(signal, t)
        cell.infer(obs=obs)
        cell.learn()
        cell.record_error()
        if use_gain:
            cell.update_homeostasis()
        err = cell.epsilon.norm().item()
        errors.append(err)

    gains = [layer.gain for layer in cell.pc_layers]
    return {
        "label": label,
        "use_gain": use_gain,
        "initial_error": errors[0],
        "final_error": errors[-1],
        "min_error": min(errors),
        "gains": gains,
        "errors": errors,
    }


def main():
    torch.manual_seed(42)

    print("=" * 60)
    print("Step 38: 稳态可塑性对 tanh 饱和的改善验证")
    print("=" * 60)

    # --- 信号定义 ---
    signals = {
        "randn": torch.randn(32),           # Step 34 原始场景，值超出 [-1,1]
        "randn*3": torch.randn(32) * 3,     # 更极端的饱和
        "ones*2": torch.ones(32) * 2,       # 均匀饱和信号
        "uniform[0,1]": torch.rand(32),     # 在 tanh 范围内（对照）
    }

    results = []

    for sig_name, signal in signals.items():
        sig_range = f"[{signal.min():.2f}, {signal.max():.2f}]"
        print(f"\n--- 信号: {sig_name} 范围: {sig_range} ---")

        # A) 无 gain
        r_no = run_single_experiment(
            signal, use_gain=False,
            label=f"{sig_name} / 无gain"
        )
        # B) 有 gain
        r_yes = run_single_experiment(
            signal, use_gain=True,
            label=f"{sig_name} / 有gain"
        )

        improvement = (r_no["final_error"] - r_yes["final_error"]) / r_no["final_error"] * 100

        print(f"  无 gain: final_err={r_no['final_error']:.4f}  gains={[f'{g:.4f}' for g in r_no['gains']]}")
        print(f"  有 gain: final_err={r_yes['final_error']:.4f}  gains={[f'{g:.4f}' for g in r_yes['gains']]}")
        print(f"  改善: {improvement:+.1f}%")

        results.append((sig_name, r_no, r_yes, improvement))

    # --- 汇总判定 ---
    print("\n" + "=" * 60)
    print("汇总判定")
    print("=" * 60)

    print(f"\n{'信号':<15} {'无gain误差':>10} {'有gain误差':>10} {'改善%':>8} {'gain值':>10} {'H1':>4} {'H2':>4}")
    print("-" * 65)

    h1_pass = 0
    h2_pass = 0
    h3_pass = 0
    total_saturating = 0  # 排除 uniform[0,1] 对照组

    for sig_name, r_no, r_yes, improvement in results:
        gain_str = f"{r_yes['gains'][-1]:.4f}"
        h1 = r_yes["final_error"] < r_no["final_error"]
        h2 = r_yes["gains"][-1] < 1.0

        # H3: 后半段平均误差 < 前半段（说明在学习）
        errs = r_yes["errors"]
        first_half = sum(errs[:100]) / 100
        second_half = sum(errs[100:]) / 100
        h3 = second_half < first_half

        is_saturating = sig_name != "uniform[0,1]"
        if is_saturating:
            total_saturating += 1
            if h1:
                h1_pass += 1
            if h2:
                h2_pass += 1
            if h3:
                h3_pass += 1

        h1_mark = "✓" if h1 else "✗"
        h2_mark = "✓" if h2 else "✗"
        print(f"{sig_name:<15} {r_no['final_error']:>10.4f} {r_yes['final_error']:>10.4f} {improvement:>+7.1f}% {gain_str:>10} {h1_mark:>4} {h2_mark:>4}")

    print(f"\n--- 饱和信号（排除对照组）---")
    print(f"H1 (误差改善): {h1_pass}/{total_saturating}")
    print(f"H2 (gain < 1): {h2_pass}/{total_saturating}")
    print(f"H3 (持续学习): {h3_pass}/{total_saturating}")

    all_pass = h1_pass == total_saturating and h2_pass == total_saturating
    print(f"\n{'✅ 稳态可塑性有效改善 tanh 饱和' if all_pass else '❌ 稳态可塑性效果不足，需进一步分析'}")

    return results


if __name__ == "__main__":
    results = main()
