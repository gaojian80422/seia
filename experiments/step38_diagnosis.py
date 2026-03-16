"""Step 38 诊断: 分析 gain 崩塌根因 + 测试观测归一化"""
import sys
sys.path.insert(0, "/root/gaojian/working/seia")

import torch
from src.cell import Cell
from src.genome import Genome, SEED_GENOME
from src.receptor import Receptor, ObservationFrame
import copy


def make_cell(width=32):
    genome = copy.deepcopy(SEED_GENOME)
    genome.width = width
    genome.activation = "tanh"
    genome.inference_steps = 10
    genome.inference_alpha = 0.1
    genome.lr = 0.01
    genome.developmental.homeo_tau = 50.0
    genome.developmental.homeo_target = 0.3
    receptor = Receptor(offset=0, length=width, stride=1)
    return Cell(genome, receptor)


def diagnosis_1_gain_feedback_loop():
    """诊断 1: gain 监控 mu 但作用于 prediction — 反馈环断裂"""
    print("=" * 60)
    print("诊断 1: gain 反馈环断裂")
    print("  gain 监控 mean(|mu|)，但只缩放 predict() 输出")
    print("  mu 不受 gain 影响 → 持续增大 → gain 持续缩小 → 崩塌")
    print("=" * 60)

    torch.manual_seed(42)
    signal = torch.randn(32)
    cell = make_cell()

    print(f"\n{'step':>5} {'mu_act':>8} {'gain':>8} {'pred_range':>14} {'error':>8}")
    print("-" * 50)

    for t in range(200):
        obs = ObservationFrame(signal, t)
        cell.infer(obs=obs)
        cell.learn()

        mu_act = cell.pc_layers[0].mu.abs().mean().item()
        gain = cell.pc_layers[0].gain
        pred = cell.predict()
        pred_range = f"[{pred.min():.3f},{pred.max():.3f}]"
        err = cell.epsilon.norm().item()

        cell.update_homeostasis()

        if t in [0, 1, 5, 10, 20, 50, 100, 199]:
            print(f"{t:>5} {mu_act:>8.4f} {gain:>8.4f} {pred_range:>14} {err:>8.4f}")


def diagnosis_2_representation_limit():
    """诊断 2: tanh 输出范围限制 — 理论误差下界"""
    print("\n" + "=" * 60)
    print("诊断 2: tanh 输出范围的理论误差下界")
    print("  target 中 |y_i| > 1 的分量，tanh 永远无法精确表达")
    print("=" * 60)

    torch.manual_seed(42)
    signals = {
        "randn": torch.randn(32),
        "randn*3": torch.randn(32) * 3,
        "ones*2": torch.ones(32) * 2,
        "uniform[0,1]": torch.rand(32),
    }

    for name, sig in signals.items():
        clipped = sig.clamp(-1, 1)
        theoretical_floor = (sig - clipped).norm().item()
        outside_count = (sig.abs() > 1).sum().item()
        print(f"  {name:<15} 范围[{sig.min():.2f},{sig.max():.2f}]  "
              f"超范围维度: {outside_count}/32  理论误差下界: {theoretical_floor:.4f}")


def diagnosis_3_obs_normalization():
    """诊断 3: 观测归一化 — 是否能真正解决问题"""
    print("\n" + "=" * 60)
    print("诊断 3: 观测归一化效果验证")
    print("  将观测缩放到 [-0.8, 0.8]（tanh 线性区），测试学习效果")
    print("=" * 60)

    torch.manual_seed(42)
    signal_raw = torch.randn(32)

    # 归一化到 [-0.8, 0.8]
    scale = 0.8 / signal_raw.abs().max()
    signal_norm = signal_raw * scale

    configs = [
        ("原始 randn (无归一化, 无gain)", signal_raw, False),
        ("原始 randn (无归一化, 有gain)", signal_raw, True),
        ("归一化到 ±0.8 (无gain)", signal_norm, False),
        ("归一化到 ±0.8 (有gain)", signal_norm, True),
    ]

    for label, signal, use_gain in configs:
        cell = make_cell()
        for t in range(200):
            obs = ObservationFrame(signal, t)
            cell.infer(obs=obs)
            cell.learn()
            cell.record_error()
            if use_gain:
                cell.update_homeostasis()

        err = cell.epsilon.norm().item()
        gain = cell.pc_layers[0].gain
        print(f"  {label:<40} final_err={err:.4f}  gain={gain:.4f}")


if __name__ == "__main__":
    diagnosis_1_gain_feedback_loop()
    diagnosis_2_representation_limit()
    diagnosis_3_obs_normalization()
