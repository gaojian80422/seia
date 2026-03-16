"""MNIST 参数扫描 — 分阶段递进实验

Phase 1: Width 扫描（32→64→128→256）
Phase 2: 最优 width + 多层 PC（2/3 层）
Phase 3: 最优配置 + EXPAND 生长
Phase 4: 最优配置 + 对抗双路径

用法:
    bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/sweep_mnist.py'
"""
import sys
import os
import copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.genome import LayerGene
from experiments.runner import ExperimentConfig, ExperimentRunner


def width_sweep() -> list[ExperimentConfig]:
    """Phase 1: Width 扫描"""
    return [
        ExperimentConfig(name=f"width={w}", width=w)
        for w in [32, 64, 128, 256]
    ]


def depth_sweep(best_width: int) -> list[ExperimentConfig]:
    """Phase 2: 最优 width + 多层 PC"""
    configs = []
    for n_layers in [2, 3]:
        layers = [
            LayerGene("linear", out_features=best_width, activation="tanh")
            for _ in range(n_layers)
        ]
        configs.append(ExperimentConfig(
            name=f"w={best_width}_layers={n_layers}",
            width=best_width,
            layers=layers,
        ))
    return configs


def expand_sweep(best_width: int,
                 best_layers: list[LayerGene] | None) -> list[ExperimentConfig]:
    """Phase 3: EXPAND 生长"""
    return [ExperimentConfig(
        name=f"w={best_width}_expand",
        width=best_width,
        layers=copy.deepcopy(best_layers) if best_layers else None,
        expand_warmup_min=20,
        expand_z_threshold=1.5,
    )]


def adversarial_sweep(best_width: int,
                      best_layers: list[LayerGene] | None) -> list[ExperimentConfig]:
    """Phase 4: 对抗双路径（所有层启用，后续可根据结果尝试部分层启用）"""
    adv_layers = copy.deepcopy(best_layers) if best_layers else [
        LayerGene("linear", out_features=best_width, activation="tanh")
    ]
    for layer in adv_layers:
        layer.adversarial = True
    return [ExperimentConfig(
        name=f"w={best_width}_adversarial",
        width=best_width,
        layers=adv_layers,
    )]


def pick_best(results: list) -> tuple[int, list[LayerGene] | None]:
    """从结果中提取最优 width 和 layers"""
    best = max(results, key=lambda r: r.test_accuracy)
    return best.config.width, best.config.layers


if __name__ == "__main__":
    runner = ExperimentRunner()
    print("=" * 60)
    print("Phase 1: Width 扫描")
    print("=" * 60)
    results = runner.sweep(width_sweep())
    best_width, best_layers = pick_best(results)
    print(f"\n最优: width={best_width}")
    print("\n后续 Phase 请根据结果手动调用:")
    print(f"  Phase 2: depth_sweep({best_width})")
    print(f"  Phase 3: expand_sweep({best_width}, ...)")
    print(f"  Phase 4: adversarial_sweep({best_width}, ...)")
