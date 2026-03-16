"""Step 38: 激活函数可演化验证

Part 1: 各激活函数对不同信号的直接对比（单 Cell）
Part 2: 演化管线中激活函数是否被自然选择
"""
import sys
sys.path.insert(0, "/root/gaojian/working/seia")

import copy
import torch
from src.cell import Cell, CellState
from src.genome import Genome, LayerGene, SEED_GENOME, mutate_structure
from src.receptor import Receptor, ObservationFrame
from src.system import System
from src.config import SystemConfig
from src.data import ShiftSequenceGenerator


def make_cell(width: int = 32, activation: str = "tanh") -> Cell:
    genome = copy.deepcopy(SEED_GENOME)
    genome.width = width
    genome.activation = activation
    genome.layers[0].activation = activation
    genome.inference_steps = 10
    genome.inference_alpha = 0.1
    genome.lr = 0.01
    genome.developmental.homeo_tau = 50.0
    genome.developmental.homeo_target = 0.3
    receptor = Receptor(offset=0, length=width, stride=1)
    return Cell(genome, receptor)


def part1_direct_comparison():
    """Part 1: 各激活函数在不同信号上的表现"""
    print("=" * 60)
    print("Part 1: 各激活函数直接对比（单 Cell, 200 步）")
    print("=" * 60)

    torch.manual_seed(42)
    signals = {
        "randn": torch.randn(32),
        "randn*3": torch.randn(32) * 3,
        "ones*2": torch.ones(32) * 2,
        "uniform[0,1]": torch.rand(32),
    }
    activations = ["tanh", "relu", "gelu", "none"]

    print(f"\n{'信号':<15}", end="")
    for act in activations:
        print(f" {act:>10}", end="")
    print()
    print("-" * 60)

    for sig_name, signal in signals.items():
        print(f"{sig_name:<15}", end="")
        for act in activations:
            cell = make_cell(width=32, activation=act)
            for t in range(200):
                obs = ObservationFrame(signal, t)
                cell.infer(obs=obs)
                cell.learn()
                cell.update_homeostasis()
            err = cell.epsilon.norm().item()
            print(f" {err:>10.4f}", end="")
        print()


def part2_evolution_pipeline():
    """Part 2: 演化管线中的激活函数自然选择"""
    print("\n" + "=" * 60)
    print("Part 2: 演化管线 — 激活函数自然选择")
    print("  观察 EXPAND 分裂产生的子代是否演化出非 tanh 激活")
    print("=" * 60)

    torch.manual_seed(42)

    # 使用 ShiftSequence（obs 值可能超出 [-1,1]）
    gen = ShiftSequenceGenerator(width=32)
    obs_dim = 64  # [current|next]

    config = SystemConfig(device="cpu")
    seed = Genome(
        layers=[LayerGene("linear", out_features=8, activation="tanh")],
        width=8,
    )
    system = System(obs_dim=obs_dim, config=config, seed_genome=seed)

    # 运行 1500 步（给足时间 EXPAND + 自然选择）
    steps = 1500
    for t in range(steps):
        current = gen.get_frame(t)
        next_frame = gen.get_frame(t + 1)
        full_obs = torch.cat([current, next_frame])
        obs = ObservationFrame(raw=full_obs, timestamp=t)
        system.step(obs)

        if (t + 1) % 500 == 0:
            # 统计各 Cell 的激活函数分布
            act_dist = {}
            for cell in system.cells:
                for layer in cell.pc_layers:
                    act_name = type(layer.activation_fn).__name__ if layer.activation_fn else "none"
                    act_dist[act_name] = act_dist.get(act_name, 0) + 1

            n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)
            root_err = system.cells[0].epsilon.norm().item()
            print(f"\n  [step={t+1}] cells={len(system.cells)}, frozen={n_frozen}, root_err={root_err:.4f}")
            print(f"    激活函数分布: {act_dist}")

    # 最终详细报告
    print(f"\n--- 最终 Cell 详情 ---")
    print(f"{'Cell#':>6} {'State':>8} {'Activation':>12} {'Error':>10} {'Gain':>8}")
    print("-" * 50)
    for i, cell in enumerate(system.cells):
        act_name = type(cell.pc_layers[-1].activation_fn).__name__ if cell.pc_layers[-1].activation_fn else "none"
        err = cell.epsilon.norm().item() if cell._observation is not None else float('nan')
        gain = cell.pc_layers[-1].gain
        print(f"{i:>6} {cell.state.name:>8} {act_name:>12} {err:>10.4f} {gain:>8.4f}")


def part3_forced_activation_competition():
    """Part 3: 强制对比 — 同一任务下 tanh vs none 种子的演化表现"""
    print("\n" + "=" * 60)
    print("Part 3: tanh vs none 种子 — 同一管线对比")
    print("=" * 60)

    gen = ShiftSequenceGenerator(width=32)
    obs_dim = 64

    for seed_act in ["tanh", "none"]:
        torch.manual_seed(42)
        config = SystemConfig(device="cpu")
        seed = Genome(
            layers=[LayerGene("linear", out_features=8, activation=seed_act)],
            width=8,
        )
        system = System(obs_dim=obs_dim, config=config, seed_genome=seed)

        errors = []
        for t in range(1000):
            current = gen.get_frame(t)
            next_frame = gen.get_frame(t + 1)
            full_obs = torch.cat([current, next_frame])
            obs = ObservationFrame(raw=full_obs, timestamp=t)
            system.step(obs)
            errors.append(system.cells[0].epsilon.norm().item())

        first_half = sum(errors[:500]) / 500
        second_half = sum(errors[500:]) / 500
        final = sum(errors[-50:]) / 50
        n_cells = len(system.cells)
        n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)

        print(f"\n  seed={seed_act:>5}: first_half={first_half:.4f}, second_half={second_half:.4f}, "
              f"final={final:.4f}, cells={n_cells}, frozen={n_frozen}")


if __name__ == "__main__":
    part1_direct_comparison()
    part2_evolution_pipeline()
    part3_forced_activation_competition()
