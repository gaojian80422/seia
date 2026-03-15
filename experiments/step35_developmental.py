"""Step 35 发育式演化验证实验

阶段 1: 稳态可塑性验证 — tanh + ShiftSequence 能否收敛
阶段 2: 多机制组合验证 — 完整发育式演化
对照组: 退化参数（= 旧行为）

注意: ShiftSequenceGenerator 接口为 get_frame(t)，每帧返回 one-hot 向量。
实验使用 [current, next_frame] 拼接作为观测（教系统学会预测下一步）。
"""
import torch
import sys
sys.path.insert(0, '.')
from src.system import System
from src.config import SystemConfig
from src.genome import Genome, LayerGene, DevelopmentalGene, SEED_GENOME
from src.receptor import ObservationFrame
from src.data import ShiftSequenceGenerator


def run_experiment(name: str, genome: Genome, n_steps: int = 500) -> System:
    """运行单个实验，返回运行后的 System 对象

    Args:
        name: 实验名称（用于打印）
        genome: 种子基因组
        n_steps: 运行步数

    Returns:
        运行后的 System 实例
    """
    print(f"\n{'='*60}")
    print(f"实验: {name}")
    print(f"{'='*60}")

    config = SystemConfig(max_cells=20)
    # 感知宽度 32，obs_dim=64 = current(32) + next_frame(32)
    gen = ShiftSequenceGenerator(width=32)
    system = System(obs_dim=64, config=config, seed_genome=genome)

    for step in range(n_steps):
        # 构建 [current, next_frame] 拼接帧，让系统学习预测下一帧
        current = gen.get_frame(step)
        next_frame = gen.get_frame(step + 1)
        obs_data = torch.cat([current, next_frame])
        system.step(ObservationFrame(obs_data, step))

        if step % 100 == 0:
            cell = system.cells[0]
            # 取最近一条误差记录
            error = list(cell.error_history)[-1] if cell.error_history else float('inf')
            # 各层 gain（稳态可塑性效果）
            gains = [layer.gain for layer in cell.pc_layers]
            gains_str = ", ".join(f"{g:.4f}" for g in gains)
            print(f"  Step {step:4d} | Cells={len(system.cells):2d} | "
                  f"Error={error:.4f} | Gain=[{gains_str}] | "
                  f"States={[c.state.name for c in system.cells]}")

    print(f"\n最终: Cells={len(system.cells)}, "
          f"States={[c.state.name for c in system.cells]}")
    return system


def main():
    """运行三组对比实验"""

    # 对照组：退化参数（禁用新机制，近似旧行为）
    degraded_genome = Genome(
        layers=[LayerGene("linear", out_features=32, activation="tanh")],
        width=32,
        developmental=DevelopmentalGene(
            lateral_inhibition_strength=0.0,
            complexity_alpha=0.0,
            expand_aggression=0.33,
            recycle_buffer_steps=0,
        ),
    )
    run_experiment("对照组（退化参数）", degraded_genome)

    # 实验组：完整发育式演化（全部默认值）
    full_genome = Genome(
        layers=[LayerGene("linear", out_features=32, activation="tanh")],
        width=32,
        developmental=DevelopmentalGene(),  # 稳态可塑性 + 侧向抑制 + 竞争回收全开
    )
    run_experiment("实验组（发育式演化）", full_genome)

    # 基线组：无激活函数（验证无 tanh 饱和时的基线收敛）
    none_genome = Genome(
        layers=[LayerGene("linear", out_features=32, activation="none")],
        width=32,
        developmental=DevelopmentalGene(),
    )
    run_experiment("基线组（activation=none）", none_genome)

    print("\n所有实验完成。")


if __name__ == "__main__":
    main()
