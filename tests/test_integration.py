"""Phase A 集成测试: 单 Cell PC 循环端到端验证"""
import torch
import pytest
from src.cell import Cell, CellState
from src.genome import SEED_GENOME, Genome, LayerGene
from src.receptor import Receptor, ObservationFrame
from src.config import SystemConfig
import copy


class TestSingleCellPCCycle:
    def test_learn_constant_signal(self):
        """单 Cell 学习恒定信号: 误差应收敛到零附近"""
        # activation=none 使输出无界，能精确拟合任意信号 — spec §4.2a 解析梯度路径
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="none")],
            width=32, pi_bandwidth=8, lr=0.01, inference_steps=10, inference_alpha=0.1,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        signal = torch.randn(16)
        obs = ObservationFrame(raw=signal, timestamp=0)

        errors = []
        for step in range(200):
            cell.mu.zero_()
            cell.infer(obs)
            cell.record_error()
            cell.learn()
            errors.append(cell.epsilon.norm().item())

        # 误差应显著下降
        assert errors[-1] < errors[0] * 0.1

    def test_pc_inference_converges(self):
        """推理迭代应收敛（μ 变化量递减）"""
        genome = copy.deepcopy(SEED_GENOME)
        genome.inference_steps = 1  # 手动控制
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)

        cell.mu.zero_()
        changes = []
        for _ in range(30):
            mu_old = cell.mu.clone()
            cell.infer(obs, steps=1)
            changes.append((cell.mu - mu_old).norm().item())
        # 变化量应递减
        assert changes[-1] < changes[0]

    def test_multi_layer_cell(self):
        """多层生成模型 Cell 也能学习"""
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8, lr=0.005,
            inference_steps=15, inference_alpha=0.05,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        signal = torch.randn(16)
        obs = ObservationFrame(raw=signal, timestamp=0)

        errors = []
        for _ in range(300):
            cell.mu.zero_()
            cell.infer(obs)
            cell.learn()
            errors.append(cell.epsilon.norm().item())
        assert errors[-1] < errors[0] * 0.5

    def test_genome_mutation_produces_working_cell(self):
        """变异后的基因组仍能构建可工作的 Cell"""
        from src.genome import mutate_numeric
        parent_genome = copy.deepcopy(SEED_GENOME)
        child_genome = mutate_numeric(parent_genome)
        cell = Cell(genome=child_genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell.infer(obs)
        cell.learn()
        # 不抛异常即通过
