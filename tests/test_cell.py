"""测试标准 PC Cell — spec §2, §4"""
import torch
import pytest
from src.cell import Cell, CellState
from src.config import SystemConfig
from src.genome import SEED_GENOME, Genome, LayerGene
from src.receptor import Receptor, ObservationFrame
import copy


@pytest.fixture
def simple_cell():
    genome = copy.deepcopy(SEED_GENOME)
    receptor = Receptor(offset=0, length=16, stride=1)
    return Cell(genome=genome, receptor=receptor)


class TestCellCreation:
    def test_initial_state(self, simple_cell):
        assert simple_cell.state == CellState.ACTIVE
        assert simple_cell.mu.shape == (32,)  # genome.width
        assert simple_cell.parent is None
        assert len(simple_cell.children) == 0

    def test_generative_model_built(self, simple_cell):
        """W 应从 genome 自动构建 — spec §3.3"""
        mu = simple_cell.mu
        pred = simple_cell.W(mu)
        assert pred.shape == (16,)  # receptor.output_dim


class TestInference:
    def test_single_step_updates_mu(self, simple_cell):
        """推理步应更新 μ — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        # μ 应发生变化
        assert not torch.allclose(simple_cell.mu, mu_before)

    def test_inference_reduces_error(self, simple_cell):
        """多步推理应减小预测误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs, steps=1)
        err_1 = simple_cell.epsilon.norm().item()
        simple_cell.mu.zero_()  # 重置
        simple_cell.infer(obs, steps=20)
        err_20 = simple_cell.epsilon.norm().item()
        assert err_20 < err_1

    def test_inference_gradient_direction(self, simple_cell):
        """μ 更新方向: μ + α·Wᵀε — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.mu.zero_()
        observation = simple_cell.receptor.extract(obs)
        pred = simple_cell.W(simple_cell.mu)
        epsilon = observation - pred
        # 手动计算一步
        expected_grad = simple_cell.W[0].weight.T @ epsilon
        simple_cell.infer(obs, steps=1)
        # μ 应沿 Wᵀε 方向移动
        assert torch.dot(simple_cell.mu, expected_grad) > 0


class TestLearning:
    def test_learn_updates_W(self, simple_cell):
        """学习应更新 W 权重 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs)
        w_before = simple_cell.W[0].weight.data.clone()
        simple_cell.learn()
        w_after = simple_cell.W[0].weight.data
        assert not torch.allclose(w_before, w_after)

    def test_learn_reduces_error_over_time(self, simple_cell):
        """重复学习应降低误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.ones(16) * 0.5, timestamp=0)
        errors = []
        for _ in range(50):
            simple_cell.infer(obs)
            errors.append(simple_cell.epsilon.norm().item())
            simple_cell.learn()
        assert errors[-1] < errors[0]

    def test_frozen_cell_no_learn(self, simple_cell):
        """冻结 Cell 不学习 — spec §4.4"""
        simple_cell.state = CellState.FROZEN
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs)
        w_before = simple_cell.W[0].weight.data.clone()
        simple_cell.learn()
        assert torch.allclose(w_before, simple_cell.W[0].weight.data)

    def test_frozen_cell_still_infers(self, simple_cell):
        """冻结 Cell 仍推理 — spec §4.4"""
        simple_cell.state = CellState.FROZEN
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        assert not torch.allclose(simple_cell.mu, mu_before)


class TestPIBandwidth:
    def test_public_representation(self, simple_cell):
        """公开表征 = μ[:pi_bandwidth] — spec §4.5"""
        pub = simple_cell.public_mu()
        assert pub.shape == (8,)  # SEED_GENOME.pi_bandwidth
        assert torch.allclose(pub, simple_cell.mu[:8])
