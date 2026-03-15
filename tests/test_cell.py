# tests/test_cell.py — 完整替换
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

    def test_pc_layers_built(self, simple_cell):
        """pc_layers 应从 genome 自动构建 — spec §2.1"""
        assert len(simple_cell.pc_layers) == 1
        pred = simple_cell.predict()
        assert pred.shape == (16,)  # receptor.output_dim


class TestInference:
    def test_single_step_updates_mu(self, simple_cell):
        """推理步应更新 μ — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        assert not torch.allclose(simple_cell.mu, mu_before)

    def test_inference_reduces_error(self, simple_cell):
        """多步推理应减小预测误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs, steps=1)
        err_1 = simple_cell.epsilon.norm().item()
        simple_cell.mu = torch.zeros(32)
        simple_cell.infer(obs, steps=20)
        err_20 = simple_cell.epsilon.norm().item()
        assert err_20 < err_1

    def test_inference_gradient_direction(self, simple_cell):
        """μ 更新方向应减小误差 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.mu = torch.zeros(32)
        simple_cell.infer(obs, steps=1)
        # 推理后误差应比零初始化时小
        err_after = simple_cell.epsilon.norm().item()
        simple_cell.mu = torch.zeros(32)
        observation = simple_cell.receptor.extract(obs)
        simple_cell._observation = observation
        simple_cell.compute_all_epsilons()
        err_before = simple_cell.epsilon.norm().item()
        assert err_after < err_before

    def test_compute_all_epsilons(self, simple_cell):
        """compute_all_epsilons 应设置所有层的 ε"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell._observation = simple_cell.receptor.extract(obs)
        simple_cell.compute_all_epsilons()
        assert simple_cell.epsilon.shape == (16,)
        assert simple_cell.epsilon.norm().item() > 0

    def test_update_all_mus(self, simple_cell):
        """update_all_mus 应更新所有层的 μ"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell._observation = simple_cell.receptor.extract(obs)
        simple_cell.compute_all_epsilons()
        mu_before = simple_cell.mu.clone()
        simple_cell.update_all_mus()
        assert not torch.allclose(simple_cell.mu, mu_before)


class TestLearning:
    def test_learn_updates_W(self, simple_cell):
        """学习应更新 W 权重 — spec §4.1"""
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        simple_cell.infer(obs)
        w_before = simple_cell.pc_layers[0].W.weight.data.clone()
        simple_cell.learn()
        w_after = simple_cell.pc_layers[0].W.weight.data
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
        w_before = simple_cell.pc_layers[0].W.weight.data.clone()
        simple_cell.learn()
        assert torch.allclose(w_before, simple_cell.pc_layers[0].W.weight.data)

    def test_frozen_cell_still_infers(self, simple_cell):
        """冻结 Cell 仍推理 — spec §4.4"""
        simple_cell.state = CellState.FROZEN
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        mu_before = simple_cell.mu.clone()
        simple_cell.infer(obs)
        assert not torch.allclose(simple_cell.mu, mu_before)


class TestMultiLayerCell:
    def test_multi_layer_compute_all_epsilons(self):
        """多层 Cell 的 compute_all_epsilons 应设置所有层 ε"""
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="tanh"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell._observation = cell.receptor.extract(obs)
        cell.compute_all_epsilons()
        assert len(cell.pc_layers) == 2
        assert cell.pc_layers[0].epsilon.shape == (64,)
        assert cell.pc_layers[1].epsilon.shape == (16,)

    def test_multi_layer_update_all_mus(self):
        """多层 Cell 的 update_all_mus 应更新所有层 μ"""
        genome = Genome(
            layers=[
                LayerGene("linear", out_features=64, activation="none"),
                LayerGene("linear", out_features=16, activation="none"),
            ],
            width=32, pi_bandwidth=8, inference_alpha=0.1,
        )
        cell = Cell(genome=genome, receptor=Receptor(0, 16, 1))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell._observation = cell.receptor.extract(obs)
        cell.compute_all_epsilons()
        mu0_before = cell.pc_layers[0].mu.clone()
        mu1_before = cell.pc_layers[1].mu.clone()
        cell.update_all_mus()
        assert not torch.allclose(cell.pc_layers[0].mu, mu0_before)
        assert not torch.allclose(cell.pc_layers[1].mu, mu1_before)


class TestPIBandwidth:
    def test_public_representation(self, simple_cell):
        """公开表征 = μ[:pi_bandwidth] — spec §4.5"""
        pub = simple_cell.public_mu()
        assert pub.shape == (8,)
        assert torch.allclose(pub, simple_cell.mu[:8])


class TestCellAdversarial:
    def test_cell_with_adversarial_genome(self):
        """对抗 genome 的 Cell 可正常推理+学习"""
        from src.adversarial import AdversarialWrapper
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True, adv_lr_scale=0.1)],
            width=8, pi_bandwidth=4,
        )
        receptor = Receptor(offset=0, length=16, stride=1)
        cell = Cell(genome=genome, receptor=receptor)
        assert isinstance(cell.pc_layers[0].W, AdversarialWrapper)
        # 推理
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell.infer(obs=obs)
        assert cell.epsilon.shape == (16,)
        # 学习（不应抛异常）
        cell.learn()

    def test_adversarial_cell_error_decreases(self):
        """对抗 Cell 多次推理+学习后误差应下降"""
        torch.manual_seed(42)
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True, adv_lr_scale=0.01)],
            width=8, pi_bandwidth=4, lr=0.01,
        )
        receptor = Receptor(offset=0, length=16, stride=1)
        cell = Cell(genome=genome, receptor=receptor)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        # 首次
        cell.infer(obs=obs)
        first_error = cell.epsilon.norm().item()
        # 训练 100 步（对抗路径需要更多步收敛）
        for _ in range(100):
            cell.infer(obs=obs)
            cell.learn()
        cell.infer(obs=obs)
        final_error = cell.epsilon.norm().item()
        assert final_error < first_error

    def test_adversarial_frozen_cell(self):
        """冻结的对抗 Cell: 推理正常，学习跳过"""
        from src.cell import CellState
        genome = Genome(
            layers=[LayerGene("linear", out_features=16, activation="tanh",
                              adversarial=True, adv_lr_scale=0.1)],
            width=8, pi_bandwidth=4,
        )
        receptor = Receptor(offset=0, length=16, stride=1)
        cell = Cell(genome=genome, receptor=receptor)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell.infer(obs=obs)
        cell.state = CellState.FROZEN
        # 推理仍正常
        cell.infer(obs=obs)
        assert cell.epsilon.shape == (16,)
        # 学习跳过: 权重不变
        w_before = cell.pc_layers[0].W.W_pos.weight.data.clone()
        cell.learn()
        assert torch.allclose(cell.pc_layers[0].W.W_pos.weight.data, w_before)


# === 新增状态扩展测试 ===

def test_cell_states_exist():
    """CellState 枚举应包含 MARKED 和 BUFFERED — spec §6.4"""
    assert hasattr(CellState, 'MARKED')
    assert hasattr(CellState, 'BUFFERED')


def test_cell_frozen_baseline():
    """freeze() 应记录误差基线并设置 FROZEN 状态 — spec §6.4"""
    cell = Cell(genome=SEED_GENOME, receptor=Receptor(0, 32, 1))
    for _ in range(10):
        cell.error_history.append(1.0)
    cell.freeze()
    assert cell.frozen_error_baseline is not None
    assert abs(cell.frozen_error_baseline - 1.0) < 0.01
    assert cell.state == CellState.FROZEN


def test_cell_drift_alarm():
    """Cell 初始化时 _drift_alarm_steps 应为 0 — spec §6.4"""
    cell = Cell(genome=SEED_GENOME, receptor=Receptor(0, 32, 1))
    assert cell._drift_alarm_steps == 0
