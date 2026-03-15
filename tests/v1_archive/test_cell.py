"""Cell 单元测试：生命周期全覆盖。"""
import pytest
import torch

from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal


@pytest.fixture
def config():
    return SEIAConfig(pi_width=4, input_width=8, lr=1e-2, history_window=20,
                      plateau_patience=5, freeze_patience=10, warmup_steps=5)


@pytest.fixture
def cell(config):
    return Cell(config)


# ===== 创建与基本属性 =====

class TestCellCreation:
    def test_default_config(self):
        cfg = SEIAConfig()
        c = Cell(cfg)
        assert c.state == CellState.ACTIVE
        assert c.param_count > 0
        assert c.depth == 1
        assert c.latest_fm == 0.0
        assert c.latest_error == 0.0

    def test_custom_config(self, config, cell):
        assert cell.config.pi_width == 4
        assert cell.config.input_width == 8

    def test_param_count(self, cell):
        # encoder: Linear(8,4) = 8*4+4 = 36, decoder: Linear(4,8) = 4*8+8 = 40
        assert cell.param_count == 36 + 40

    def test_initial_state(self, cell):
        assert cell.state == CellState.ACTIVE
        assert cell.fm_balance == 0.0
        assert cell.identity_code is None
        assert len(cell.children) == 0
        assert len(cell.error_history) == 0


# ===== 核心接口 =====

class TestCellForward:
    def test_predict_shape(self, cell):
        x = torch.randn(8)
        pred = cell.predict(x)
        assert pred.shape == (8,)

    def test_encode_shape(self, cell):
        x = torch.randn(8)
        z = cell.encode(x)
        assert z.shape == (4,)

    def test_decode_shape(self, cell):
        z = torch.randn(4)
        out = cell.decode(z)
        assert out.shape == (8,)

    def test_predict_equals_encode_decode(self, cell):
        x = torch.randn(8)
        pred = cell.predict(x)
        z = cell.encode(x)
        out = cell.decode(z)
        torch.testing.assert_close(pred, out, atol=1e-5, rtol=1e-5)

    def test_activation_count(self, cell):
        x = torch.randn(8)
        cell.predict(x)
        assert cell.activation_count == 4 + 8


class TestComputeError:
    def test_basic_mse(self, cell):
        pred = torch.tensor([1.0, 2.0, 3.0])
        target = torch.tensor([1.0, 2.0, 3.0])
        err = cell.compute_error(pred, target)
        assert err.item() == pytest.approx(0.0)

    def test_nonzero_error(self, cell):
        pred = torch.tensor([1.0, 0.0])
        target = torch.tensor([0.0, 0.0])
        err = cell.compute_error(pred, target)
        assert err.item() == pytest.approx(0.5)  # (1^2 + 0^2) / 2

    def test_masked_error(self, cell):
        pred = torch.tensor([1.0, 2.0, 3.0])
        target = torch.tensor([0.0, 0.0, 0.0])
        mask = torch.tensor([1.0, 0.0, 0.0])
        err = cell.compute_error(pred, target, mask)
        assert err.item() == pytest.approx(1.0)  # only first element

    def test_weighted_mask(self, cell):
        pred = torch.tensor([1.0, 1.0])
        target = torch.tensor([0.0, 0.0])
        mask = torch.tensor([1.0, 50.0])
        err = cell.compute_error(pred, target, mask)
        expected = (1.0 * 1.0 + 1.0 * 50.0) / 51.0
        assert err.item() == pytest.approx(expected)


class TestLearn:
    def test_learn_updates_params(self, cell):
        x = torch.randn(8)
        pred = cell.predict(x)
        target = torch.randn(8)
        err = cell.compute_error(pred, target)
        w_before = cell.encoder[0].weight.data.clone()
        cell.learn(err)
        w_after = cell.encoder[0].weight.data
        assert not torch.allclose(w_before, w_after)

    def test_learn_returns_loss(self, cell):
        x = torch.randn(8)
        pred = cell.predict(x)
        target = torch.randn(8)
        err = cell.compute_error(pred, target)
        loss = cell.learn(err)
        assert isinstance(loss, float)
        assert loss > 0

    def test_frozen_cell_no_update(self, cell):
        cell.freeze(torch.randn(4))
        x = torch.randn(8)
        pred = cell.predict(x)
        target = torch.randn(8)
        err = cell.compute_error(pred, target)
        w_before = cell.encoder[0].weight.data.clone()
        cell.learn(err)
        w_after = cell.encoder[0].weight.data
        torch.testing.assert_close(w_before, w_after)


# ===== FM 追踪 =====

class TestFM:
    def test_first_step_fm_zero(self, cell):
        cell.predict(torch.randn(8))
        cell.record(1.0, torch.randn(4))
        assert cell.fm_history[-1] == 0.0

    def test_error_decrease_positive_fm(self, cell):
        cell.predict(torch.randn(8))
        cell.record(1.0, torch.randn(4))
        cell.record(0.5, torch.randn(4))
        assert cell.fm_history[-1] > 0

    def test_error_increase_negative_fm(self, cell):
        cell.predict(torch.randn(8))
        cell.record(0.5, torch.randn(4))
        cell.record(1.0, torch.randn(4))
        assert cell.fm_history[-1] < 0

    def test_fm_balance_accumulates(self, cell):
        cell.predict(torch.randn(8))
        cell.record(1.0, torch.randn(4))
        cell.record(0.5, torch.randn(4))
        assert cell.fm_balance > 0


# ===== 生长信号 =====

class TestGrowthSignal:
    def test_no_signal_initially(self, cell):
        assert cell.growth_signal() == GrowthSignal.NONE

    def test_deepen_on_plateau(self, config):
        cell = Cell(config)
        cell.predict(torch.randn(8))
        for _ in range(config.plateau_patience + 2):
            cell.record(0.5, torch.randn(4))
        assert cell.growth_signal() == GrowthSignal.DEEPEN

    def test_frozen_cell_no_signal(self, cell):
        cell.freeze(torch.randn(4))
        assert cell.growth_signal() == GrowthSignal.NONE

    def test_plateau_reset_on_change(self, config):
        cell = Cell(config)
        cell.predict(torch.randn(8))
        for _ in range(3):
            cell.record(0.5, torch.randn(4))
        cell.record(100.0, torch.randn(4))
        assert cell.growth_signal() == GrowthSignal.NONE


# ===== 冻结 =====

class TestFreezing:
    def test_not_frozen_initially(self, cell):
        assert not cell.should_freeze()

    def test_freeze_on_low_error(self, config):
        cell = Cell(config)
        cell.predict(torch.randn(8))
        for _ in range(config.warmup_steps):
            cell.record(1.0, torch.randn(4))
        for _ in range(config.freeze_patience + 1):
            cell.record(1e-5, torch.randn(4))
        assert cell.should_freeze()

    def test_freeze_sets_state(self, cell):
        pi = torch.randn(4)
        cell.freeze(pi)
        assert cell.state == CellState.FROZEN
        assert cell.identity_code is not None
        torch.testing.assert_close(cell.identity_code, pi)

    def test_frozen_params_no_grad(self, cell):
        cell.freeze(torch.randn(4))
        for p in cell._all_params():
            assert not p.requires_grad


# ===== 子代链 =====

class TestVerticalChain:
    def test_spawn_child(self, cell):
        child = cell.spawn_child()
        assert cell.depth == 2
        assert len(cell.children) == 1
        assert child.config.input_width == cell.config.pi_width

    def test_spawn_multiple_children(self, cell):
        cell.spawn_child()
        cell.spawn_child()
        assert cell.depth == 3
        assert len(cell.children) == 2

    def test_forward_chain_no_children(self, cell):
        x = torch.randn(8)
        pred, z, errors = cell.forward_chain(x)
        assert pred.shape == (8,)
        assert z.shape == (4,)
        assert len(errors) == 0

    def test_forward_chain_with_child(self, cell):
        cell.spawn_child()
        x = torch.randn(8)
        pred, z, errors = cell.forward_chain(x)
        assert pred.shape == (8,)
        assert z.shape == (4,)
        assert len(errors) == 1

    def test_spawn_resets_plateau(self, config):
        cell = Cell(config)
        cell._plateau_count = 100
        cell.spawn_child()
        assert cell._plateau_count == 0


# ===== 克隆变异 =====

class TestCloneMutate:
    def test_clone_different_weights(self, cell):
        child = cell.clone_mutate()
        w_parent = cell.encoder[0].weight.data
        w_child = child.encoder[0].weight.data
        assert not torch.allclose(w_parent, w_child)

    def test_clone_same_shape(self, cell):
        child = cell.clone_mutate()
        assert child.param_count == cell.param_count

    def test_clone_with_different_config(self, cell):
        new_cfg = SEIAConfig(pi_width=4, input_width=16)
        child = cell.clone_mutate(new_cfg)
        assert child.config.input_width == 16
        assert child.state == CellState.ACTIVE
        # 维度不同，param_count 不同
        assert child.param_count != cell.param_count

    def test_clone_is_active(self, cell):
        child = cell.clone_mutate()
        assert child.state == CellState.ACTIVE


# ===== 状态保存/加载 =====

class TestState:
    def test_save_load_roundtrip(self, cell):
        x = torch.randn(8)
        pred_before = cell.predict(x)
        state = cell.get_state()
        cell2 = Cell(cell.config)
        cell2.load_state(state)
        pred_after = cell2.predict(x)
        torch.testing.assert_close(pred_before, pred_after)
