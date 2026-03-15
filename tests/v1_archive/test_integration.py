"""端到端集成测试：各数据域 seed → grow → learn → freeze。"""
import pytest
import torch

from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.link import Link
from src.tissue import Tissue
from src.library import Library
from src.data import ShiftSequenceGenerator


# ===== 辅助 =====

def _make_shift_config():
    return SEIAConfig(
        pi_width=4,
        input_width=8,
        lr=1e-2,
        history_window=20,
        plateau_patience=10,
        freeze_patience=20,
        warmup_steps=10,
        freeze_ratio=0.3,
    )


def _shift_pair(gen, t):
    """返回 (frame_t, frame_next) 帧对。"""
    return gen.get_frame(t), gen.get_frame(t + 1)


# ===== 集成测试 =====

class TestSingleCellLearning:
    """单 Cell 在 ShiftSequence 上学习。"""

    def test_error_decreases(self):
        config = _make_shift_config()
        cell = Cell(config)
        gen = ShiftSequenceGenerator(width=8)

        errors = []
        for t in range(200):
            frame_t, frame_next = _shift_pair(gen, t)
            pred = cell.predict(frame_t)
            err = cell.compute_error(pred, frame_next)
            loss = cell.learn(err)
            z = cell.encode(frame_t)
            cell.record(loss, z)
            errors.append(loss)

        early = sum(errors[:20]) / 20
        late = sum(errors[-20:]) / 20
        assert late < early, f"误差未下降: {early:.4f} -> {late:.4f}"

    def test_fm_positive_after_learning(self):
        config = _make_shift_config()
        cell = Cell(config)
        gen = ShiftSequenceGenerator(width=8)

        for t in range(200):
            frame_t, frame_next = _shift_pair(gen, t)
            pred = cell.predict(frame_t)
            err = cell.compute_error(pred, frame_next)
            cell.learn(err)
            z = cell.encode(frame_t)
            cell.record(err.item(), z)

        assert cell.fm_balance > 0, f"学习后 FM 应为正, got {cell.fm_balance}"


class TestVerticalChainLearning:
    """母体+子代纵向链在 ShiftSequence 上学习。"""

    def test_chain_forward_learns(self):
        config = _make_shift_config()
        cell = Cell(config)
        child = cell.spawn_child()

        gen = ShiftSequenceGenerator(width=8)

        link_params = cell.child_links[0].parameters()
        link_optimizer = torch.optim.Adam(link_params, lr=config.lr)

        errors = []
        for t in range(200):
            frame_t, frame_next = _shift_pair(gen, t)
            pred, z, v_errors = cell.forward_chain(frame_t)
            err = cell.compute_error(pred, frame_next)

            total_loss = err
            for ve in v_errors:
                total_loss = total_loss + ve * 0.1

            cell.optimizer.zero_grad()
            link_optimizer.zero_grad()
            child.optimizer.zero_grad()
            total_loss.backward()
            cell.optimizer.step()
            link_optimizer.step()
            child.optimizer.step()

            errors.append(err.item())

        early = sum(errors[:20]) / 20
        late = sum(errors[-20:]) / 20
        assert late < early, f"链式学习误差未下降: {early:.4f} -> {late:.4f}"


class TestLateralLinkLearning:
    """两个 Cell + Link 横向协作学习。"""

    def test_lateral_reduces_error(self):
        config = _make_shift_config()
        cell_a = Cell(config)
        cell_b = Cell(config)
        link = Link(config)

        gen = ShiftSequenceGenerator(width=8)
        link_optimizer = torch.optim.Adam(link.parameters(), lr=config.lr)

        errors_a = []
        for t in range(200):
            frame_t, frame_next = _shift_pair(gen, t)

            z_a = cell_a.encode(frame_t)
            z_b = cell_b.encode(frame_t)
            z_a_f, z_b_f, link_err_a, link_err_b = link.exchange(z_a, z_b)

            pred_a = cell_a.decode(z_a_f)
            err_a = cell_a.compute_error(pred_a, frame_next)

            loss = err_a + (link_err_a + link_err_b) * 0.1

            cell_a.optimizer.zero_grad()
            cell_b.optimizer.zero_grad()
            link_optimizer.zero_grad()
            loss.backward()
            cell_a.optimizer.step()
            cell_b.optimizer.step()
            link_optimizer.step()

            errors_a.append(err_a.item())

        early = sum(errors_a[:20]) / 20
        late = sum(errors_a[-20:]) / 20
        assert late < early


class TestTissueIntegration:
    """Tissue 2D 布局端到端。"""

    def test_tissue_seed_and_grow(self):
        config = SEIAConfig(
            pi_width=4, input_width=8, lr=1e-2,
            plateau_patience=5, freeze_patience=50,
            warmup_steps=5, history_window=10,
        )
        tissue = Tissue(config, rows=2, cols=2, patch_h=2, patch_w=4)

        cell0 = tissue.add_cell(0, 0)
        gen = ShiftSequenceGenerator(width=8)

        for t in range(50):
            frame_t, frame_next = _shift_pair(gen, t)
            pred = cell0.predict(frame_t)
            err = cell0.compute_error(pred, frame_next)
            cell0.learn(err)
            z = cell0.encode(frame_t)
            cell0.record(err.item(), z)

        empty = tissue.get_empty_neighbors(0, 0)
        assert len(empty) > 0, "种子应有空邻居"

        if empty:
            pos = empty[0]
            child = tissue.add_cell_from_parent(pos[0], pos[1], cell0)
            tissue.connect((0, 0), pos)
            assert tissue.node_count == 2


class TestFreezeCycle:
    """Cell 训练 → 冻结 → 入库 → 恢复。"""

    def test_full_freeze_cycle(self):
        config = SEIAConfig(
            pi_width=4, input_width=8, lr=1e-2,
            freeze_patience=5, warmup_steps=3,
            freeze_ratio=1.0,
            history_window=10,
        )
        cell = Cell(config)
        gen = ShiftSequenceGenerator(width=8)
        library = Library()

        for t in range(200):
            frame_t, frame_next = _shift_pair(gen, t)
            pred = cell.predict(frame_t)
            err = cell.compute_error(pred, frame_next)
            cell.learn(err)
            z = cell.encode(frame_t)
            cell.record(err.item(), z)

            if cell.should_freeze():
                cell.freeze(z.detach())
                break

        assert cell.state == CellState.FROZEN, "Cell 应在训练后冻结"

        op_id = library.register(
            cell,
            identity_code=cell.identity_code,
            fm_value=cell.latest_fm,
            frozen_error=cell.latest_error,
        )

        results = library.retrieve(cell.identity_code, top_k=1)
        assert len(results) == 1
        assert results[0][0] == op_id
        assert results[0][1] > 0.99

        restored = library.instantiate(op_id, config)
        assert restored is not None
        assert restored.state == CellState.ACTIVE

        x = torch.randn(8)
        pred_orig = cell.predict(x)
        pred_restored = restored.predict(x)
        torch.testing.assert_close(pred_orig, pred_restored, atol=1e-5, rtol=1e-5)


class TestMultipleDataDomains:
    """多数据域验证。"""

    def test_random_signal_learning(self):
        """Cell 在伪随机信号上不爆炸（验证预测编码稳定性）。"""
        config = SEIAConfig(pi_width=4, input_width=8, lr=1e-2)
        cell = Cell(config)

        torch.manual_seed(42)
        signal = torch.randn(100, 8)

        errors = []
        for i in range(len(signal) - 1):
            pred = cell.predict(signal[i])
            err = cell.compute_error(pred, signal[i + 1])
            cell.learn(err)
            errors.append(err.item())

        assert all(e < 100 for e in errors), "误差不应爆炸"


class TestConfigValidation:
    """配置验证。"""

    def test_valid_config(self):
        cfg = SEIAConfig()
        assert cfg.pi_width == 8

    def test_invalid_pi_width(self):
        with pytest.raises(AssertionError):
            SEIAConfig(pi_width=0)

    def test_input_less_than_pi(self):
        with pytest.raises(AssertionError):
            SEIAConfig(pi_width=16, input_width=8)
