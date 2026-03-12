"""
对抗预测编码器单元测试。

覆盖：AdversarialEncoder 基础功能、Cell 对抗模式集成、配置验证。
"""
import pytest
import torch
import torch.nn as nn

from src.adversarial_encoder import AdversarialEncoder
from src.config import SEIAConfig
from src.cell import Cell, CellState


# ===== AdversarialEncoder 基础测试 =====

class TestAdversarialEncoder:
    def test_output_shape(self):
        enc = AdversarialEncoder(input_width=16, pi_width=8)
        x = torch.randn(4, 16)
        z = enc(x)
        assert z.shape == (4, 8)

    def test_odd_pi_width(self):
        """奇数 pi_width：k_pos=3, k_neg=4，拼接后仍为 7。"""
        enc = AdversarialEncoder(input_width=16, pi_width=7)
        assert enc.k_pos == 3
        assert enc.k_neg == 4
        x = torch.randn(2, 16)
        assert enc(x).shape == (2, 7)

    def test_param_separation(self):
        """正向/负向参数不重叠。"""
        enc = AdversarialEncoder(input_width=16, pi_width=8)
        pos_ids = {id(p) for p in enc.pos_parameters()}
        neg_ids = {id(p) for p in enc.neg_parameters()}
        assert pos_ids.isdisjoint(neg_ids), "正/负参数有重叠"
        assert len(pos_ids) > 0
        assert len(neg_ids) > 0

    def test_spectral_norm_applied(self):
        """W_neg 应用了谱归一化。"""
        enc = AdversarialEncoder(input_width=16, pi_width=8)
        assert hasattr(enc.W_neg, "weight_orig") or \
            any("weight_orig" in name for name, _ in enc.W_neg.named_parameters())


# ===== Cell 对抗模式集成测试 =====

class TestCellAdversarial:
    @pytest.fixture
    def adv_config(self):
        return SEIAConfig(
            input_width=16, pi_width=8,
            unit_type="adversarial", lr_neg_ratio=0.3,
        )

    @pytest.fixture
    def std_config(self):
        return SEIAConfig(input_width=16, pi_width=8)

    def test_create_adversarial(self, adv_config):
        cell = Cell(adv_config)
        assert isinstance(cell.encoder, AdversarialEncoder)
        assert cell._neg_optimizer is not None

    def test_create_standard(self, std_config):
        cell = Cell(std_config)
        assert isinstance(cell.encoder, nn.Sequential)
        assert cell._neg_optimizer is None

    def test_forward_shape(self, adv_config):
        cell = Cell(adv_config)
        x = torch.randn(4, 16)
        pred = cell.predict(x)
        assert pred.shape == (4, 16)

    def test_encode_decode(self, adv_config):
        cell = Cell(adv_config)
        x = torch.randn(4, 16)
        z = cell.encode(x)
        assert z.shape == (4, 8)
        recon = cell.decode(z)
        assert recon.shape == (4, 16)

    def test_learn_updates_params(self, adv_config):
        cell = Cell(adv_config)
        x = torch.randn(4, 16)
        target = torch.randn(4, 16)
        pred = cell.predict(x)
        error = cell.compute_error(pred, target)

        pos_before = [p.data.clone() for p in cell._pos_params()]
        neg_before = [p.data.clone() for p in cell._neg_params()]

        cell.learn(error)

        pos_changed = any(
            not torch.equal(p.data, b) for p, b in zip(cell._pos_params(), pos_before)
        )
        neg_changed = any(
            not torch.equal(p.data, b) for p, b in zip(cell._neg_params(), neg_before)
        )
        assert pos_changed, "正向参数应更新"
        assert neg_changed, "负向参数应更新"

    def test_freeze(self, adv_config):
        cell = Cell(adv_config)
        x = torch.randn(4, 16)
        z = cell.encode(x)
        cell.freeze(z.mean(dim=0))
        assert cell.state == CellState.FROZEN
        for p in cell._all_params():
            assert not p.requires_grad

    def test_clone_mutate_inherits_type(self, adv_config):
        cell = Cell(adv_config)
        child = cell.clone_mutate()
        assert isinstance(child.encoder, AdversarialEncoder)
        assert child._neg_optimizer is not None

    def test_spawn_child_inherits_type(self, adv_config):
        cell = Cell(adv_config)
        child = cell.spawn_child()
        assert isinstance(child.encoder, AdversarialEncoder)
        assert child._neg_optimizer is not None

    def test_state_save_load(self, adv_config):
        cell = Cell(adv_config)
        x = torch.randn(2, 16)
        cell.predict(x)  # 触发前向

        state = cell.get_state()
        assert "neg_optimizer" in state

        cell2 = Cell(adv_config)
        cell2.load_state(state)

        # 编码器权重一致
        z1 = cell.encode(x)
        z2 = cell2.encode(x)
        assert torch.allclose(z1, z2, atol=1e-6)

    def test_all_params_covers_both(self, adv_config):
        cell = Cell(adv_config)
        all_ids = {id(p) for p in cell._all_params()}
        pos_ids = {id(p) for p in cell._pos_params()}
        neg_ids = {id(p) for p in cell._neg_params()}
        assert all_ids == pos_ids | neg_ids


# ===== 配置验证测试 =====

class TestConfigValidation:
    def test_invalid_unit_type(self):
        with pytest.raises(AssertionError, match="unit_type"):
            SEIAConfig(unit_type="invalid")

    def test_adversarial_requires_pi_width_ge_2(self):
        with pytest.raises(AssertionError, match="pi_width >= 2"):
            SEIAConfig(pi_width=1, input_width=1, unit_type="adversarial")

    def test_lr_neg_ratio_bounds(self):
        with pytest.raises(AssertionError, match="lr_neg_ratio"):
            SEIAConfig(lr_neg_ratio=0.0)
        with pytest.raises(AssertionError, match="lr_neg_ratio"):
            SEIAConfig(lr_neg_ratio=1.5)
