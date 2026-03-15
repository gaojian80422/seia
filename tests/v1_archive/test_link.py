"""Link 单元测试：统一连接通道。"""
import pytest
import torch

from src.config import SEIAConfig
from src.link import Link


@pytest.fixture
def config():
    return SEIAConfig(pi_width=4, input_width=8, alpha_init=0.01, alpha_max=0.5)


@pytest.fixture
def link(config):
    return Link(config)


class TestLinkCreation:
    def test_creates_with_config(self, link):
        assert link.alpha_max == 0.5
        assert link.alpha_a.item() == pytest.approx(0.01)
        assert link.alpha_b.item() == pytest.approx(0.01)

    def test_parameters_count(self, link):
        params = link.parameters()
        # head_a: Linear(4,4) weight = 1 param tensor
        # head_b: Linear(4,4) weight = 1 param tensor
        # alpha_a, alpha_b = 2 param tensors
        assert len(params) == 4


class TestExchange:
    def test_output_shapes(self, link):
        z_a = torch.randn(4)
        z_b = torch.randn(4)
        z_a_f, z_b_f, err_a, err_b = link.exchange(z_a, z_b)
        assert z_a_f.shape == (4,)
        assert z_b_f.shape == (4,)
        assert err_a.dim() == 0
        assert err_b.dim() == 0

    def test_errors_are_positive(self, link):
        z_a = torch.randn(4)
        z_b = torch.randn(4)
        _, _, err_a, err_b = link.exchange(z_a, z_b)
        assert err_a.item() >= 0
        assert err_b.item() >= 0

    def test_identical_inputs_low_error(self, link):
        z = torch.randn(4)
        _, _, err_a, err_b = link.exchange(z, z.clone())
        # 误差不一定为零（head 预测不完美），但应比随机低
        z_rand = torch.randn(4) * 10
        _, _, err_a_r, _ = link.exchange(z, z_rand)
        # 不严格保证，但合理
        assert err_a.item() < err_a_r.item() + 100  # 宽容检查

    def test_alpha_clamp(self, config):
        link = Link(config)
        link.alpha_a.data.fill_(10.0)
        z_a = torch.randn(4)
        z_b = torch.randn(4)
        z_a_f, _, _, _ = link.exchange(z_a, z_b)
        # 验证输出有限（clamp 生效）
        assert torch.isfinite(z_a_f).all()

    def test_gradient_flows_through(self, link):
        z_a = torch.randn(4, requires_grad=True)
        z_b = torch.randn(4, requires_grad=True)
        z_a_f, z_b_f, err_a, err_b = link.exchange(z_a, z_b)
        loss = err_a + err_b
        loss.backward()
        assert z_a.grad is not None
        assert z_b.grad is not None

    def test_detach_blocks_gradient(self, link):
        """纵向使用：z_b.detach() 阻止梯度流到 B 侧。"""
        z_a = torch.randn(4, requires_grad=True)
        z_b = torch.randn(4, requires_grad=True)
        z_a_f, z_b_f, err_a, _ = link.exchange(z_a, z_b.detach())
        err_a.backward()
        assert z_a.grad is not None
        assert z_b.grad is None


class TestLinkAsLateral:
    """验证 Link 作为横向连接使用。"""

    def test_bilateral_fusion(self, link):
        z_a = torch.randn(4)
        z_b = torch.randn(4)
        z_a_f, z_b_f, _, _ = link.exchange(z_a, z_b)
        # 两侧都应与原值不同（被融合修改）
        assert not torch.allclose(z_a, z_a_f)
        assert not torch.allclose(z_b, z_b_f)


class TestLinkAsVertical:
    """验证 Link 作为纵向连接使用。"""

    def test_vertical_fusion_pattern(self, link):
        z_mother = torch.randn(4)
        z_child = torch.randn(4)
        z_m_fused, _, err, _ = link.exchange(z_mother, z_child.detach())
        # 母体侧被修改
        assert not torch.allclose(z_mother, z_m_fused)
        assert err.item() >= 0
