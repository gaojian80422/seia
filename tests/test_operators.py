"""测试算子注册表和 Linear 算子 — spec §11.2, §4.2"""
import torch
import pytest
from src.operators import OPERATOR_REGISTRY, OperatorEntry
from src.operators.linear import LinearOperator


class TestOperatorRegistry:
    def test_linear_registered(self):
        assert "linear" in OPERATOR_REGISTRY

    def test_registry_entry_has_required_fields(self):
        entry = OPERATOR_REGISTRY["linear"]
        assert hasattr(entry, "build")
        assert hasattr(entry, "inference_grad")


class TestLinearOperator:
    def test_build(self):
        op = LinearOperator.build(in_features=32, out_features=16)
        assert op.weight.shape == (16, 32)

    def test_forward(self):
        op = LinearOperator.build(in_features=8, out_features=4)
        mu = torch.randn(8)
        pred = op(mu)
        assert pred.shape == (4,)

    def test_inference_grad_analytic(self):
        """解析推理梯度: ∂L/∂μ = -Wᵀε — spec §4.2a"""
        op = LinearOperator.build(in_features=8, out_features=4)
        mu = torch.randn(8)
        obs = torch.randn(4)
        pred = op(mu)
        epsilon = obs - pred
        grad = LinearOperator.inference_grad(op, mu, epsilon)
        # 解析梯度 = Wᵀε（正号，因为 ∂L/∂μ = -Wᵀε，取负得 Wᵀε）
        expected = op.weight.T @ epsilon
        assert torch.allclose(grad, expected, atol=1e-6)

    def test_inference_grad_matches_autograd(self):
        """解析梯度应与 autograd 一致 — spec §4.2b"""
        op = LinearOperator.build(in_features=8, out_features=4)
        mu = torch.randn(8, requires_grad=True)
        obs = torch.randn(4)
        pred = op(mu)
        epsilon = obs - pred
        L = 0.5 * (epsilon ** 2).sum()
        auto_grad = torch.autograd.grad(L, mu)[0]
        analytic = LinearOperator.inference_grad(op, mu.detach(), epsilon.detach())
        # 解析梯度 = Wᵀε = -∂L/∂μ
        assert torch.allclose(-auto_grad, analytic, atol=1e-5)


from src.operators.conv import Conv1dOperator


class TestConv1dOperator:
    def test_build(self):
        op = Conv1dOperator.build(in_features=32, out_features=16,
                                  kernel_size=3)
        assert op is not None

    def test_forward(self):
        op = Conv1dOperator.build(in_features=32, out_features=16,
                                  kernel_size=3)
        mu = torch.randn(32)
        pred = op(mu)
        assert pred.shape == (16,)

    def test_registered(self):
        import src.operators.conv  # noqa
        assert "conv1d" in OPERATOR_REGISTRY
