# tests/test_pc_layer.py
"""测试 PCLayer — spec §4.3"""
import torch
import pytest
import torch.nn as nn
from src.pc_layer import PCLayer
import src.operators.linear  # noqa: F401


class TestPCLayerCreation:
    def test_creation(self):
        """PCLayer 创建后形状正确"""
        W = nn.Linear(32, 16, bias=True)
        layer = PCLayer(W=W, activation_fn=None, in_features=32,
                        out_features=16, operator_name="linear")
        assert layer.mu.shape == (32,)
        assert layer.epsilon.shape == (16,)
        assert layer.in_features == 32
        assert layer.out_features == 16

    def test_creation_with_activation(self):
        W = nn.Linear(32, 64, bias=True)
        layer = PCLayer(W=W, activation_fn=nn.Tanh(), in_features=32,
                        out_features=64, operator_name="linear")
        assert layer.activation_fn is not None


class TestPCLayerPredict:
    def test_predict_no_activation(self):
        """predict() 无激活 = W(μ)"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        pred = layer.predict()
        assert pred.shape == (4,)
        assert torch.allclose(pred, W(layer.mu))

    def test_predict_with_activation(self):
        """predict() 含激活 = activation(W(μ))"""
        W = nn.Linear(8, 4, bias=False)
        act = nn.Tanh()
        layer = PCLayer(W=W, activation_fn=act, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        pred = layer.predict()
        assert torch.allclose(pred, act(W(layer.mu)))


class TestPCLayerEpsilon:
    def test_compute_epsilon(self):
        """ε = mu_below - predict()"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        expected = mu_below - W(layer.mu)
        assert torch.allclose(layer.epsilon, expected)


class TestPCLayerInferenceGrad:
    def test_linear_no_activation_analytic(self):
        """Linear 无激活使用解析梯度 Wᵀε — spec §4.2a"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        expected = W.weight.T @ layer.epsilon
        assert torch.allclose(grad, expected)

    def test_with_activation_autograd(self):
        """含激活使用 autograd fallback — spec §4.2b"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=nn.Tanh(), in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        assert grad.shape == (8,)
        # 沿 grad 方向移动应减小误差
        new_mu = layer.mu + 0.01 * grad
        old_err = layer.epsilon.norm()
        layer.mu = new_mu
        layer.compute_epsilon(mu_below)
        assert layer.epsilon.norm() < old_err

    def test_with_epsilon_above(self):
        """带 epsilon_above: 返回 Wᵀε - ε_above"""
        W = nn.Linear(8, 4, bias=False)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        epsilon_above = torch.randn(8)
        grad = layer.inference_grad(epsilon_above=epsilon_above)
        expected = W.weight.T @ layer.epsilon - epsilon_above
        assert torch.allclose(grad, expected)


class TestPCLayerLearn:
    def test_hebbian_update(self):
        """ΔW = lr · ε · μᵀ — spec §4.3"""
        W = nn.Linear(8, 4, bias=True)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        w_before = W.weight.data.clone()
        layer.learn(lr=0.01)
        expected = w_before + 0.01 * torch.outer(layer.epsilon, layer.mu)
        assert torch.allclose(W.weight.data, expected)

    def test_learn_no_autograd(self):
        """Linear 学习不使用 autograd — 解决 issue #21"""
        W = nn.Linear(8, 4, bias=True)
        layer = PCLayer(W=W, activation_fn=None, in_features=8,
                        out_features=4, operator_name="linear")
        layer.mu = torch.randn(8)
        mu_below = torch.randn(4)
        layer.compute_epsilon(mu_below)
        prev = torch.is_grad_enabled()
        torch.set_grad_enabled(False)
        try:
            layer.learn(lr=0.01)  # 不应抛异常
        finally:
            torch.set_grad_enabled(prev)

    def test_multi_layer_local_epsilon(self):
        """多层时各层 ε 独立计算"""
        W0 = nn.Linear(8, 16, bias=False)
        W1 = nn.Linear(16, 4, bias=False)
        layer0 = PCLayer(W=W0, activation_fn=None, in_features=8,
                         out_features=16, operator_name="linear")
        layer1 = PCLayer(W=W1, activation_fn=None, in_features=16,
                         out_features=4, operator_name="linear")
        layer0.mu = torch.randn(8)
        layer1.mu = torch.randn(16)
        obs = torch.randn(4)
        layer0.compute_epsilon(layer1.mu)
        layer1.compute_epsilon(obs)
        assert layer0.epsilon.shape == (16,)
        assert layer1.epsilon.shape == (4,)
        expected0 = layer1.mu - W0(layer0.mu)
        expected1 = obs - W1(layer1.mu)
        assert torch.allclose(layer0.epsilon, expected0)
        assert torch.allclose(layer1.epsilon, expected1)
