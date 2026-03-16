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


from src.adversarial import AdversarialWrapper


class TestPCLayerAdversarialLearn:
    def _make_adversarial_layer(self):
        """创建一个含 AdversarialWrapper 的 PCLayer"""
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg, adv_lr_scale=0.5)
        return PCLayer(W=w, activation_fn=None, in_features=8,
                       out_features=8, operator_name="linear")

    def test_adversarial_learn_delegates(self):
        """对抗层 learn 委托给 AdversarialWrapper"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        w_pos_before = layer.W.W_pos.weight.data.clone()
        w_neg_before = layer.W.W_neg.weight_orig.data.clone()
        layer.learn(lr=0.01)
        # W⁺ 应改变 (Hebbian)
        assert not torch.allclose(layer.W.W_pos.weight.data, w_pos_before)
        # W⁻ 应改变 (anti-Hebbian)
        assert not torch.allclose(layer.W.W_neg.weight_orig.data, w_neg_before)

    def test_adversarial_learn_directions(self):
        """W⁺ Hebbian 方向, W⁻ anti-Hebbian 方向"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.ones(8)
        layer.epsilon = torch.ones(8)
        w_pos_before = layer.W.W_pos.weight.data.clone()
        w_neg_before = layer.W.W_neg.weight_orig.data.clone()
        layer.learn(lr=0.01)
        # W⁺: += lr * outer(eps_pos, mu) → 权重增大
        delta_pos = layer.W.W_pos.weight.data - w_pos_before
        assert (delta_pos > 0).all()
        # W⁻: -= adv_lr * outer(eps_neg, mu) → 权重减小
        delta_neg = layer.W.W_neg.weight_orig.data - w_neg_before
        assert (delta_neg < 0).all()


class TestPCLayerAdversarialInferenceGrad:
    def _make_adversarial_layer(self, with_activation=False):
        pos = nn.Linear(8, 4, bias=False)
        neg = nn.Linear(8, 4, bias=False)
        w = AdversarialWrapper(pos, neg)
        act = nn.Tanh() if with_activation else None
        return PCLayer(W=w, activation_fn=act, in_features=8,
                       out_features=8, operator_name="linear")

    def test_adversarial_inference_grad_shape(self):
        """对抗层推理梯度形状正确"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        assert grad.shape == (8,)

    def test_adversarial_inference_grad_reduces_error(self):
        """沿推理梯度方向移动应减小预测误差"""
        layer = self._make_adversarial_layer()
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        old_err = layer.epsilon.norm()
        grad = layer.inference_grad()
        layer.mu = layer.mu + 0.01 * grad
        layer.compute_epsilon(mu_below)
        assert layer.epsilon.norm() < old_err

    def test_adversarial_with_activation(self):
        """对抗层 + activation 走 autograd fallback"""
        layer = self._make_adversarial_layer(with_activation=True)
        layer.mu = torch.randn(8)
        mu_below = torch.randn(8)
        layer.compute_epsilon(mu_below)
        grad = layer.inference_grad()
        assert grad.shape == (8,)


class TestPCLayerGain:
    """稳态可塑性 gain 机制测试 — spec §4.5"""

    def test_gain_initialization(self):
        """gain 初始值为 1.0"""
        layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
        assert layer.gain == 1.0

    def test_gain_update_high_activity(self):
        """predict() 输出活动度过高时 gain 应下调"""
        layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
        # 用大 mu 使 predict() 输出饱和（tanh → ±1，activity ≈ 1.0 > target=0.3）
        layer.mu = torch.ones(8) * 10.0
        layer.update_gain(tau=50.0, target=0.3)
        assert layer.gain < 1.0

    def test_gain_update_low_activity(self):
        """predict() 输出活动度过低时 gain 应上调"""
        layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
        # gain 很小时 predict() 输出接近 0（activity ≈ 0 < target=0.3）
        layer.gain = 0.001
        layer.mu = torch.ones(8) * 0.5
        layer.update_gain(tau=50.0, target=0.3)
        assert layer.gain > 0.001

    def test_gain_clamped(self):
        """gain 下界为 0.01，不能无限缩小"""
        layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
        layer.gain = 0.02
        layer.mu = torch.ones(8) * 0.9
        for _ in range(1000):
            layer.update_gain(tau=1.0, target=0.3)
        assert layer.gain >= 0.01

    def test_gain_affects_prediction(self):
        """gain 改变时 predict() 输出应不同"""
        layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
        layer.mu = torch.randn(8)
        pred1 = layer.predict().clone()
        layer.gain = 0.5
        pred2 = layer.predict()
        assert not torch.allclose(pred1, pred2)

    def test_gain_one_no_effect(self):
        """gain=1.0 时输出形状正确且不为 None"""
        layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
        layer.mu = torch.randn(8)
        layer.gain = 1.0
        pred = layer.predict()
        assert pred is not None
        assert pred.shape == (16,)
