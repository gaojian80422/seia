"""
SEIANode 种子节点测试。

覆盖：创建、前向形状、预测接口约束、局部更新、状态保存/加载、梯度隔离。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode


class TestSEIANodeCreation:
    def test_create_default(self):
        """使用默认配置创建节点"""
        config = SEIAConfig()
        node = SEIANode(config)
        assert node.param_count > 0

    def test_param_count(self):
        """参数量应与网络结构一致"""
        config = SEIAConfig()
        node = SEIANode(config)
        # encoder: Linear(16, 8) = 16*8+8 = 136
        # decoder: Linear(8, 16) = 8*16+16 = 144
        # 总计 = 280
        expected = (16 * 8 + 8) + (8 * 16 + 16)
        assert node.param_count == expected


class TestSEIANodeForward:
    def setup_method(self):
        self.config = SEIAConfig()
        self.node = SEIANode(self.config)

    def test_forward_shape(self):
        """输出形状应与观察帧宽度一致"""
        frame = torch.randn(self.config.observation_frame_width)
        prediction = self.node.forward(frame)
        assert prediction.shape == (self.config.observation_frame_width,)

    def test_prediction_interface_width_constraint(self):
        """预测接口宽度是物理常量，不可变（详见 spec §3.4）"""
        # 验证 encoder 线性层输出维度 = prediction_interface_width
        encoder_linear = self.node.encoder[0]  # Sequential: Linear + ReLU
        assert encoder_linear.out_features == self.config.prediction_interface_width

        # 验证 decoder 输入维度 = prediction_interface_width
        assert self.node.decoder.in_features == self.config.prediction_interface_width

    def test_activation_count_updated(self):
        """前向传播后激活量应被更新"""
        frame = torch.randn(self.config.observation_frame_width)
        assert self.node.activation_count == 0
        self.node.forward(frame)
        assert self.node.activation_count > 0


class TestSEIANodeLocalUpdate:
    def setup_method(self):
        self.config = SEIAConfig()
        self.node = SEIANode(self.config)

    def test_local_update_reduces_error(self):
        """多次局部更新应降低预测误差"""
        torch.manual_seed(42)
        frame = torch.randn(self.config.observation_frame_width)
        target = torch.randn(self.config.observation_frame_width)

        errors = []
        for _ in range(50):
            prediction = self.node.forward(frame)
            pred_error = self.node.compute_prediction_error(prediction, target)
            loss = self.node.local_update(pred_error)
            errors.append(loss)

        # 最后的误差应显著小于初始
        assert errors[-1] < errors[0] * 0.5, "局部更新未能有效降低预测误差"

    def test_prediction_error_is_scalar(self):
        """预测误差应为标量"""
        frame = torch.randn(self.config.observation_frame_width)
        target = torch.randn(self.config.observation_frame_width)
        prediction = self.node.forward(frame)
        pred_error = self.node.compute_prediction_error(prediction, target)
        assert pred_error.dim() == 0

    def test_local_update_returns_float(self):
        """local_update 返回 float 标量"""
        frame = torch.randn(self.config.observation_frame_width)
        target = torch.randn(self.config.observation_frame_width)
        prediction = self.node.forward(frame)
        pred_error = self.node.compute_prediction_error(prediction, target)
        loss = self.node.local_update(pred_error)
        assert isinstance(loss, float)


class TestSEIANodeGradientIsolation:
    def test_two_nodes_independent(self):
        """两个节点的梯度应完全独立——禁止全局 loss 反向传播"""
        config = SEIAConfig()
        node_a = SEIANode(config)
        node_b = SEIANode(config)

        frame = torch.randn(config.observation_frame_width)
        target = torch.randn(config.observation_frame_width)

        # 更新 node_a
        pred_a = node_a.forward(frame)
        err_a = node_a.compute_prediction_error(pred_a, target)

        # 记录 node_b 的参数
        b_params_before = [p.clone() for p in node_b.encoder.parameters()]

        # node_a 执行局部更新
        node_a.local_update(err_a)

        # node_b 参数不应改变
        for p_before, p_after in zip(b_params_before, node_b.encoder.parameters()):
            assert torch.equal(p_before, p_after), "node_a 的更新影响了 node_b"


class TestSEIANodeState:
    def test_save_load_state(self):
        """保存/加载后预测应一致"""
        config = SEIAConfig()
        node = SEIANode(config)

        frame = torch.randn(config.observation_frame_width)
        pred_before = node.forward(frame).detach().clone()

        state = node.get_state()

        # 创建新节点并加载状态
        node2 = SEIANode(config)
        node2.load_state(state)

        pred_after = node2.forward(frame).detach()
        assert torch.allclose(pred_before, pred_after), "状态加载后预测不一致"

    def test_state_contains_required_keys(self):
        """状态字典应包含所有必要 key"""
        config = SEIAConfig()
        node = SEIANode(config)
        state = node.get_state()
        assert "encoder" in state
        assert "decoder" in state
        assert "optimizer" in state
        assert "config" in state
