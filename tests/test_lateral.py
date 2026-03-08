"""
横向连接机制测试。

验证 lateral_head、预测误差交换、融合。
详见 spec §5.2.1。
"""
import torch
import pytest
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection


class TestLateralConnection:
    """横向连接基本功能。"""

    def setup_method(self):
        self.config = SEIAConfig()
        self.conn = LateralConnection(self.config)

    def test_parameters_exist(self):
        """横向连接有可学习参数。"""
        params = self.conn.parameters()
        assert len(params) > 0
        # 2 个 lateral_head + 2 个 alpha
        total_params = sum(p.numel() for p in params)
        pi = self.config.prediction_interface_width
        # 2 个 Linear(pi, pi, bias=False) + 2 个标量 alpha
        assert total_params == 2 * pi * pi + 2

    def test_exchange_output_shapes(self):
        """交换和融合的输出形状正确。"""
        pi = self.config.prediction_interface_width
        z_a = torch.randn(pi)
        z_b = torch.randn(pi)

        z_a_fused, z_b_fused, err_a, err_b = self.conn.exchange_and_fuse(z_a, z_b)

        assert z_a_fused.shape == (pi,)
        assert z_b_fused.shape == (pi,)
        assert err_a.shape == ()  # 标量
        assert err_b.shape == ()

    def test_alpha_initialized_small(self):
        """融合系数 α 初始值很小。"""
        assert self.conn.alpha_a.item() == pytest.approx(0.01)
        assert self.conn.alpha_b.item() == pytest.approx(0.01)

    def test_fused_close_to_original_initially(self):
        """初始时融合结果与原始值接近（因为 α 很小）。"""
        pi = self.config.prediction_interface_width
        z_a = torch.randn(pi)
        z_b = torch.randn(pi)

        z_a_fused, z_b_fused, _, _ = self.conn.exchange_and_fuse(z_a, z_b)

        # α=0.01 且 head 随机初始化，融合偏移应该较小
        diff_a = (z_a_fused - z_a).abs().max().item()
        assert diff_a < 2.0  # 宽松约束，确保不是完全不同的值

    def test_lateral_error_positive(self):
        """横向预测误差为非负。"""
        pi = self.config.prediction_interface_width
        z_a = torch.randn(pi)
        z_b = torch.randn(pi)

        _, _, err_a, err_b = self.conn.exchange_and_fuse(z_a, z_b)

        assert err_a.item() >= 0
        assert err_b.item() >= 0

    def test_gradients_flow(self):
        """梯度可以通过横向连接反传。"""
        pi = self.config.prediction_interface_width
        z_a = torch.randn(pi, requires_grad=True)
        z_b = torch.randn(pi, requires_grad=True)

        z_a_fused, _, err_a, _ = self.conn.exchange_and_fuse(z_a, z_b)

        # 对融合结果求和并反传
        loss = z_a_fused.sum() + err_a
        loss.backward()

        assert z_a.grad is not None
        assert z_b.grad is not None


class TestLateralWithNodes:
    """横向连接与节点集成测试。"""

    def test_encode_decode_roundtrip(self):
        """节点的 encode + decode 与 forward 一致。"""
        config = SEIAConfig()
        node = SEIANode(config)

        frame = torch.randn(config.observation_frame_width)
        pred_forward = node.forward(frame)

        z = node.encode(frame)
        pred_split = node.decode(z)

        assert torch.allclose(pred_forward, pred_split)

    def test_two_nodes_lateral_communication(self):
        """两个节点通过横向连接交换信息后误差可降低。"""
        config = SEIAConfig()
        node_a = SEIANode(config)
        node_b = SEIANode(config)
        conn = LateralConnection(config)

        # 构造优化器，包含两个节点和横向连接的参数
        params = (
            list(node_a.encoder.parameters())
            + list(node_a.decoder.parameters())
            + list(node_b.encoder.parameters())
            + list(node_b.decoder.parameters())
            + conn.parameters()
        )
        optimizer = torch.optim.Adam(params, lr=1e-2)

        # 简单任务：A 看 [1,0,...] B 看 [0,1,...] 互相预测
        input_a = torch.zeros(config.observation_frame_width)
        input_a[0] = 1.0
        input_b = torch.zeros(config.observation_frame_width)
        input_b[1] = 1.0
        target_a = input_b.clone()  # A 应该预测 B 的状态
        target_b = input_a.clone()  # B 应该预测 A 的状态

        errors = []
        for step in range(50):
            optimizer.zero_grad()

            z_a = node_a.encode(input_a)
            z_b = node_b.encode(input_b)

            z_a_f, z_b_f, lat_err_a, lat_err_b = conn.exchange_and_fuse(z_a, z_b)

            pred_a = node_a.decode(z_a_f)
            pred_b = node_b.decode(z_b_f)

            # 主预测误差 + 横向预测误差
            main_err = ((pred_a - target_a) ** 2).mean() + (
                (pred_b - target_b) ** 2
            ).mean()
            total_err = main_err + lat_err_a + lat_err_b

            total_err.backward()
            optimizer.step()
            errors.append(main_err.item())

        # 误差应下降
        assert errors[-1] < errors[0]
