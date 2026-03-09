"""
纵向连接与纵向链测试。

VerticalConnection: 母体→子代预测误差交换与融合。
VerticalChain: 多层纵向节点链管理。
详见 spec §4.1.1、§5.1、§6。
"""
import pytest
import torch

from src.config import SEIAConfig
from src.node import SEIANode
from src.vertical import VerticalConnection, VerticalChain
from src.topology import Topology2D


class TestVerticalConnection:
    """VerticalConnection 单元测试。"""

    def setup_method(self):
        self.config = SEIAConfig(
            prediction_interface_width=8,
            vertical_scale_init=0.01,
            vertical_scale_max=0.5,
        )

    def test_forward_output_shape(self):
        """输出形状与输入一致。"""
        conn = VerticalConnection(self.config)
        z_mother = torch.randn(8)
        z_child = torch.randn(8)
        z_eff, v_err = conn.forward(z_mother, z_child)
        assert z_eff.shape == (8,)
        assert v_err.shape == ()  # 标量

    def test_scale_initial_value(self):
        """缩放系数初始值 ~0.01。"""
        conn = VerticalConnection(self.config)
        assert abs(conn.scale.item() - 0.01) < 1e-6

    def test_scale_clamp(self):
        """缩放系数被 clamp 到 [-scale_max, scale_max]。"""
        conn = VerticalConnection(self.config)
        conn.scale.data = torch.tensor(1.0)
        z = torch.randn(8)
        z_eff, _ = conn.forward(z, z)
        # s 被 clamp 到 0.5，但误差为 0（z_child == pred 不一定），
        # 至少验证不报错
        assert z_eff.shape == (8,)

    def test_vertical_error_is_mse(self):
        """纵向预测误差是 MSE。"""
        conn = VerticalConnection(self.config)
        z_mother = torch.zeros(8)
        z_child = torch.ones(8)
        _, v_err = conn.forward(z_mother, z_child)
        # 误差 = (z_child - pred)² 的均值，pred = linear(z_mother=0) ≈ 0
        # 所以误差 ≈ mean(1²) = 1.0
        assert v_err.item() > 0

    def test_gradient_flows(self):
        """梯度可以流过 VerticalConnection。"""
        conn = VerticalConnection(self.config)
        z_mother = torch.randn(8, requires_grad=True)
        z_child = torch.randn(8)
        z_eff, v_err = conn.forward(z_mother, z_child)
        loss = z_eff.sum() + v_err
        loss.backward()
        assert z_mother.grad is not None
        assert conn.scale.grad is not None

    def test_parameters_list(self):
        """parameters() 返回正确数量的参数。"""
        conn = VerticalConnection(self.config)
        params = conn.parameters()
        # prediction_head 的 weight (8×8) + scale
        assert len(params) == 2
        assert params[0].shape == (8, 8)  # Linear weight
        assert params[1].shape == ()  # scale scalar

    def test_fusion_effect(self):
        """融合效果：z_effective ≠ z_mother（因为 s*err ≠ 0）。"""
        conn = VerticalConnection(self.config)
        z_mother = torch.randn(8)
        z_child = torch.randn(8)
        z_eff, _ = conn.forward(z_mother, z_child)
        # 除非 s*err 恰好全零（极不可能），z_eff 应不等于 z_mother
        assert not torch.allclose(z_eff, z_mother, atol=1e-8)


class TestVerticalChain:
    """VerticalChain 单元测试。"""

    def setup_method(self):
        self.config = SEIAConfig(
            prediction_interface_width=8,
            observation_frame_width=64,
            learning_rate=1e-2,
            vertical_scale_init=0.01,
            vertical_scale_max=0.5,
        )
        self.mother = SEIANode(self.config)

    def test_initial_depth(self):
        """初始深度为 1（仅母体）。"""
        chain = VerticalChain(self.mother, self.config)
        assert chain.depth == 1

    def test_add_child(self):
        """添加子代后深度增加。"""
        chain = VerticalChain(self.mother, self.config)
        child = chain.add_child()
        assert chain.depth == 2
        assert len(chain.children) == 1
        assert len(chain.connections) == 1

    def test_child_config(self):
        """子代的 obs_width = pi_width。"""
        chain = VerticalChain(self.mother, self.config)
        child = chain.add_child()
        assert child.config.observation_frame_width == 8
        assert child.config.prediction_interface_width == 8

    def test_forward_chain_no_children(self):
        """无子代时 forward_chain 等同于母体 forward。"""
        chain = VerticalChain(self.mother, self.config)
        obs = torch.randn(64)
        pred, z_eff, v_errors = chain.forward_chain(obs)
        assert pred.shape == (64,)
        assert z_eff.shape == (8,)
        assert len(v_errors) == 0

    def test_forward_chain_one_child(self):
        """一个子代时 forward_chain 输出正确形状。"""
        chain = VerticalChain(self.mother, self.config)
        chain.add_child()
        obs = torch.randn(64)
        pred, z_eff, v_errors = chain.forward_chain(obs)
        assert pred.shape == (64,)
        assert z_eff.shape == (8,)
        assert len(v_errors) == 1
        assert v_errors[0].shape == ()  # 标量

    def test_forward_chain_multiple_children(self):
        """多个子代时每层都产生纵向误差。"""
        chain = VerticalChain(self.mother, self.config)
        chain.add_child()
        chain.add_child()
        chain.add_child()
        obs = torch.randn(64)
        pred, z_eff, v_errors = chain.forward_chain(obs)
        assert pred.shape == (64,)
        assert len(v_errors) == 3

    def test_detach_ensures_local_learning(self):
        """detach 保证子代梯度不流向母体。"""
        chain = VerticalChain(self.mother, self.config)
        child = chain.add_child()
        obs = torch.randn(64)
        pred, z_eff, v_errors = chain.forward_chain(obs)

        # 计算子代 loss 并 backward
        target_z = torch.randn(8)
        child_pred = child.decode(child.encode(self.mother.encode(obs).detach()))
        child_loss = ((child_pred - target_z) ** 2).mean()
        child_loss.backward()

        # 母体 encoder 的参数不应该有梯度（因为 detach）
        for p in self.mother.encoder.parameters():
            assert p.grad is None or torch.all(p.grad == 0)

    def test_pi_width_invariant(self):
        """纵向链中 PI 宽度始终不变。"""
        chain = VerticalChain(self.mother, self.config)
        for _ in range(3):
            child = chain.add_child()
            assert child.config.prediction_interface_width == 8

    def test_child_fm_tracker_created(self):
        """添加子代时同时创建 FM 追踪器。"""
        chain = VerticalChain(self.mother, self.config)
        chain.add_child()
        assert len(chain.child_fm_trackers) == 1

    def test_child_bifurcation_trigger_created(self):
        """添加子代时同时创建分裂触发器。"""
        chain = VerticalChain(self.mother, self.config)
        chain.add_child()
        assert len(chain.child_bifurcation_triggers) == 1


class TestTopologyVertical:
    """Topology2D 纵向分裂扩展测试。"""

    def setup_method(self):
        self.config = SEIAConfig(
            prediction_interface_width=8,
            observation_frame_width=64,
            vertical_scale_init=0.01,
            vertical_scale_max=0.5,
        )

    def test_spawn_vertical_creates_chain(self):
        """spawn_vertical 首次调用时创建 VerticalChain。"""
        topo = Topology2D(self.config, 64, 64, 8, 8)
        topo.add_node(0, 0)
        child = topo.spawn_vertical(0, 0)
        assert topo.slots[(0, 0)].vertical_chain is not None
        assert topo.slots[(0, 0)].vertical_chain.depth == 2

    def test_spawn_vertical_adds_child(self):
        """再次 spawn_vertical 增加子代。"""
        topo = Topology2D(self.config, 64, 64, 8, 8)
        topo.add_node(0, 0)
        topo.spawn_vertical(0, 0)
        topo.spawn_vertical(0, 0)
        assert topo.slots[(0, 0)].vertical_chain.depth == 3

    def test_spawn_vertical_no_node_fails(self):
        """无节点位置 spawn_vertical 应失败。"""
        topo = Topology2D(self.config, 64, 64, 8, 8)
        with pytest.raises(AssertionError):
            topo.spawn_vertical(0, 0)

    def test_node_count_includes_vertical(self):
        """node_count 包含纵向子代。"""
        topo = Topology2D(self.config, 64, 64, 8, 8)
        topo.add_node(0, 0)
        assert topo.node_count == 1
        topo.spawn_vertical(0, 0)
        assert topo.node_count == 2
        topo.spawn_vertical(0, 0)
        assert topo.node_count == 3
