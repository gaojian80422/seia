"""
冻结与挑战机制测试。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.freezing import FreezingTracker, NodeState


class TestFreezingBasic:
    """冻结基本功能测试。"""

    def test_initial_state_active(self):
        config = SEIAConfig()
        tracker = FreezingTracker(config)
        assert tracker.state == NodeState.ACTIVE

    def test_no_freeze_with_high_error(self):
        """高误差不触发冻结。"""
        config = SEIAConfig(freeze_error_threshold=0.05, freeze_patience=10)
        tracker = FreezingTracker(config)
        for _ in range(100):
            tracker.record_step(0.1)  # 高于阈值
        assert not tracker.should_freeze()

    def test_freeze_with_low_error(self):
        """低误差持续足够步数触发冻结。"""
        config = SEIAConfig(freeze_error_threshold=0.05, freeze_patience=10)
        tracker = FreezingTracker(config)
        for _ in range(10):
            tracker.record_step(0.01)  # 低于阈值
        assert tracker.should_freeze()

    def test_freeze_resets_on_high_error(self):
        """中途误差回升重置计数。"""
        config = SEIAConfig(freeze_error_threshold=0.05, freeze_patience=10)
        tracker = FreezingTracker(config)
        for _ in range(8):
            tracker.record_step(0.01)
        tracker.record_step(0.1)  # 中断
        for _ in range(8):
            tracker.record_step(0.01)
        assert not tracker.should_freeze()  # 只有 8 步，不够 10

    def test_freeze_stops_parameter_updates(self):
        """冻结后参数 requires_grad=False。"""
        config = SEIAConfig()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        # 冻结前参数可训练
        for p in node.encoder.parameters():
            assert p.requires_grad

        pi_snapshot = torch.randn(config.prediction_interface_width)
        tracker.freeze(node, pi_snapshot)

        assert tracker.state == NodeState.FROZEN
        for p in node.encoder.parameters():
            assert not p.requires_grad
        for p in node.decoder.parameters():
            assert not p.requires_grad

    def test_freeze_snapshots_feature_identity_code(self):
        """冻结时快照特征身份码。"""
        config = SEIAConfig()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        pi_snapshot = torch.randn(config.prediction_interface_width)
        tracker.freeze(node, pi_snapshot)

        assert tracker.feature_identity_code is not None
        assert tracker.feature_identity_code.shape == (config.prediction_interface_width,)
        assert torch.equal(tracker.feature_identity_code, pi_snapshot)

    def test_frozen_node_still_predicts(self):
        """冻结节点仍能前向传播（只是不更新参数）。"""
        config = SEIAConfig()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        obs = torch.randn(config.observation_frame_width)
        pred_before = node.forward(obs).detach().clone()

        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        pred_after = node.forward(obs)
        assert torch.equal(pred_before, pred_after)


class TestChallengeBasic:
    """挑战机制基本测试。"""

    def test_no_challenge_when_active(self):
        """活跃节点不触发挑战。"""
        config = SEIAConfig()
        tracker = FreezingTracker(config)
        for _ in range(200):
            tracker.record_step(0.5)
        assert not tracker.should_challenge()

    def test_no_challenge_with_low_error(self):
        """冻结后低误差不触发挑战。"""
        config = SEIAConfig(
            challenge_error_threshold=0.15,
            challenge_patience=10,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        for _ in range(100):
            tracker.record_step(0.05)  # 低于挑战阈值
        assert not tracker.should_challenge()

    def test_challenge_triggered_by_high_error(self):
        """冻结后高误差持续触发挑战。"""
        config = SEIAConfig(
            challenge_error_threshold=0.15,
            challenge_patience=10,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        for _ in range(10):
            tracker.record_step(0.3)  # 高于挑战阈值
        assert tracker.should_challenge()

    def test_challenger_created_from_frozen(self):
        """挑战者从冻结节点克隆+变异。"""
        config = SEIAConfig()
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        challenger = tracker.start_challenge(node, config)
        assert challenger is not None
        assert tracker.state == NodeState.CHALLENGED

        # 挑战者参数可训练
        for p in challenger.encoder.parameters():
            assert p.requires_grad

        # 挑战者参数与冻结节点相似但不完全相同（有变异）
        frozen_params = list(node.encoder.parameters())[0].data
        challenger_params = list(challenger.encoder.parameters())[0].data
        # 不完全相同（因为变异）
        assert not torch.equal(frozen_params, challenger_params)
        # 但相关（因为克隆）
        diff = (frozen_params - challenger_params).abs().mean()
        assert diff < 0.1  # 变异幅度小

    def test_challenger_wins(self):
        """挑战者持续优于冻结节点 → 胜出。"""
        config = SEIAConfig(
            challenge_win_margin=0.1,
            challenge_win_patience=5,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))
        tracker.start_challenge(node, config)

        for _ in range(5):
            tracker.record_challenge_step(
                frozen_error=0.3,
                challenger_error=0.1,  # 远低于 0.3 * 0.9 = 0.27
            )
        assert tracker.challenger_wins()

    def test_challenger_loses(self):
        """挑战者未持续优于 → 不胜出。"""
        config = SEIAConfig(
            challenge_win_margin=0.1,
            challenge_win_patience=5,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))
        tracker.start_challenge(node, config)

        for _ in range(3):
            tracker.record_challenge_step(frozen_error=0.3, challenger_error=0.1)
        # 中断
        tracker.record_challenge_step(frozen_error=0.3, challenger_error=0.29)
        for _ in range(3):
            tracker.record_challenge_step(frozen_error=0.3, challenger_error=0.1)
        assert not tracker.challenger_wins()  # 中断后只有 3 步

    def test_complete_challenge_success(self):
        """挑战成功：节点替换。"""
        config = SEIAConfig()
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))
        challenger = tracker.start_challenge(node, config)

        winner = tracker.complete_challenge(success=True, node=node)
        assert winner is challenger
        assert tracker.state == NodeState.ACTIVE
        assert tracker.challenger is None

    def test_complete_challenge_failure(self):
        """挑战失败：回到冻结。"""
        config = SEIAConfig()
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))
        tracker.start_challenge(node, config)

        result = tracker.complete_challenge(success=False, node=node)
        assert result is None
        assert tracker.state == NodeState.FROZEN
        assert tracker.challenger is None


class TestTopology2DBasic:
    """2D 拓扑基本测试。"""

    def test_add_node_2d(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)

        slot = topo.add_node(0, 0)
        assert slot.position == (0, 0)
        assert topo.node_count == 1

    def test_max_positions_2d(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        assert topo.max_rows == 2
        assert topo.max_cols == 2

    def test_neighbors_2d(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=12, grid_width=12, patch_h=4, patch_w=4)

        topo.add_node(0, 0)
        topo.add_node(0, 1)
        topo.add_node(1, 0)

        neighbors = topo.get_neighbors(0, 0)
        assert (0, 1) in neighbors
        assert (1, 0) in neighbors

    def test_empty_neighbors_2d(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        topo.add_node(0, 0)

        empty = topo.get_empty_neighbors(0, 0)
        assert (0, 1) in empty
        assert (1, 0) in empty

    def test_connect_lateral_2d(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        topo.add_node(0, 0)
        topo.add_node(0, 1)

        conn = topo.connect_lateral((0, 0), (0, 1))
        assert conn is not None

        # 获取同一连接
        conn2 = topo.get_connection((0, 0), (0, 1))
        assert conn is conn2

        # 反向获取也一样
        conn3 = topo.get_connection((0, 1), (0, 0))
        assert conn is conn3

    def test_clone_from_parent_2d(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        parent_slot = topo.add_node(0, 0)

        child_slot = topo.add_node_from_parent(0, 1, parent_slot.node)
        assert child_slot.position == (0, 1)
        assert topo.node_count == 2

    def test_node_has_freezing_tracker(self):
        from src.topology import Topology2D
        config = SEIAConfig()
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        slot = topo.add_node(0, 0)

        assert slot.freezing_tracker is not None
        assert slot.freezing_tracker.state == NodeState.ACTIVE
