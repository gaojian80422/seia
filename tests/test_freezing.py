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
        config = SEIAConfig(freeze_permanent=False)
        tracker = FreezingTracker(config)
        for _ in range(200):
            tracker.record_step(0.5)
        assert not tracker.should_challenge()

    def test_no_challenge_with_low_error(self):
        """冻结后低误差不触发挑战。"""
        config = SEIAConfig(
            freeze_permanent=False,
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
            freeze_permanent=False,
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
        config = SEIAConfig(freeze_permanent=False)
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
            freeze_permanent=False,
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
            freeze_permanent=False,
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
        config = SEIAConfig(freeze_permanent=False)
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
        config = SEIAConfig(freeze_permanent=False)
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


# ====== P2：挑战者来源选择策略 ======

class TestChallengeSourceStrategy:
    """challenge_source_strategy 三种策略行为验证。"""

    def _setup_frozen_node_with_library(self, strategy="error_ratio"):
        """创建冻结节点 + 算子库的测试设施。"""
        from src.operator_library import OperatorLibrary

        config = SEIAConfig(
            freeze_permanent=False,
            challenge_source_strategy=strategy,
            challenge_dramatic_multiplier=3.0,
            library_similarity_threshold=0.0,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        pi = torch.randn(config.prediction_interface_width)
        tracker.freeze(node, pi, frozen_error=0.01)

        lib = OperatorLibrary()
        lib.register(node, pi, fm_value=1.0, frozen_error=0.01)

        return config, node, tracker, lib

    def test_error_ratio_below_threshold_uses_clone(self):
        """error_ratio 策略：误差比低于 multiplier → clone_mutate。"""
        config, node, tracker, lib = self._setup_frozen_node_with_library("error_ratio")

        # 误差比 = 0.02 / 0.01 = 2.0 < 3.0 → 不走库
        challenger = tracker.start_challenge(
            node, config, current_error=0.02, operator_library=lib
        )
        assert tracker.challenger_source == "clone_mutate"

    def test_error_ratio_above_threshold_uses_library(self):
        """error_ratio 策略：误差比高于 multiplier → 从库检索。"""
        config, node, tracker, lib = self._setup_frozen_node_with_library("error_ratio")

        # 误差比 = 0.05 / 0.01 = 5.0 > 3.0 → 走库
        challenger = tracker.start_challenge(
            node, config, current_error=0.05, operator_library=lib
        )
        assert tracker.challenger_source is not None
        assert tracker.challenger_source.startswith("library:")

    def test_library_first_always_uses_library(self):
        """library_first 策略：有库就用库，不管误差比。"""
        config, node, tracker, lib = self._setup_frozen_node_with_library("library_first")

        # 误差比 = 0.011 / 0.01 = 1.1 < 3.0，但 library_first 无视误差比
        challenger = tracker.start_challenge(
            node, config, current_error=0.011, operator_library=lib
        )
        assert tracker.challenger_source is not None
        assert tracker.challenger_source.startswith("library:")

    def test_library_first_falls_back_to_clone(self):
        """library_first 策略：库为空时退回 clone_mutate。"""
        from src.operator_library import OperatorLibrary

        config = SEIAConfig(
            freeze_permanent=False,
            challenge_source_strategy="library_first",
            library_similarity_threshold=0.99,  # 极高阈值，确保匹配不到
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        pi = torch.randn(config.prediction_interface_width)
        tracker.freeze(node, pi, frozen_error=0.01)

        # 库中有算子但方向完全不同
        lib = OperatorLibrary()
        other_node = SEIANode(config)
        lib.register(other_node, -pi)  # 反方向，相似度为 -1

        challenger = tracker.start_challenge(
            node, config, current_error=0.05, operator_library=lib
        )
        assert tracker.challenger_source == "clone_mutate"

    def test_clone_only_never_uses_library(self):
        """clone_only 策略：始终 clone_mutate，即使库中有完美匹配。"""
        config, node, tracker, lib = self._setup_frozen_node_with_library("clone_only")

        # 误差比很高，库中有完美匹配，但 clone_only 不走库
        challenger = tracker.start_challenge(
            node, config, current_error=1.0, operator_library=lib
        )
        assert tracker.challenger_source == "clone_mutate"

    def test_library_first_no_library_provided(self):
        """library_first 策略：未提供库时退回 clone_mutate。"""
        config = SEIAConfig(freeze_permanent=False, challenge_source_strategy="library_first")
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        pi = torch.randn(config.prediction_interface_width)
        tracker.freeze(node, pi, frozen_error=0.01)

        challenger = tracker.start_challenge(node, config, current_error=0.05)
        assert tracker.challenger_source == "clone_mutate"

    def test_library_retrieves_superseded_for_challenge(self):
        """库挑战时 include_superseded=True，SUPERSEDED 算子也可用。"""
        from src.operator_library import OperatorLibrary

        config = SEIAConfig(
            freeze_permanent=False,
            challenge_source_strategy="library_first",
            library_similarity_threshold=0.0,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        pi = torch.randn(config.prediction_interface_width)
        tracker.freeze(node, pi, frozen_error=0.01)

        lib = OperatorLibrary()
        op_id = lib.register(node, pi, fm_value=1.0)
        lib.mark_superseded(op_id)
        assert lib.active_count == 0

        # library_first + include_superseded → 仍能找到
        challenger = tracker.start_challenge(
            node, config, current_error=0.05, operator_library=lib
        )
        assert tracker.challenger_source is not None
        assert tracker.challenger_source.startswith("library:")


class TestPermanentFreeze:
    """彻底冻结模式（freeze_permanent=True）行为验证。"""

    def test_permanent_freeze_blocks_challenge(self):
        """彻底冻结模式下，高误差不触发挑战。"""
        config = SEIAConfig(
            freeze_permanent=True,
            challenge_error_threshold=0.15,
            challenge_patience=10,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        # 持续高误差
        for _ in range(100):
            tracker.record_step(0.5)
        assert not tracker.should_challenge()
        # 内部计数器也不应累积
        assert tracker._high_error_count == 0

    def test_permanent_freeze_keeps_frozen_state(self):
        """彻底冻结后状态始终为 FROZEN。"""
        config = SEIAConfig(freeze_permanent=True)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        for _ in range(200):
            tracker.record_step(1.0)  # 极高误差
        assert tracker.state == NodeState.FROZEN

    def test_permanent_freeze_params_stay_frozen(self):
        """彻底冻结后参数始终不可训练。"""
        config = SEIAConfig(freeze_permanent=True)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        for _ in range(100):
            tracker.record_step(1.0)
        for p in node.encoder.parameters():
            assert not p.requires_grad
        for p in node.decoder.parameters():
            assert not p.requires_grad

    def test_default_is_permanent(self):
        """默认配置 freeze_permanent=True，挑战被阻止。"""
        config = SEIAConfig(
            challenge_error_threshold=0.15,
            challenge_patience=10,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        for _ in range(10):
            tracker.record_step(0.3)
        assert not tracker.should_challenge()

    def test_explicit_non_permanent_allows_challenge(self):
        """显式 freeze_permanent=False 时挑战正常工作。"""
        config = SEIAConfig(
            freeze_permanent=False,
            challenge_error_threshold=0.15,
            challenge_patience=10,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width))

        for _ in range(10):
            tracker.record_step(0.3)
        assert tracker.should_challenge()

    def test_freeze_condition_unaffected(self):
        """彻底冻结模式不影响冻结触发条件（只影响挑战）。"""
        config = SEIAConfig(
            freeze_permanent=True,
            freeze_error_threshold=0.05,
            freeze_patience=10,
        )
        tracker = FreezingTracker(config)
        for _ in range(10):
            tracker.record_step(0.01)
        assert tracker.should_freeze()


class TestAdaptiveThresholds:
    """冻结/挑战自适应阈值测试（技术债务 #13，methodology/07）。"""

    def test_warmup_uses_absolute_fallback(self):
        """warmup 期间使用绝对值 fallback。"""
        config = SEIAConfig(
            adaptive_threshold_warmup=50,
            freeze_error_threshold=0.05,
            freeze_patience=5,
        )
        tracker = FreezingTracker(config)
        # warmup 期间（< 50 步），阈值应为绝对值 0.05
        assert tracker._get_freeze_threshold() == 0.05
        # 送入 10 步 warmup 数据
        for _ in range(10):
            tracker.record_step(0.5)
        # 还在 warmup 期，仍用绝对值
        assert tracker._adaptive_freeze_threshold is None
        assert tracker._get_freeze_threshold() == 0.05

    def test_adaptive_threshold_computed_after_warmup(self):
        """warmup 完成后自适应值正确计算。"""
        config = SEIAConfig(
            adaptive_threshold_warmup=10,
            freeze_relative_ratio=0.1,
            freeze_error_threshold=999.0,  # 绝对值故意设大以区分
            freeze_patience=100,
        )
        tracker = FreezingTracker(config)
        # 送入 10 步均匀误差 = 1.0
        for _ in range(10):
            tracker.record_step(1.0)
        # 自适应阈值 = mean(1.0) * 0.1 = 0.1
        assert tracker._adaptive_freeze_threshold is not None
        assert abs(tracker._adaptive_freeze_threshold - 0.1) < 1e-10
        assert abs(tracker._get_freeze_threshold() - 0.1) < 1e-10

    def test_adaptive_freeze_triggers_correctly(self):
        """自适应阈值下冻结触发正确。"""
        config = SEIAConfig(
            adaptive_threshold_warmup=5,
            freeze_relative_ratio=0.1,
            freeze_error_threshold=999.0,
            freeze_patience=3,
        )
        tracker = FreezingTracker(config)
        # warmup: 5 步 error=2.0 → 自适应阈值 = 2.0 * 0.1 = 0.2
        for _ in range(5):
            tracker.record_step(2.0)
        assert not tracker.should_freeze()
        # 3 步 error=0.1 < 0.2 → 触发冻结
        for _ in range(3):
            tracker.record_step(0.1)
        assert tracker.should_freeze()

    def test_challenge_threshold_uses_snapshot(self):
        """挑战阈值使用 frozen_snapshot_error × multiplier。"""
        config = SEIAConfig(
            freeze_permanent=False,
            challenge_relative_multiplier=10.0,
            challenge_error_threshold=999.0,  # 绝对值故意设大
            challenge_patience=3,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(config.prediction_interface_width),
                       frozen_error=0.05)
        # 挑战阈值 = 0.05 * 10.0 = 0.5
        assert abs(tracker._get_challenge_threshold() - 0.5) < 1e-10
        # error=0.6 > 0.5 → 触发
        for _ in range(3):
            tracker.record_step(0.6)
        assert tracker.should_challenge()

    def test_challenge_threshold_fallback_no_snapshot(self):
        """无 frozen_snapshot_error 时使用绝对值 fallback。"""
        config = SEIAConfig(
            freeze_permanent=False,
            challenge_error_threshold=0.15,
            challenge_patience=3,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        # 冻结时不传 frozen_error（默认 0.0）
        tracker.freeze(node, torch.randn(config.prediction_interface_width))
        # 无有效 snapshot → fallback 到 0.15
        assert tracker._get_challenge_threshold() == 0.15

    def test_backward_compatibility(self):
        """默认配置下行为与修改前一致（向后兼容）。"""
        config = SEIAConfig(
            freeze_error_threshold=0.05,
            freeze_patience=10,
            adaptive_threshold_warmup=50,
        )
        tracker = FreezingTracker(config)
        # 只送 10 步（不够 warmup），应使用绝对值
        for _ in range(10):
            tracker.record_step(0.01)
        assert tracker.should_freeze()
        assert tracker._adaptive_freeze_threshold is None
