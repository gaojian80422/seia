"""
Step 6 集成测试：算子库 + 冻结入库 + 挑战者来源选择。

Quick 测试：冻结入库链条（< 2s）
Functional 测试：来源选择 + 库检索（< 10s）
Regression 测试：向后兼容（< 5s）
"""
import pytest
import torch

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import GameOfLifeGenerator
from src.fm import FMTracker
from src.freezing import FreezingTracker, NodeState
from src.operator_library import OperatorLibrary, OperatorStatus


GRID_H, GRID_W = 16, 16
PATCH_H, PATCH_W = 4, 4
OBS_WIDTH = PATCH_H * PATCH_W  # 16
PI_WIDTH = 8


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=OBS_WIDTH,
        learning_rate=5e-3,
        fm_window_size=50,
        freeze_error_threshold=0.05,
        freeze_patience=20,
        challenge_error_threshold=0.15,
        challenge_patience=10,
        challenge_win_margin=0.05,
        challenge_win_patience=15,
        challenge_dramatic_multiplier=3.0,
        library_similarity_threshold=0.5,
        adaptive_threshold_warmup=99999,  # 禁用自适应，使用绝对值（测试显式指定阈值）
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def train_node(node, data_gen, steps):
    """训练节点若干步，返回最终误差和 FM 跟踪器。"""
    fm = FMTracker(window_size=50)
    last_error = 0.0
    for _ in range(steps):
        frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        data_gen.step()
        target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

        pred = node.forward(frame)
        err = node.compute_prediction_error(pred, target)
        last_error = node.local_update(err)
        fm.record_step(last_error, node.param_count, node.activation_count)
    return last_error, fm


# ====== Quick 测试：冻结→入库链条 ======

class TestFreezeToLibrary:
    """冻结自动入库链条。"""

    def test_freeze_with_library(self):
        """freeze() 带 operator_library 参数自动入库。"""
        config = make_config()
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        pi_snapshot = torch.randn(PI_WIDTH)
        op_id = tracker.freeze(
            node, pi_snapshot,
            frozen_error=0.01,
            operator_library=lib,
            fm_value=5.0,
            environment_tag="B3/S23",
        )

        assert op_id is not None
        assert len(lib) == 1
        entry = lib.get_entry(op_id)
        assert entry.frozen_error == 0.01
        assert entry.fm_value == 5.0
        assert entry.environment_tag == "B3/S23"
        assert torch.allclose(entry.feature_identity_code, pi_snapshot)

    def test_freeze_without_library(self):
        """freeze() 不带 library 参数保持原有行为。"""
        config = make_config()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        pi_snapshot = torch.randn(PI_WIDTH)
        result = tracker.freeze(node, pi_snapshot)

        # 返回 None，不入库
        assert result is None
        assert tracker.state == NodeState.FROZEN
        assert tracker.feature_identity_code is not None

    def test_frozen_snapshot_error_recorded(self):
        """冻结时记录误差快照。"""
        config = make_config()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        tracker.freeze(node, torch.randn(PI_WIDTH), frozen_error=0.008)
        assert tracker.frozen_snapshot_error == 0.008

    def test_multiple_freeze_accumulate(self):
        """多次冻结在库中累积。"""
        config = make_config()
        lib = OperatorLibrary()

        for i in range(3):
            node = SEIANode(config)
            tracker = FreezingTracker(config)
            fic = torch.randn(PI_WIDTH)
            tracker.freeze(
                node, fic,
                frozen_error=0.01 * i,
                operator_library=lib,
                environment_tag=f"env_{i}",
            )

        assert len(lib) == 3
        assert lib.active_count == 3


# ====== Functional 测试：挑战者来源选择 ======

class TestChallengerSourceSelection:
    """挑战者来源选择逻辑（spec §8.3.4 + methodology/05）。"""

    def test_clone_mutate_when_no_library(self):
        """无库时始终克隆+变异。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(PI_WIDTH), frozen_error=0.01)

        challenger = tracker.start_challenge(node, config)
        assert challenger is not None
        assert tracker.challenger_source == "clone_mutate"

    def test_clone_mutate_on_mild_error(self):
        """误差轻微上升 → 克隆+变异（即使有库）。"""
        config = make_config(freeze_permanent=False, challenge_dramatic_multiplier=3.0)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        # 入库一个算子
        other_node = SEIANode(config)
        lib.register(other_node, torch.randn(PI_WIDTH))

        tracker.freeze(node, torch.randn(PI_WIDTH), frozen_error=0.01)

        # 轻微上升: 0.02 < 0.01 * 3.0
        challenger = tracker.start_challenge(
            node, config,
            current_error=0.02,
            operator_library=lib,
        )
        assert tracker.challenger_source == "clone_mutate"

    def test_library_on_dramatic_error(self):
        """误差剧烈飙升 → 从库检索。"""
        config = make_config(
            freeze_permanent=False,
            challenge_dramatic_multiplier=3.0,
            library_similarity_threshold=0.0,  # 放宽阈值
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        # 用相同的 fic 入库一个算子
        fic = torch.tensor([1.0, 0.5, 0.3, 0, 0, 0, 0, 0])
        other_node = SEIANode(config)
        lib.register(other_node, fic)

        tracker.freeze(node, fic, frozen_error=0.01)

        # 剧烈飙升: 0.05 > 0.01 * 3.0
        challenger = tracker.start_challenge(
            node, config,
            current_error=0.05,
            operator_library=lib,
        )
        assert tracker.challenger_source is not None
        assert tracker.challenger_source.startswith("library:")

    def test_fallback_when_library_empty(self):
        """库为空时退回克隆+变异。"""
        config = make_config(
            freeze_permanent=False,
            challenge_dramatic_multiplier=3.0,
            library_similarity_threshold=0.0,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()  # 空库

        tracker.freeze(node, torch.randn(PI_WIDTH), frozen_error=0.01)

        challenger = tracker.start_challenge(
            node, config,
            current_error=0.05,
            operator_library=lib,
        )
        assert tracker.challenger_source == "clone_mutate"

    def test_fallback_when_no_similar(self):
        """库中无足够相似算子时退回克隆+变异。"""
        config = make_config(
            freeze_permanent=False,
            challenge_dramatic_multiplier=3.0,
            library_similarity_threshold=0.9,  # 严格阈值
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        # 入库一个正交方向的算子
        other_node = SEIANode(config)
        lib.register(other_node, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1.0]))

        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        tracker.freeze(node, fic, frozen_error=0.01)

        challenger = tracker.start_challenge(
            node, config,
            current_error=0.05,
            operator_library=lib,
        )
        assert tracker.challenger_source == "clone_mutate"

    def test_library_challenger_is_trainable(self):
        """从库恢复的挑战者可以训练。"""
        config = make_config(
            freeze_permanent=False,
            challenge_dramatic_multiplier=3.0,
            library_similarity_threshold=0.0,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        fic = torch.randn(PI_WIDTH)
        other_node = SEIANode(config)
        lib.register(other_node, fic)

        tracker.freeze(node, fic, frozen_error=0.01)
        challenger = tracker.start_challenge(
            node, config,
            current_error=0.05,
            operator_library=lib,
        )

        # 可以训练
        x = torch.randn(OBS_WIDTH)
        pred = challenger.forward(x)
        err = challenger.compute_prediction_error(pred, torch.randn(OBS_WIDTH))
        loss = challenger.local_update(err)
        assert isinstance(loss, float)


# ====== Complete challenge + superseded ======

class TestCompleteChallengeWithLibrary:
    """挑战完成后的算子库状态更新。"""

    def test_superseded_on_success(self):
        """挑战成功：旧算子标记为 SUPERSEDED。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        fic = torch.randn(PI_WIDTH)
        op_id = tracker.freeze(
            node, fic,
            frozen_error=0.01,
            operator_library=lib,
        )

        challenger = tracker.start_challenge(node, config)
        winner = tracker.complete_challenge(
            True, node,
            operator_library=lib,
            frozen_operator_id=op_id,
        )

        assert winner is not None
        entry = lib.get_entry(op_id)
        assert entry.status == OperatorStatus.SUPERSEDED

    def test_no_superseded_on_failure(self):
        """挑战失败：算子保持 ACTIVE。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        fic = torch.randn(PI_WIDTH)
        op_id = tracker.freeze(
            node, fic,
            frozen_error=0.01,
            operator_library=lib,
        )

        challenger = tracker.start_challenge(node, config)
        result = tracker.complete_challenge(
            False, node,
            operator_library=lib,
            frozen_operator_id=op_id,
        )

        assert result is None
        entry = lib.get_entry(op_id)
        assert entry.status == OperatorStatus.ACTIVE

    def test_complete_without_library(self):
        """complete_challenge 不传库参数保持原有行为。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(PI_WIDTH))

        challenger = tracker.start_challenge(node, config)
        winner = tracker.complete_challenge(True, node)

        assert winner is not None
        assert tracker.state == NodeState.ACTIVE

    def test_state_reset_after_successful_challenge(self):
        """挑战成功后状态正确重置。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        tracker.freeze(node, torch.randn(PI_WIDTH), frozen_error=0.01)
        challenger = tracker.start_challenge(node, config)
        winner = tracker.complete_challenge(True, node)

        assert tracker.state == NodeState.ACTIVE
        assert tracker.challenger is None
        assert tracker.challenger_source is None
        assert tracker.frozen_snapshot_error is None


# ====== 回归兼容测试 ======

class TestRegressionCompatibility:
    """确保旧有行为不受影响。"""

    def test_freeze_backward_compat(self):
        """freeze() 不带新参数保持旧行为。"""
        config = make_config()
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        pi_snapshot = torch.randn(PI_WIDTH)

        tracker.freeze(node, pi_snapshot)
        assert tracker.state == NodeState.FROZEN
        assert tracker.feature_identity_code is not None
        # 参数已冻结
        for param in node.encoder.parameters():
            assert param.requires_grad is False

    def test_start_challenge_backward_compat(self):
        """start_challenge() 不带新参数保持旧行为。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(PI_WIDTH))

        challenger = tracker.start_challenge(node, config)
        assert challenger is not None
        assert tracker.state == NodeState.CHALLENGED
        assert tracker.challenger_source == "clone_mutate"

    def test_complete_challenge_backward_compat(self):
        """complete_challenge() 不带新参数保持旧行为。"""
        config = make_config(freeze_permanent=False)
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        tracker.freeze(node, torch.randn(PI_WIDTH))
        challenger = tracker.start_challenge(node, config)

        # 成功
        winner = tracker.complete_challenge(True, node)
        assert winner is not None
        assert tracker.state == NodeState.ACTIVE

    def test_full_freeze_challenge_cycle(self):
        """完整冻结→挑战→胜出循环（不用库）。"""
        config = make_config(
            freeze_permanent=False,
            freeze_patience=5,
            challenge_patience=5,
            challenge_win_patience=5,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        # 模拟冻结
        for _ in range(5):
            tracker.record_step(0.001)
        assert tracker.should_freeze()

        tracker.freeze(node, torch.randn(PI_WIDTH))
        assert tracker.state == NodeState.FROZEN

        # 模拟挑战触发
        for _ in range(5):
            tracker.record_step(0.5)
        assert tracker.should_challenge()

        challenger = tracker.start_challenge(node, config)
        assert tracker.state == NodeState.CHALLENGED

        # 模拟挑战者胜出
        for _ in range(5):
            tracker.record_challenge_step(0.5, 0.1)
        assert tracker.challenger_wins()

        winner = tracker.complete_challenge(True, node)
        assert winner is not None
        assert tracker.state == NodeState.ACTIVE


# ====== GoL 训练集成测试 ======

class TestGoLIntegration:
    """使用 GoL 数据的真实训练集成测试。"""

    def test_train_freeze_register(self):
        """训练→冻结→入库完整链条。"""
        config = make_config(
            freeze_error_threshold=0.2,
            freeze_patience=10,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()
        fm = FMTracker(window_size=50)

        data_gen = GameOfLifeGenerator(
            height=GRID_H, width=GRID_W, rule="B3/S23"
        )
        data_gen.reset(seed=42)

        # 训练直到可以冻结
        frozen = False
        for step in range(500):
            frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            data_gen.step()
            target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            pred = node.forward(frame)
            err = node.compute_prediction_error(pred, target)
            error_val = node.local_update(err)
            fm.record_step(error_val, node.param_count, node.activation_count)
            tracker.record_step(error_val)

            if tracker.should_freeze():
                pi = node.encode(frame)
                op_id = tracker.freeze(
                    node, pi,
                    frozen_error=error_val,
                    operator_library=lib,
                    fm_value=sum(fm.fm_history),
                    environment_tag="B3/S23",
                )
                frozen = True
                break

        assert frozen, f"500 步内未冻结，最终误差: {error_val:.6f}"
        assert len(lib) == 1
        assert lib.get_entry(op_id).environment_tag == "B3/S23"

    def test_environment_switch_challenge(self):
        """环境切换触发挑战，验证来源选择。"""
        config = make_config(
            freeze_permanent=False,
            freeze_patience=10,
            challenge_patience=5,
            challenge_relative_multiplier=2.0,  # 自适应：frozen_error*2
            challenge_dramatic_multiplier=3.0,
            library_similarity_threshold=0.0,
        )
        node = SEIANode(config)
        tracker = FreezingTracker(config)
        lib = OperatorLibrary()

        data_gen = GameOfLifeGenerator(
            height=GRID_H, width=GRID_W, rule="B3/S23"
        )
        data_gen.reset(seed=42)

        # Phase A: 训练→冻结→入库
        op_id = None
        for step in range(500):
            frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            data_gen.step()
            target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            pred = node.forward(frame)
            err = node.compute_prediction_error(pred, target)
            error_val = node.local_update(err)
            tracker.record_step(error_val)

            if tracker.should_freeze():
                pi = node.encode(frame)
                op_id = tracker.freeze(
                    node, pi,
                    frozen_error=error_val,
                    operator_library=lib,
                    environment_tag="B3/S23",
                )
                break

        assert op_id is not None, "Phase A: 未冻结"

        # Phase B: 切换规则 + 重置数据，确保误差跳升
        # GoL 稳态对规则变化不敏感（PROGRESS.md），需重置数据驱动漂移
        data_gen.set_rule("B36/S23")
        data_gen.reset(seed=99)

        challenged = False
        for step in range(200):
            frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            data_gen.step()
            target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            # 冻结节点仍推理
            with torch.no_grad():
                pred = node.forward(frame)
            err = node.compute_prediction_error(pred, target)
            error_val = err.item()
            tracker.record_step(error_val)

            if tracker.should_challenge():
                challenger = tracker.start_challenge(
                    node, config,
                    current_error=error_val,
                    operator_library=lib,
                )
                challenged = True
                # 来源应该有记录
                assert tracker.challenger_source is not None
                break

        assert challenged, "Phase B: 200 步内未触发挑战"
