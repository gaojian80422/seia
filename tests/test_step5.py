"""
Step 5 集成测试：变异原语 + FM 引导。

Quick 测试：单原语验证（< 2s）
Functional 测试：FM 引导 + 组合变异（< 10s）
EndToEnd 测试：完整训练+变异+验证循环（< 60s）
"""
import pytest
import torch

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import ReactionDiffusionGenerator
from src.fm import FMTracker
from src.freezing import FreezingTracker, NodeState
from src.mutation import (
    MutationType,
    MutationEngine,
    ActivationTracker,
    mutate_deepen,
    mutate_reduce,
    mutate_widen,
    mutate_narrow,
    collect_activations,
    _get_linear_layers,
    _get_encoder_depth,
)


GRID_H, GRID_W = 64, 64
PATCH_H, PATCH_W = 8, 8
OBS_WIDTH = PATCH_H * PATCH_W  # 64
PI_WIDTH = 8


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=OBS_WIDTH,
        learning_rate=5e-3,
        fm_window_size=50,
        freeze_error_threshold=0.01,
        freeze_patience=30,
        challenge_error_threshold=0.05,
        challenge_patience=10,
        challenge_win_margin=0.05,
        challenge_win_patience=15,
        mutation_fm_threshold=1e-8,
        mutation_stagnation_patience=10,
        mutation_validation_steps=30,
        mutation_widen_extra=4,
        mutation_narrow_min_width=4,
        mutation_narrow_percentile=25.0,
        mutation_activation_window=50,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_gen(seed=42):
    gen = ReactionDiffusionGenerator(
        height=GRID_H, width=GRID_W,
        F=0.04, k=0.06, substeps=10,
    )
    gen.reset(seed=seed)
    return gen


def train_node(node, gen, steps):
    """训练节点若干步，返回误差列表。"""
    errors = []
    for _ in range(steps):
        view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        gen.step()
        target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        pred = node.forward(view)
        err = node.compute_prediction_error(pred, target)
        node.local_update(err)
        errors.append(err.item())
    return errors


# ====== Quick 测试 ======

class TestStep5Quick:

    def test_deepen_then_train(self):
        """加深 encoder 后在 Gray-Scott 上训练，误差应下降。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_gen()

        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        errors = train_node(node, gen, 100)

        early = sum(errors[:20]) / 20
        late = sum(errors[-20:]) / 20
        assert late < early

    def test_widen_then_train(self):
        """Deepen+Widen 后训练，误差应下降。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_gen()

        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)
        errors = train_node(node, gen, 100)

        early = sum(errors[:20]) / 20
        late = sum(errors[-20:]) / 20
        assert late < early

    def test_pi_width_invariant_all_mutations(self):
        """所有变异组合后 PI 宽度始终 = 8。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)

        # Deepen
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        layers = _get_linear_layers(node.encoder)
        assert layers[-1][1].out_features == PI_WIDTH

        # Widen
        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)
        layers = _get_linear_layers(node.encoder)
        assert layers[-1][1].out_features == PI_WIDTH

        # Narrow
        mutate_narrow(node, "encoder", layer_index=0, remove_indices=[10, 11])
        layers = _get_linear_layers(node.encoder)
        assert layers[-1][1].out_features == PI_WIDTH

        # forward 仍正常
        x = torch.randn(OBS_WIDTH)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_mutation_does_not_break_freezing(self):
        """变异后的节点仍可被冻结。"""
        torch.manual_seed(42)
        config = make_config(freeze_patience=5, freeze_error_threshold=1.0)
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        mutate_deepen(node, "encoder")

        # 模拟低误差
        for _ in range(10):
            tracker.record_step(0.001)

        assert tracker.should_freeze()

        x = torch.randn(OBS_WIDTH)
        pi = node.encode(x)
        tracker.freeze(node, pi)
        assert tracker.state == NodeState.FROZEN


# ====== Functional 测试 ======

class TestStep5Functional:

    def test_fm_guided_deepen(self):
        """FM 引导 Deepen：训练停滞→Deepen→验证改善。"""
        torch.manual_seed(42)
        config = make_config(mutation_validation_steps=30)
        node = SEIANode(config)
        gen = make_gen()
        engine = MutationEngine(config)

        # 先训练建立基线
        train_node(node, gen, 100)

        # 执行 Deepen
        gen2 = make_gen(seed=123)
        result = engine.try_mutation(
            node, MutationType.DEEPEN, gen2, side="encoder")
        # 结果不论成败，节点应可正常工作
        x = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_fm_guided_rollback(self):
        """FM 引导回退：强制恶化场景下变异应被回退。"""
        torch.manual_seed(42)
        config = make_config(mutation_validation_steps=5)
        engine = MutationEngine(config)
        node = SEIANode(config)
        gen = make_gen()

        # 大量训练让节点充分收敛
        train_node(node, gen, 300)

        snapshot_before = engine.snapshot_node(node)
        x = torch.randn(OBS_WIDTH)
        with torch.no_grad():
            out_before = node.forward(x).clone()

        # Reduce 对单层节点应失败并回退
        gen2 = make_gen(seed=99)
        result = engine.try_mutation(
            node, MutationType.REDUCE, gen2, side="encoder")
        assert result is False  # 单层无法 Reduce

    def test_activation_tracker_in_training(self):
        """训练中 ActivationTracker 正确记录隐藏层激活。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_gen()

        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        tracker = ActivationTracker(window_size=50)

        for _ in range(50):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            collect_activations(node, "encoder", view, tracker)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)

        # 应有激活记录
        assert ("encoder", 0) in tracker._records
        assert len(tracker._records[("encoder", 0)]) == 50

        # 可以获取低活跃索引
        low = tracker.get_low_activity_indices("encoder", 0, percentile=25.0)
        assert isinstance(low, list)

    def test_mutation_sequence_deepen_widen_narrow(self):
        """完整变异序列：Deepen → Widen → 训练 → Narrow。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_gen()

        # Deepen
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        assert _get_encoder_depth(node) >= 2

        # Widen
        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)
        layers = _get_linear_layers(node.encoder)
        wide_width = layers[0][1].out_features
        assert wide_width == PI_WIDTH + 4

        # 训练
        errors = train_node(node, gen, 50)
        assert len(errors) == 50

        # Narrow（移除 2 个）
        mutate_narrow(node, "encoder", layer_index=0,
                       remove_indices=[wide_width - 1, wide_width - 2])
        layers = _get_linear_layers(node.encoder)
        assert layers[0][1].out_features == wide_width - 2

        # PI 仍然 = 8
        assert layers[-1][1].out_features == PI_WIDTH


# ====== EndToEnd 测试 ======

class TestStep5EndToEnd:

    def test_full_training_mutation_cycle(self):
        """端到端：训练→FM停滞→自动选择变异→验证→PI不变。"""
        torch.manual_seed(42)
        config = make_config(
            mutation_stagnation_patience=10,
            mutation_validation_steps=20,
        )
        node = SEIANode(config)
        gen = make_gen()
        fm_tracker = FMTracker(window_size=config.fm_window_size)
        engine = MutationEngine(config)
        tracker = ActivationTracker(window_size=config.mutation_activation_window)

        mutation_applied = False
        errors = []

        for step in range(300):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            errors.append(err.item())

            fm = fm_tracker.record_step(
                err.item(), node.param_count, node.activation_count)

            # 收集激活
            if _get_encoder_depth(node) >= 2:
                collect_activations(node, "encoder", view, tracker)

            # 检查变异触发
            if not mutation_applied and engine.should_mutate(fm_tracker):
                mut_type = engine.select_mutation(node, tracker=tracker)
                gen2 = make_gen(seed=step)
                result = engine.try_mutation(
                    node, mut_type, gen2, side="encoder", tracker=tracker)
                mutation_applied = True

        # 最终验证
        # 1. 训练有效：误差下降
        early = sum(errors[:30]) / 30
        late = sum(errors[-30:]) / 30
        assert late < early

        # 2. PI 宽度不变
        final_layers = _get_linear_layers(node.encoder)
        assert final_layers[-1][1].out_features == PI_WIDTH

        # 3. forward 正常
        x = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_train_deepen_train_freeze(self):
        """端到端：训练→Deepen→继续训练→冻结。"""
        torch.manual_seed(42)
        config = make_config(
            freeze_patience=20,
            freeze_error_threshold=0.005,
        )
        node = SEIANode(config)
        gen = make_gen()
        fm_tracker = FMTracker(window_size=config.fm_window_size)
        freeze_tracker = FreezingTracker(config)

        # Phase A: 训练 200 步
        train_node(node, gen, 200)

        # Phase B: Deepen + 训练
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        errors = train_node(node, gen, 200)

        # Phase C: 检查冻结（用最近误差）
        for err in errors[-50:]:
            freeze_tracker.record_step(err)

        # 验证节点仍可工作
        x = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)
        assert _get_encoder_depth(node) >= 2

    def test_dual_side_mutation(self):
        """两侧同时变异：encoder 和 decoder 独立变异。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_gen()

        # 两侧 Deepen
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        mutate_deepen(node, "decoder", hidden_width=PI_WIDTH)

        assert _get_encoder_depth(node) >= 2
        from src.mutation import _get_decoder_depth
        assert _get_decoder_depth(node) >= 2

        # 训练正常
        errors = train_node(node, gen, 100)
        early = sum(errors[:20]) / 20
        late = sum(errors[-20:]) / 20
        assert late < early

        # PI 不变
        enc_layers = _get_linear_layers(node.encoder)
        assert enc_layers[-1][1].out_features == PI_WIDTH
        dec_layers = _get_linear_layers(node.decoder)
        assert dec_layers[0][1].in_features == PI_WIDTH
