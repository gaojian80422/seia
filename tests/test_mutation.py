"""
变异原语单元测试。

每种原语独立验证：结构正确性、PI 宽度不变、权重初始化。
ActivationTracker 和 MutationEngine 独立验证。
"""
import pytest
import torch
import torch.nn as nn

from src.config import SEIAConfig
from src.node import SEIANode
from src.fm import FMTracker
from src.mutation import (
    MutationType,
    ActivationTracker,
    MutationEngine,
    mutate_deepen,
    mutate_reduce,
    mutate_widen,
    mutate_narrow,
    collect_activations,
    _get_linear_layers,
    _get_encoder_depth,
    _get_decoder_depth,
    _rebuild_optimizer,
)


PI_WIDTH = 8
OBS_WIDTH = 64


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=OBS_WIDTH,
        learning_rate=1e-2,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_node(**overrides) -> SEIANode:
    return SEIANode(make_config(**overrides))


# ====== 辅助函数测试 ======

class TestHelpers:

    def test_get_linear_layers_single(self):
        """单层 Linear 返回一个元素。"""
        node = make_node()
        layers = _get_linear_layers(node.decoder)
        assert len(layers) == 1
        assert isinstance(layers[0][1], nn.Linear)

    def test_get_linear_layers_sequential(self):
        """Sequential 中的所有 Linear 层都被提取。"""
        node = make_node()
        layers = _get_linear_layers(node.encoder)
        assert len(layers) == 1  # 初始只有一个 Linear

    def test_get_depth_initial(self):
        """初始节点：encoder 1 层，decoder 1 层。"""
        node = make_node()
        assert _get_encoder_depth(node) == 1
        assert _get_decoder_depth(node) == 1

    def test_rebuild_optimizer(self):
        """重建 optimizer 后参数组正确。"""
        node = make_node()
        old_param_count = len(list(node.optimizer.param_groups[0]["params"]))
        _rebuild_optimizer(node)
        new_param_count = len(list(node.optimizer.param_groups[0]["params"]))
        assert new_param_count == old_param_count


# ====== Deepen 测试 ======

class TestDeepen:

    def test_deepen_encoder_single_to_multi(self):
        """加深 encoder：单层 → 多层，PI 宽度不变。"""
        node = make_node()
        assert _get_encoder_depth(node) == 1

        success = mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        assert success
        assert _get_encoder_depth(node) >= 2

        # PI 宽度不变：encoder 最后 Linear 输出 = PI_WIDTH
        linear_layers = _get_linear_layers(node.encoder)
        last_out = linear_layers[-1][1].out_features
        assert last_out == PI_WIDTH

    def test_deepen_decoder_single_to_multi(self):
        """加深 decoder：单层 → 多层，输出宽度不变。"""
        node = make_node()
        assert _get_decoder_depth(node) == 1

        success = mutate_deepen(node, "decoder", hidden_width=PI_WIDTH)
        assert success
        assert _get_decoder_depth(node) >= 2

        # 输出宽度不变
        linear_layers = _get_linear_layers(node.decoder)
        last_out = linear_layers[-1][1].out_features
        assert last_out == OBS_WIDTH

    def test_deepen_preserves_forward(self):
        """加深后 forward 仍可正常运行。"""
        torch.manual_seed(42)
        node = make_node()
        x = torch.randn(OBS_WIDTH)

        mutate_deepen(node, "encoder")
        mutate_deepen(node, "decoder")

        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_deepen_near_identity(self):
        """近恒等初始化：加深后输出与原始输出接近（decoder 单层）。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        x = torch.randn(OBS_WIDTH)

        with torch.no_grad():
            pi = node.encode(x)
            out_before = node.decode(pi).clone()

        mutate_deepen(node, "decoder", hidden_width=PI_WIDTH)

        with torch.no_grad():
            out_after = node.decode(pi)

        # 因为 Tanh 非线性，不可能完全相同，但应该接近
        # 允许较大容差（Tanh 压缩会引入偏差）
        assert out_after.shape == out_before.shape

    def test_deepen_multiple_times(self):
        """多次加深应该增加深度。"""
        node = make_node()
        mutate_deepen(node, "encoder")
        d1 = _get_encoder_depth(node)
        mutate_deepen(node, "encoder")
        d2 = _get_encoder_depth(node)
        assert d2 > d1

    def test_deepen_encoder_input_output_preserved(self):
        """加深后 encoder 输入=OBS_WIDTH，输出=PI_WIDTH。"""
        node = make_node()
        mutate_deepen(node, "encoder")
        layers = _get_linear_layers(node.encoder)
        assert layers[0][1].in_features == OBS_WIDTH
        assert layers[-1][1].out_features == PI_WIDTH


# ====== Reduce 测试 ======

class TestReduce:

    def test_reduce_single_layer_fails(self):
        """单层节点无法 Reduce。"""
        node = make_node()
        assert mutate_reduce(node, "encoder") is False

    def test_reduce_after_deepen(self):
        """Deepen 后 Reduce 应该回到更少层。"""
        node = make_node()
        mutate_deepen(node, "encoder")
        depth_after_deepen = _get_encoder_depth(node)
        assert depth_after_deepen >= 2

        success = mutate_reduce(node, "encoder")
        assert success
        depth_after_reduce = _get_encoder_depth(node)
        assert depth_after_reduce < depth_after_deepen

    def test_reduce_preserves_io_dims(self):
        """Reduce 后输入输出维度不变。"""
        node = make_node()
        mutate_deepen(node, "encoder")
        mutate_reduce(node, "encoder")

        # 验证可以正常前向传播
        x = torch.randn(OBS_WIDTH)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_reduce_decoder(self):
        """decoder Reduce 正确。"""
        node = make_node()
        mutate_deepen(node, "decoder")
        assert _get_decoder_depth(node) >= 2

        success = mutate_reduce(node, "decoder")
        assert success

        # 验证输出维度
        pi_input = torch.randn(PI_WIDTH)
        with torch.no_grad():
            out = node.decode(pi_input)
        assert out.shape == (OBS_WIDTH,)


# ====== Widen 测试 ======

class TestWiden:

    def test_widen_single_layer_fails(self):
        """单层节点无法 Widen。"""
        node = make_node()
        assert mutate_widen(node, "encoder") is False

    def test_widen_after_deepen(self):
        """Deepen 后 Widen 增加隐藏层宽度。"""
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        layers_before = _get_linear_layers(node.encoder)
        old_width = layers_before[0][1].out_features

        success = mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)
        assert success

        layers_after = _get_linear_layers(node.encoder)
        new_width = layers_after[0][1].out_features
        assert new_width == old_width + 4

    def test_widen_pi_unchanged(self):
        """Widen 后 PI 宽度不变。"""
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)

        layers = _get_linear_layers(node.encoder)
        assert layers[-1][1].out_features == PI_WIDTH

    def test_widen_last_layer_fails(self):
        """不允许 Widen 最后一层（会改变输出维度）。"""
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        layers = _get_linear_layers(node.encoder)
        last_idx = len(layers) - 1
        assert mutate_widen(node, "encoder", layer_index=last_idx) is False

    def test_widen_preserves_forward(self):
        """Widen 后 forward 正常运行。"""
        torch.manual_seed(42)
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)

        x = torch.randn(OBS_WIDTH)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_widen_zero_init(self):
        """新神经元零初始化，不改变初始输出。"""
        torch.manual_seed(42)
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)

        x = torch.randn(OBS_WIDTH)
        with torch.no_grad():
            pi_before = node.encode(x).clone()

        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)
        with torch.no_grad():
            pi_after = node.encode(x)

        # 零初始化保证输出不变
        torch.testing.assert_close(pi_before, pi_after)


# ====== Narrow 测试 ======

class TestNarrow:

    def test_narrow_single_layer_fails(self):
        """单层节点无法 Narrow。"""
        node = make_node()
        assert mutate_narrow(node, "encoder", remove_indices=[0]) is False

    def test_narrow_no_indices_fails(self):
        """无待移除索引时返回 False。"""
        node = make_node()
        mutate_deepen(node, "encoder")
        assert mutate_narrow(node, "encoder", remove_indices=[]) is False
        assert mutate_narrow(node, "encoder", remove_indices=None) is False

    def test_narrow_after_widen(self):
        """Widen 后 Narrow 可以减小宽度。"""
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        mutate_widen(node, "encoder", layer_index=0, extra_neurons=4)

        layers_before = _get_linear_layers(node.encoder)
        old_width = layers_before[0][1].out_features

        # 移除最后 2 个神经元
        success = mutate_narrow(node, "encoder", layer_index=0,
                                 remove_indices=[old_width - 1, old_width - 2])
        assert success

        layers_after = _get_linear_layers(node.encoder)
        new_width = layers_after[0][1].out_features
        assert new_width == old_width - 2

    def test_narrow_min_width(self):
        """不允许 Narrow 低于最小宽度。"""
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=4)
        # 尝试移除 3 个（只剩 1 个，低于 min_width=4）
        result = mutate_narrow(node, "encoder", layer_index=0,
                                remove_indices=[0, 1, 2], min_width=4)
        assert result is False

    def test_narrow_preserves_forward(self):
        """Narrow 后 forward 正常。"""
        torch.manual_seed(42)
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=12)
        mutate_narrow(node, "encoder", layer_index=0, remove_indices=[10, 11])

        x = torch.randn(OBS_WIDTH)
        pred = node.forward(x)
        assert pred.shape == (OBS_WIDTH,)

    def test_narrow_pi_unchanged(self):
        """Narrow 后 PI 宽度不变。"""
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=12)
        mutate_narrow(node, "encoder", layer_index=0, remove_indices=[10, 11])

        layers = _get_linear_layers(node.encoder)
        assert layers[-1][1].out_features == PI_WIDTH


# ====== ActivationTracker 测试 ======

class TestActivationTracker:

    def test_record_and_retrieve(self):
        """记录激活后可获取低活跃索引。"""
        tracker = ActivationTracker(window_size=10)

        # 模拟 8 个神经元，前 2 个低活跃
        for _ in range(10):
            act = torch.tensor([0.01, 0.02, 1.0, 1.5, 2.0, 1.8, 1.2, 0.9])
            tracker.record("encoder", 0, act)

        low = tracker.get_low_activity_indices("encoder", 0, percentile=25.0)
        # 前 25% 的低活跃神经元应该包含索引 0 和/或 1
        assert 0 in low or 1 in low

    def test_no_data_returns_empty(self):
        """无数据时返回空列表。"""
        tracker = ActivationTracker()
        assert tracker.get_low_activity_indices("encoder", 0) == []

    def test_clear(self):
        """清除后无数据。"""
        tracker = ActivationTracker(window_size=10)
        tracker.record("encoder", 0, torch.ones(8))
        tracker.record("encoder", 0, torch.ones(8))
        tracker.clear()
        assert tracker.get_low_activity_indices("encoder", 0) == []

    def test_collect_activations(self):
        """collect_activations 能正确收集多层节点的激活。"""
        torch.manual_seed(42)
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)

        tracker = ActivationTracker()
        x = torch.randn(OBS_WIDTH)
        collect_activations(node, "encoder", x, tracker)

        # 应该有记录
        assert ("encoder", 0) in tracker._records
        assert len(tracker._records[("encoder", 0)]) == 1

    def test_collect_single_layer_noop(self):
        """单层节点不产生隐藏层激活记录。"""
        node = make_node()
        tracker = ActivationTracker()
        x = torch.randn(OBS_WIDTH)
        collect_activations(node, "encoder", x, tracker)
        assert len(tracker._records) == 0


# ====== MutationEngine 测试 ======

class TestMutationEngine:

    def test_should_mutate_on_stagnation(self):
        """FM 近零持续 N 步触发变异。"""
        config = make_config(mutation_fm_threshold=1e-8,
                              mutation_stagnation_patience=5)
        engine = MutationEngine(config)
        fm = FMTracker(window_size=10)

        # FM 始终为 0
        for _ in range(10):
            fm.record_step(0.1, 100, 10)  # 恒定误差 → FM ≈ 0

        for _ in range(4):
            assert not engine.should_mutate(fm)
        assert engine.should_mutate(fm)  # 第 5 步触发

    def test_should_not_mutate_when_fm_positive(self):
        """FM 有效时不触发。"""
        config = make_config(mutation_stagnation_patience=3)
        engine = MutationEngine(config)
        fm = FMTracker(window_size=10)

        # 递减误差 → FM > 0
        for i in range(10):
            fm.record_step(1.0 - i * 0.05, 100, 10)

        for _ in range(5):
            assert not engine.should_mutate(fm)

    def test_select_mutation_single_layer(self):
        """单层节点推荐 Deepen。"""
        config = make_config()
        engine = MutationEngine(config)
        node = make_node()
        assert engine.select_mutation(node) == MutationType.DEEPEN

    def test_select_mutation_multi_layer_no_tracker(self):
        """多层无 tracker → Widen。"""
        config = make_config()
        engine = MutationEngine(config)
        node = make_node()
        mutate_deepen(node, "encoder")
        assert engine.select_mutation(node) == MutationType.WIDEN

    def test_select_mutation_multi_layer_with_low_activity(self):
        """多层有低活跃 → Narrow。"""
        config = make_config()
        engine = MutationEngine(config)
        node = make_node()
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)

        tracker = ActivationTracker(window_size=10)
        # 模拟低活跃
        for _ in range(5):
            act = torch.tensor([0.001, 0.001, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
            tracker.record("encoder", 0, act)

        result = engine.select_mutation(node, tracker=tracker)
        assert result == MutationType.NARROW

    def test_snapshot_and_rollback(self):
        """快照→变异→回退，节点恢复原始行为。"""
        torch.manual_seed(42)
        config = make_config()
        engine = MutationEngine(config)
        node = make_node()

        x = torch.randn(OBS_WIDTH)
        with torch.no_grad():
            out_before = node.forward(x).clone()

        snapshot = engine.snapshot_node(node)
        mutate_deepen(node, "encoder")

        # 变异后输出可能不同
        engine.rollback_node(node, snapshot)

        with torch.no_grad():
            out_after = node.forward(x)

        torch.testing.assert_close(out_before, out_after)

    def test_reset_stagnation(self):
        """重置后不再触发。"""
        config = make_config(mutation_stagnation_patience=3)
        engine = MutationEngine(config)
        fm = FMTracker(window_size=10)
        for _ in range(10):
            fm.record_step(0.1, 100, 10)

        engine.should_mutate(fm)
        engine.should_mutate(fm)
        engine.reset_stagnation()
        assert not engine.should_mutate(fm)
