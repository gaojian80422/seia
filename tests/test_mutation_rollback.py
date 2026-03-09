"""
变异 rollback 验证测试（技术债务 #15）。

直接验证 snapshot/rollback 组件，并在 PI 瓶颈场景下验证
Deepen 后 FM ≤ 0（即回退路径应被触发的场景）。

场景：MNIST 794→8→794 极端压缩（PI 瓶颈）。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.fm import FMTracker
from src.mutation import MutationEngine, mutate_deepen


def _make_pi_bottleneck_node(pi_width: int = 8) -> tuple[SEIAConfig, SEIANode]:
    """创建 PI 瓶颈节点（794→8→794，模拟 MNIST）。"""
    config = SEIAConfig(
        prediction_interface_width=pi_width,
        observation_frame_width=794,
        learning_rate=1e-3,
    )
    node = SEIANode(config)
    return config, node


def _train_node(node: SEIANode, steps: int = 100) -> None:
    """对节点做简单训练（随机数据，让参数偏离初始值）。"""
    for _ in range(steps):
        obs = torch.randn(node.config.observation_frame_width)
        pred = node.forward(obs)
        target = torch.randn(node.config.observation_frame_width)
        err = node.compute_prediction_error(pred, target)
        node.local_update(err)


class TestRollbackOutputIdentity:
    """snapshot → mutate → rollback → 输出完全一致。"""

    def test_rollback_output_identity(self):
        """rollback 后节点输出与 snapshot 前完全一致。"""
        config, node = _make_pi_bottleneck_node()
        _train_node(node, steps=50)

        engine = MutationEngine(config)
        obs = torch.randn(config.observation_frame_width)

        # snapshot
        with torch.no_grad():
            output_before = node.forward(obs).clone()
        snapshot = engine.snapshot_node(node)

        # mutate
        mutate_deepen(node, side="decoder")
        with torch.no_grad():
            output_mutated = node.forward(obs).clone()
        # 变异后输出可能不同（近恒等不完美时）
        # 不做断言，只确认 rollback 恢复

        # rollback
        engine.rollback_node(node, snapshot)
        with torch.no_grad():
            output_after = node.forward(obs).clone()

        assert torch.allclose(output_before, output_after, atol=1e-6), \
            f"rollback 后输出不一致，max diff={( output_before - output_after).abs().max()}"


class TestRollbackParamIdentity:
    """snapshot → mutate → rollback → 参数完全恢复。"""

    def test_rollback_param_identity(self):
        """rollback 后所有参数值与 snapshot 前完全一致。"""
        config, node = _make_pi_bottleneck_node()
        _train_node(node, steps=50)

        engine = MutationEngine(config)

        # 记录 snapshot 前的参数
        params_before = {}
        for name, param in list(node.encoder.named_parameters()) + \
                           list(node.decoder.named_parameters()):
            params_before[name] = param.data.clone()

        snapshot = engine.snapshot_node(node)

        # mutate（改变结构）
        mutate_deepen(node, side="encoder")

        # rollback
        engine.rollback_node(node, snapshot)

        # 验证每个参数都恢复
        params_after = {}
        for name, param in list(node.encoder.named_parameters()) + \
                           list(node.decoder.named_parameters()):
            params_after[name] = param.data.clone()

        assert set(params_before.keys()) == set(params_after.keys()), \
            "参数名集合不一致"
        for name in params_before:
            assert torch.equal(params_before[name], params_after[name]), \
                f"参数 {name} 未完全恢复"


class TestDeepenPIBottleneckFM:
    """PI 瓶颈场景下 Deepen 后 FM 验证。

    794→8→794 节点训练后 Deepen decoder 侧，
    由于 PI 瓶颈（8 维），decoder 加深不应带来 FM 改善。
    """

    def test_deepen_decoder_pi_bottleneck_fm_nonpositive(self):
        """Deepen decoder 侧：PI 瓶颈下 FM 总和 ≤ 0。"""
        config, node = _make_pi_bottleneck_node()
        _train_node(node, steps=200)

        # Deepen decoder
        mutate_deepen(node, side="decoder")

        # 训练 50 步收集 FM
        fm_tracker = FMTracker(window_size=50)
        for _ in range(50):
            obs = torch.randn(config.observation_frame_width)
            pred = node.forward(obs)
            target = torch.randn(config.observation_frame_width)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            fm_tracker.record_step(
                err.item(), node.param_count, node.activation_count
            )

        total_fm = sum(fm_tracker.fm_history)
        # PI 瓶颈下加深 decoder 不应改善（FM ≤ 0 或极小正值）
        # 使用宽松阈值：允许微小正值（随机噪声）
        assert total_fm <= 1e-6, \
            f"PI 瓶颈下 Deepen decoder FM 意外为正: {total_fm}"

    def test_deepen_encoder_pi_bottleneck(self):
        """Deepen encoder 侧：PI 瓶颈下 FM 同样不应明显改善。"""
        config, node = _make_pi_bottleneck_node()
        _train_node(node, steps=200)

        # Deepen encoder
        mutate_deepen(node, side="encoder")

        # 训练 50 步收集 FM
        fm_tracker = FMTracker(window_size=50)
        for _ in range(50):
            obs = torch.randn(config.observation_frame_width)
            pred = node.forward(obs)
            target = torch.randn(config.observation_frame_width)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            fm_tracker.record_step(
                err.item(), node.param_count, node.activation_count
            )

        total_fm = sum(fm_tracker.fm_history)
        # 同理：PI 瓶颈限制了信息量，加深 encoder 无法突破
        assert total_fm <= 1e-6, \
            f"PI 瓶颈下 Deepen encoder FM 意外为正: {total_fm}"
