"""
Step 8 集成测试：热身训练 + 冻结 + 纵向生长。

最小端到端链路验证，合成数据 + 固定种子。
详见 spec §15.3 Phase 3 Step 8。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.warmup import InputSnapshotBuffer, node_warmup
from src.vertical import VerticalChain
from src.bifurcation import BifurcationTrigger


PI_WIDTH = 8
OBS_WIDTH = 32


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=OBS_WIDTH,
        learning_rate=1e-2,
        warmup_enabled=True,
        warmup_buffer_size=50,
        warmup_max_steps=300,
        warmup_mask_ratio=0.3,
        warmup_convergence_window=20,
        warmup_convergence_threshold=1e-3,
        vertical_split_alpha=0.01,
        vertical_split_patience=10,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_stable_data(n: int, width: int, seed: int = 42) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """生成稳定的帧对数据（next ≈ current + 小偏移）。"""
    torch.manual_seed(seed)
    pairs = []
    for _ in range(n):
        c = torch.randn(width) * 0.3
        n_frame = c + torch.randn(width) * 0.01
        pairs.append((c, n_frame))
    return pairs


class TestWarmupReducesError:
    """热身训练后节点误差应下降。"""

    def test_warmup_error_drops(self):
        """热身前后误差对比。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        data = make_stable_data(50, OBS_WIDTH)

        # 热身前误差
        with torch.no_grad():
            pre_errors = []
            for c, n in data[:10]:
                pred = node.forward(c)
                err = ((pred - n) ** 2).mean().item()
                pre_errors.append(err)
        pre_mean = sum(pre_errors) / len(pre_errors)

        # 热身
        losses, frozen = node_warmup(node, data, config)
        assert len(losses) > 0

        # 热身后误差
        with torch.no_grad():
            post_errors = []
            for c, n in data[:10]:
                pred = node.forward(c)
                err = ((pred - n) ** 2).mean().item()
                post_errors.append(err)
        post_mean = sum(post_errors) / len(post_errors)

        assert post_mean < pre_mean, \
            f"热身后误差 ({post_mean:.6f}) 应低于热身前 ({pre_mean:.6f})"


class TestWarmupAndFreeze:
    """热身 → 收敛 → 冻结链路验证。"""

    def test_warmup_converges_and_freezes(self):
        """简单数据上热身应收敛并冻结。"""
        torch.manual_seed(42)
        config = make_config(
            warmup_convergence_threshold=0.01,  # 宽松阈值
        )
        node = SEIANode(config)
        # 极简数据：next ≈ current
        data = make_stable_data(50, OBS_WIDTH)

        losses, frozen = node_warmup(node, data, config)
        assert frozen, "稳定数据上应收敛并冻结"

        # 冻结后参数不可训练
        for p in node.encoder.parameters():
            assert not p.requires_grad
        for p in node.decoder.parameters():
            assert not p.requires_grad

        # 冻结节点仍能产生预测
        with torch.no_grad():
            pred = node.forward(data[0][0])
            assert pred.shape == (OBS_WIDTH,)


class TestWarmupAndVerticalGrowth:
    """热身 + 纵向生长端到端链路。"""

    def test_warmup_then_vertical_split(self):
        """热身后的母体可以纵向分裂并产生子代。"""
        torch.manual_seed(42)
        config = make_config()
        mother = SEIANode(config)
        data = make_stable_data(50, OBS_WIDTH)

        # 母体热身
        node_warmup(mother, data, config)

        # 创建纵向链
        chain = VerticalChain(mother, config)
        assert chain.depth == 1

        # 添加子代
        child = chain.add_child()
        assert chain.depth == 2
        assert child.config.observation_frame_width == PI_WIDTH

        # 子代在 PI 空间前向传播正常
        with torch.no_grad():
            z = mother.encode(data[0][0])
            child_pred = child.forward(z)
            assert child_pred.shape == (PI_WIDTH,)

    def test_chain_forward_after_warmup(self):
        """热身后链式前向传播产生有效预测。"""
        torch.manual_seed(42)
        config = make_config()
        mother = SEIANode(config)
        data = make_stable_data(50, OBS_WIDTH)

        # 母体热身（不冻结，设严阈值）
        node_warmup(mother, data, config)

        chain = VerticalChain(mother, config)
        chain.add_child()

        # 链式前向
        pred, z_eff, v_errors = chain.forward_chain(data[0][0])
        assert pred.shape == (OBS_WIDTH,)
        assert z_eff.shape == (PI_WIDTH,)
        assert len(v_errors) == 1


class TestConvergenceDetection:
    """收敛检测在稳定数据上应触发。"""

    def test_stable_data_converges(self):
        """极度稳定的数据上收敛检测应在 max_steps 前触发。"""
        torch.manual_seed(42)
        config = make_config(
            warmup_max_steps=500,
            warmup_convergence_threshold=0.01,
        )
        node = SEIANode(config)
        # 近乎恒等映射
        data = [(torch.ones(OBS_WIDTH) * 0.5, torch.ones(OBS_WIDTH) * 0.5 + 0.001)
                for _ in range(30)]

        losses, frozen = node_warmup(node, data, config)
        assert frozen, "近恒等数据应触发收敛"
        assert len(losses) < 500, f"收敛应早于 max_steps，实际 {len(losses)} 步"
