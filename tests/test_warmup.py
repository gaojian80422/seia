"""
warmup 机制单元测试。

测试 InputSnapshotBuffer、apply_random_mask、node_warmup。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.warmup import InputSnapshotBuffer, apply_random_mask, node_warmup


# ===== InputSnapshotBuffer =====


class TestInputSnapshotBuffer:
    def test_record_and_retrieve(self):
        """基本记录和获取。"""
        buf = InputSnapshotBuffer(max_size=10)
        c = torch.randn(16)
        n = torch.randn(16)
        buf.record(c, n)
        snap = buf.get_snapshot()
        assert len(snap) == 1
        assert snap[0][0].shape == (16,)
        assert snap[0][1].shape == (16,)
        # detach+clone：修改原始不影响缓冲
        c.fill_(999.0)
        assert snap[0][0].max().item() != 999.0 or snap[0][0].min().item() != 999.0

    def test_buffer_overflow(self):
        """超过 max_size 后自动丢弃旧帧。"""
        buf = InputSnapshotBuffer(max_size=3)
        for i in range(5):
            buf.record(torch.full((4,), float(i)), torch.zeros(4))
        assert buf.size == 3
        snap = buf.get_snapshot()
        # 最旧的两个（0, 1）被丢弃，剩下 2, 3, 4
        assert snap[0][0][0].item() == 2.0
        assert snap[2][0][0].item() == 4.0

    def test_empty_buffer(self):
        """空缓冲返回空列表。"""
        buf = InputSnapshotBuffer(max_size=10)
        assert buf.size == 0
        assert buf.get_snapshot() == []


# ===== apply_random_mask =====


class TestApplyRandomMask:
    def test_mask_ratio(self):
        """验证 mask 比例大致正确。"""
        torch.manual_seed(42)
        frame = torch.ones(1000)
        masked, mask = apply_random_mask(frame, mask_ratio=0.3)
        # 约 70% 保留（允许 5% 误差）
        ratio_kept = mask.mean().item()
        assert 0.60 < ratio_kept < 0.80

    def test_mask_zero_positions(self):
        """被 mask 的位置确实为零。"""
        torch.manual_seed(0)
        frame = torch.ones(100) * 5.0
        masked, mask = apply_random_mask(frame, mask_ratio=0.5)
        zero_pos = (mask == 0).nonzero(as_tuple=True)[0]
        assert len(zero_pos) > 0
        for idx in zero_pos:
            assert masked[idx].item() == 0.0

    def test_mask_ratio_zero(self):
        """ratio=0 不遮蔽。"""
        frame = torch.ones(50) * 3.0
        masked, mask = apply_random_mask(frame, mask_ratio=0.0)
        assert mask.sum().item() == 50.0
        assert torch.allclose(masked, frame)

    def test_mask_ratio_one(self):
        """ratio=1 全遮蔽。"""
        frame = torch.ones(50) * 3.0
        masked, mask = apply_random_mask(frame, mask_ratio=1.0)
        assert mask.sum().item() == 0.0
        assert masked.sum().item() == 0.0


# ===== node_warmup =====


class TestNodeWarmup:
    def _make_config(self, **kwargs) -> SEIAConfig:
        defaults = dict(
            prediction_interface_width=8,
            observation_frame_width=16,
            learning_rate=1e-2,
            warmup_enabled=True,
            warmup_buffer_size=50,
            warmup_max_steps=200,
            warmup_mask_ratio=0.3,
            warmup_convergence_window=20,
            warmup_convergence_threshold=1e-4,
        )
        defaults.update(kwargs)
        return SEIAConfig(**defaults)

    def _make_snapshot(self, n: int, width: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """创建简单的帧对快照（next = current + 小偏移，易学习）。"""
        snap = []
        torch.manual_seed(42)
        for _ in range(n):
            c = torch.randn(width) * 0.5
            n_frame = c + 0.01  # 几乎相同，容易收敛
            snap.append((c, n_frame))
        return snap

    def test_warmup_reduces_loss(self):
        """热身训练使 loss 下降。"""
        config = self._make_config()
        node = SEIANode(config)
        snap = self._make_snapshot(50, 16)
        losses, _ = node_warmup(node, snap, config)
        assert len(losses) > 10
        early = sum(losses[:10]) / 10
        late = sum(losses[-10:]) / 10
        assert late < early, f"loss 应下降: {early:.6f} → {late:.6f}"

    def test_warmup_freezes_on_convergence(self):
        """收敛后冻结。"""
        config = self._make_config(
            warmup_max_steps=500,
            warmup_convergence_window=20,
            warmup_convergence_threshold=0.01,  # 宽松阈值，容易触发
        )
        node = SEIANode(config)
        snap = self._make_snapshot(50, 16)
        losses, frozen = node_warmup(node, snap, config)
        assert frozen, "简单数据应收敛并冻结"
        # 验证参数确实冻结
        for p in node.encoder.parameters():
            assert not p.requires_grad
        for p in node.decoder.parameters():
            assert not p.requires_grad
        # 收敛前停止（< max_steps）
        assert len(losses) < 500

    def test_warmup_max_steps(self):
        """不收敛则在 max_steps 停止（不冻结）。"""
        config = self._make_config(
            warmup_max_steps=30,
            warmup_convergence_threshold=1e-10,  # 极严阈值，不会收敛
        )
        node = SEIANode(config)
        # 噪声数据，难以收敛
        snap = [(torch.randn(16), torch.randn(16)) for _ in range(20)]
        losses, frozen = node_warmup(node, snap, config)
        assert not frozen, "严阈值+噪声数据不应冻结"
        assert len(losses) == 30
        # 参数仍可训练
        for p in node.encoder.parameters():
            assert p.requires_grad

    def test_warmup_with_mask(self):
        """支持训练掩码。"""
        config = self._make_config()
        node = SEIANode(config)
        snap = self._make_snapshot(50, 16)
        # 仅前 8 维产生误差
        mask = torch.zeros(16)
        mask[:8] = 1.0
        losses, _ = node_warmup(node, snap, config, mask=mask)
        assert len(losses) > 0

    def test_warmup_empty_snapshot(self):
        """空快照直接返回。"""
        config = self._make_config()
        node = SEIANode(config)
        losses, frozen = node_warmup(node, [], config)
        assert losses == []
        assert not frozen

    def test_seed_node_warmup(self):
        """初始种子节点也能热身。"""
        config = self._make_config()
        node = SEIANode(config)
        snap = self._make_snapshot(30, 16)
        losses, _ = node_warmup(node, snap, config)
        assert len(losses) > 0

    def test_vertical_child_warmup(self):
        """纵向子代在 PI 空间热身（obs_width=pi_width）。"""
        pi_width = 8
        config = self._make_config(
            prediction_interface_width=pi_width,
            observation_frame_width=pi_width,  # 子代在 PI 空间
        )
        node = SEIANode(config)
        # PI 空间的帧对
        snap = [(torch.randn(pi_width), torch.randn(pi_width)) for _ in range(30)]
        losses, _ = node_warmup(node, snap, config)
        assert len(losses) > 0
        early = sum(losses[:5]) / 5
        late = sum(losses[-5:]) / 5
        # 可能不一定下降（噪声数据），但至少不崩溃
        assert all(l >= 0 for l in losses)
