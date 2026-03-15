"""测试 Link 双向预测通道 — spec §9"""
import torch
import pytest
from src.link import Link, LinkGenome


class TestLinkCreation:
    def test_default_link(self):
        link = Link(LinkGenome(bandwidth=8))
        assert link.genome.bandwidth == 8
        assert link.genome.coupling == 0.01
        assert link.fm_balance == 0.0


class TestExchange:
    def test_symmetric_exchange(self):
        """双向预测误差交换 — spec §9.2"""
        link = Link(LinkGenome(bandwidth=8, coupling=0.1))
        mu_a = torch.randn(32)
        mu_b = torch.randn(32)
        mu_a_new, mu_b_new = link.exchange(mu_a, mu_b)
        # 公开维度应变化
        assert not torch.allclose(mu_a_new[:8], mu_a[:8])
        # 私有维度不变
        assert torch.allclose(mu_a_new[8:], mu_a[8:])

    def test_exchange_only_modifies_public(self):
        """融合仅修改公开维度 — spec §9.2 Step 4"""
        link = Link(LinkGenome(bandwidth=4, coupling=0.5))
        mu_a = torch.randn(16)
        mu_b = torch.randn(16)
        mu_a_new, _ = link.exchange(mu_a, mu_b)
        assert torch.allclose(mu_a_new[4:], mu_a[4:])

    def test_exchange_dimensions(self):
        """Link bandwidth 决定交换维度"""
        link = Link(LinkGenome(bandwidth=4))
        mu_a = torch.randn(8)
        mu_b = torch.randn(8)
        mu_a_new, mu_b_new = link.exchange(mu_a, mu_b)
        assert mu_a_new.shape == (8,)
        assert mu_b_new.shape == (8,)


class TestLinkLearning:
    def test_link_learns(self):
        """Link 权重应可学习"""
        link = Link(LinkGenome(bandwidth=8, coupling=0.1))
        mu_a = torch.randn(32)
        mu_b = torch.randn(32)
        w_before = link.W_ab.weight.data.clone()
        link.exchange_and_learn(mu_a, mu_b, lr=0.01)
        assert not torch.allclose(w_before, link.W_ab.weight.data)
