"""测试元学习 — spec §7"""
import torch
import pytest
from src.meta import MetaLearner, MetaSignals


class TestMetaLearner:
    def test_creation(self):
        ml = MetaLearner(signal_dim=10)
        assert ml is not None

    def test_produces_adjustment(self):
        ml = MetaLearner(signal_dim=10)
        signals = MetaSignals(
            eps_mean=0.5, eps_trend=-0.01, eps_variance=0.1,
            convergence_steps=5, mu_change_rate=0.1,
            fm_current=0.1, fm_trend=0.01, energy=500,
            peer_fm_rank=1, peer_count=3,
        )
        adj = ml.suggest(signals)
        assert "lr" in adj
        assert "inference_alpha" in adj

    def test_adjustment_bounded(self):
        """单次调整不超过当前值 20% — spec §7.6"""
        ml = MetaLearner(signal_dim=10)
        signals = MetaSignals(
            eps_mean=10.0, eps_trend=-1.0, eps_variance=5.0,
            convergence_steps=5, mu_change_rate=0.5,
            fm_current=-1.0, fm_trend=-0.5, energy=500,
            peer_fm_rank=5, peer_count=5,
        )
        adj = ml.suggest(signals)
        for key, multiplier in adj.items():
            assert 0.8 <= multiplier <= 1.2, f"{key} adjustment {multiplier} out of bounds"

    def test_learn_updates_weights(self):
        """learn() 应更新元学习权重 — spec §7.4"""
        ml = MetaLearner(signal_dim=10)
        signals = MetaSignals(
            eps_mean=0.5, eps_trend=-0.01, eps_variance=0.1,
            convergence_steps=5, mu_change_rate=0.1,
            fm_current=0.1, fm_trend=0.01, energy=500,
            peer_fm_rank=1, peer_count=3,
        )
        w_before = ml.W.weight.data.clone()
        ml.learn(delta_actual=0.5, delta_predicted=0.1, signals=signals)
        assert not torch.allclose(w_before, ml.W.weight.data), "learn() 应修改权重"
