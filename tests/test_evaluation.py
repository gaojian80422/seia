"""测试 FM + SI + AP 三维评价 — spec §6"""
import torch
import pytest
from collections import deque
from src.evaluation import compute_fm, compute_energy


class TestFM:
    def test_positive_fm_when_error_decreasing(self):
        """误差下降时 FM > 0 — spec §6.1"""
        history = deque([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        fm = compute_fm(history, param_count=100, inference_steps=5)
        assert fm > 0

    def test_negative_fm_when_error_increasing(self):
        history = deque([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        fm = compute_fm(history, param_count=100, inference_steps=5)
        assert fm < 0

    def test_zero_fm_when_constant(self):
        history = deque([0.5] * 8)
        fm = compute_fm(history, param_count=100, inference_steps=5)
        assert abs(fm) < 1e-6

    def test_fm_penalizes_high_energy(self):
        """更多参数/推理步数 → 更高能量 → 更低 FM — spec §6.1"""
        history = deque([1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3])
        fm_small = compute_fm(history, param_count=100, inference_steps=5)
        fm_large = compute_fm(history, param_count=1000, inference_steps=10)
        assert fm_small > fm_large


class TestEnergy:
    def test_energy_formula(self):
        """Energy = param_count × inference_steps — spec §6.1"""
        e = compute_energy(param_count=100, inference_steps=5)
        assert e == 500
