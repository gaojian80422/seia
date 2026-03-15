"""测试 FM + SI + AP 三维评价 — spec §6"""
import torch
import pytest
import copy
from collections import deque
from src.evaluation import compute_fm, compute_energy, compute_ap, compute_si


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


class TestAP:
    def test_ap_decreasing_errors(self):
        """误差下降序列 → AP > 0"""
        history = deque([10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0])
        assert compute_ap(history, window=10) > 0

    def test_ap_increasing_errors(self):
        """误差上升序列 → AP < 0"""
        history = deque([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        assert compute_ap(history, window=10) < 0

    def test_ap_short_history(self):
        """历史太短 → AP = 0"""
        assert compute_ap(deque([1.0]), window=10) == 0.0

    def test_ap_constant(self):
        """常数序列 → AP = 0"""
        history = deque([5.0] * 10)
        assert abs(compute_ap(history, window=10)) < 1e-6


class TestSI:
    def test_si_no_peers(self):
        """无 peer → coverage=0 → SI=0"""
        from src.cell import Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        cell = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
        cell.mu_change_history.extend([0.1] * 20)
        assert compute_si(cell, [cell]) == 0.0

    def test_si_full_overlap(self):
        """完全重叠 peer → coverage=1，稳定 → SI ≈ 1"""
        from src.cell import Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        cell_a = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
        cell_b = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
        cell_a.mu_change_history.extend([0.0] * 20)
        assert compute_si(cell_a, [cell_a, cell_b]) > 0.9

    def test_si_partial_overlap(self):
        """部分重叠"""
        from src.cell import Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        cell_a = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(0, 100, 1))
        cell_b = Cell(genome=copy.deepcopy(SEED_GENOME), receptor=Receptor(50, 100, 1))
        cell_a.mu_change_history.extend([0.0] * 20)
        si = compute_si(cell_a, [cell_a, cell_b])
        assert 0.4 < si < 0.6  # ~50% 覆盖


def test_fm_with_complexity_cost():
    """FM 含 MDL 复杂度惩罚 — spec §6.1"""
    import math
    from collections import deque
    errors = deque([2.0]*10 + [1.0]*10)
    fm_no_penalty = compute_fm(errors, param_count=1024, inference_steps=5, complexity_alpha=0.0)
    fm_with_penalty = compute_fm(errors, param_count=1024, inference_steps=5, complexity_alpha=0.1)
    assert fm_no_penalty > 0
    assert fm_with_penalty < fm_no_penalty
    accuracy_gain = 2.0 - 1.0
    expected = (accuracy_gain - 0.1 * math.log(1024)) / 5
    assert abs(fm_with_penalty - expected) < 1e-6


def test_fm_alpha_zero_degrades():
    """alpha=0 时无复杂度惩罚"""
    from collections import deque
    errors = deque([2.0]*10 + [1.0]*10)
    fm = compute_fm(errors, param_count=1024, inference_steps=5, complexity_alpha=0.0)
    accuracy_gain = 2.0 - 1.0
    expected = accuracy_gain / 5
    assert abs(fm - expected) < 1e-6
