"""自演化验证 runner 测试"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.data import ShiftSequenceGenerator, Rule110Generator
from experiments.evolution_runner import Phase, EvolutionRunner, ShiftAdapter


def _shift_factory():
    return ShiftAdapter(ShiftSequenceGenerator(width=16))


def _rule110_factory():
    return Rule110Generator(width=16)


def test_single_phase():
    """单 Phase 运行不崩溃"""
    phases = [Phase(name="shift", generator_fn=_shift_factory, steps=20, obs_dim=16)]
    runner = EvolutionRunner(device="cpu")
    results = runner.run(phases, seed_width=8)
    assert len(results) == 1
    assert results[0].phase_name == "shift"
    assert results[0].cell_count >= 1


def test_two_phases_same_system():
    """两 Phase 共享同一 System"""
    phases = [
        Phase(name="shift", generator_fn=_shift_factory, steps=20, obs_dim=16),
        Phase(name="rule110", generator_fn=_rule110_factory, steps=20, obs_dim=16),
    ]
    runner = EvolutionRunner(device="cpu")
    results = runner.run(phases, seed_width=8)
    assert len(results) == 2
    assert results[1].step_range[0] == 20


def test_event_detection():
    """事件检测格式正确"""
    phases = [Phase(name="shift", generator_fn=_shift_factory, steps=10, obs_dim=16)]
    runner = EvolutionRunner(device="cpu")
    results = runner.run(phases, seed_width=8)
    r = results[0]
    assert isinstance(r.expand_events, int)
    assert isinstance(r.freeze_events, int)
    assert isinstance(r.recycle_events, int)
