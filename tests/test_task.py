"""模式切换序列任务测试"""
import torch
import pytest


def test_pattern_switch_task_creates_sequences():
    """任务应生成指定长度的序列，含模式切换"""
    from src.task import PatternSwitchTask

    task = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)
    x, y = task.generate(total_steps=100)

    assert x.shape == (100, 4)
    assert y.shape == (100, 4)


def test_pattern_switch_task_has_two_patterns():
    """切换前后的输入输出关系应不同"""
    from src.task import PatternSwitchTask

    task = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)
    x, y = task.generate(total_steps=100)

    x1, y1 = x[:50], y[:50]
    x2, y2 = x[50:], y[50:]

    A1 = torch.linalg.lstsq(x1, y1).solution
    A2 = torch.linalg.lstsq(x2, y2).solution

    assert not torch.allclose(A1, A2, atol=0.1)


def test_pattern_switch_task_deterministic():
    """相同种子应产生相同序列"""
    from src.task import PatternSwitchTask

    task1 = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)
    task2 = PatternSwitchTask(d_in=4, d_out=4, switch_at=50, seed=42)

    x1, y1 = task1.generate(total_steps=100)
    x2, y2 = task2.generate(total_steps=100)

    assert torch.allclose(x1, x2)
    assert torch.allclose(y1, y2)
