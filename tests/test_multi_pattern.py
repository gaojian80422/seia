"""多模式专化任务测试"""
import torch


def test_multi_pattern_shapes():
    from src.task import MultiPatternTask
    task = MultiPatternTask(n_patterns=3, d_data=4, d_out=4, seed=42)
    x, y, ids = task.generate(total_steps=100)

    assert x.shape == (100, 7)  # 3 one-hot + 4 data
    assert y.shape == (100, 4)
    assert ids.shape == (100,)
    assert ids.min() >= 0
    assert ids.max() < 3


def test_multi_pattern_different_mappings():
    """不同模式的输出应不同"""
    from src.task import MultiPatternTask
    task = MultiPatternTask(n_patterns=3, d_data=4, d_out=4, seed=42)
    x, y, ids = task.generate(total_steps=300)

    # 每种模式的平均输出应不同
    means = []
    for k in range(3):
        mask = ids == k
        means.append(y[mask].mean(dim=0))

    # 至少两对均值之间差异显著
    diffs = []
    for i in range(3):
        for j in range(i+1, 3):
            diffs.append((means[i] - means[j]).abs().max().item())
    assert max(diffs) > 0.1


def test_multi_pattern_deterministic():
    from src.task import MultiPatternTask
    t1 = MultiPatternTask(n_patterns=3, d_data=4, d_out=4, seed=42)
    t2 = MultiPatternTask(n_patterns=3, d_data=4, d_out=4, seed=42)
    x1, y1, ids1 = t1.generate(100)
    x2, y2, ids2 = t2.generate(100)
    assert torch.allclose(x1, x2)
    assert torch.allclose(y1, y2)
    assert torch.equal(ids1, ids2)
