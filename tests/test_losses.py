"""损失函数测试"""
import torch
import pytest


def test_task_loss():
    """任务损失 = MSE"""
    from src.losses import task_loss

    pred = torch.tensor([1.0, 2.0, 3.0])
    target = torch.tensor([1.0, 2.0, 3.0])
    assert task_loss(pred, target).item() == pytest.approx(0.0)

    pred2 = torch.tensor([0.0, 0.0, 0.0])
    assert task_loss(pred2, target).item() > 0


def test_mdl_complexity():
    """MDL 复杂度 = 边数 + 参数 L2 范数"""
    from src.losses import mdl_complexity

    n_edges = 40
    param_norm = torch.tensor(1.0)
    c = mdl_complexity(n_edges=n_edges, param_norm_sq=param_norm)

    assert c.item() > 0
    c2 = mdl_complexity(n_edges=80, param_norm_sq=param_norm)
    assert c2.item() > c.item()


def test_combined_loss():
    """组合损失 = 任务损失 + lambda * MDL"""
    from src.losses import combined_loss

    task_l = torch.tensor(1.0)
    mdl_l = torch.tensor(0.5)
    total = combined_loss(task_l, mdl_l, mdl_weight=0.1)

    assert total.item() == pytest.approx(1.0 + 0.1 * 0.5)
