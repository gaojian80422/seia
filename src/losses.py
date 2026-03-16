"""损失函数 — 任务损失 + MDL 复杂度项

MDL 复杂度 = 归一化边数 + 归一化参数 L2 范数。
这是最简单的 E = Accuracy - Complexity 的具体化。
"""
import torch


def task_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """任务损失：MSE。"""
    return torch.nn.functional.mse_loss(pred, target)


def mdl_complexity(n_edges: int, param_norm_sq: torch.Tensor) -> torch.Tensor:
    """MDL 复杂度：边数 + 参数范数平方。"""
    return torch.tensor(float(n_edges), dtype=torch.float32) + param_norm_sq


def combined_loss(task_l: torch.Tensor, mdl_l: torch.Tensor,
                  mdl_weight: float = 0.01) -> torch.Tensor:
    """组合损失 = 任务损失 + mdl_weight * MDL。"""
    return task_l + mdl_weight * mdl_l
