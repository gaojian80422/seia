"""Linear 算子 + 解析推理梯度 — spec §4.2a, §11.2"""
import torch
import torch.nn as nn
from src.operators import OperatorEntry, register


class LinearOperator:
    """Linear 生成模型算子"""

    @staticmethod
    def build(in_features: int, out_features: int, **kwargs) -> nn.Linear:
        """构建 Linear 层"""
        return nn.Linear(in_features, out_features, bias=True)

    @staticmethod
    def inference_grad(module: nn.Linear, mu: torch.Tensor,
                       epsilon: torch.Tensor) -> torch.Tensor:
        """解析推理梯度: Wᵀε — spec §4.2a

        推导: L = ½||ε||², ε = obs - W·μ
        ∂L/∂μ = -Wᵀε，取负得梯度上升方向 = Wᵀε
        μ ← μ + α · Wᵀε 使 L 减小
        """
        return module.weight.T @ epsilon


# 自动注册
register("linear", OperatorEntry(
    build=LinearOperator.build,
    inference_grad=LinearOperator.inference_grad,
))
