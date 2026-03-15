"""Conv1d/Conv2d 算子 — spec §11.2"""
import torch
import torch.nn as nn
from src.operators import OperatorEntry, register


class Conv1dWrapper(nn.Module):
    """将 1D 向量视为单通道序列进行卷积"""

    def __init__(self, in_features: int, out_features: int,
                 kernel_size: int = 3):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2)
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, mu: torch.Tensor) -> torch.Tensor:
        x = mu.unsqueeze(0).unsqueeze(0)  # (1, 1, in_features)
        x = self.conv(x).squeeze(0).squeeze(0)  # (in_features,)
        return self.linear(x)


class Conv1dOperator:
    @staticmethod
    def build(in_features: int, out_features: int,
              kernel_size: int = 3, **kwargs) -> Conv1dWrapper:
        return Conv1dWrapper(in_features, out_features, kernel_size)

    @staticmethod
    def inference_grad(module: Conv1dWrapper, mu: torch.Tensor,
                       epsilon: torch.Tensor) -> torch.Tensor:
        """autograd fallback — spec §4.2b"""
        mu_req = mu.detach().requires_grad_(True)
        pred = module(mu_req)
        obs = epsilon + pred.detach()  # 还原 observation = ε + prediction
        L = 0.5 * ((obs - pred) ** 2).sum()
        grad = torch.autograd.grad(L, mu_req)[0]
        return -grad


register("conv1d", OperatorEntry(
    build=Conv1dOperator.build,
    inference_grad=Conv1dOperator.inference_grad,
))
