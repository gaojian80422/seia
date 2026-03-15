"""算子注册表 — spec §11.2"""
from dataclasses import dataclass
from typing import Callable, Any
import torch.nn as nn


@dataclass
class OperatorEntry:
    """注册表条目：构建函数 + 推理梯度函数"""
    build: Callable[..., nn.Module]
    inference_grad: Callable  # (module, mu, epsilon) -> grad


# 全局注册表，新算子通过 register() 加入
OPERATOR_REGISTRY: dict[str, OperatorEntry] = {}


def register(name: str, entry: OperatorEntry):
    """注册算子到全局表"""
    OPERATOR_REGISTRY[name] = entry
