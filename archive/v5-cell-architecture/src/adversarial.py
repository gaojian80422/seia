"""对抗双路径结构修饰符 — 设计规格 adversarial-wrapper-design.md"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class AdversarialWrapper(nn.Module):
    """包装任意算子，拆分为 W⁺ (Hebbian) + W⁻ (anti-Hebbian + spectral norm)。

    对抗是架构层面的结构模式，与底层算子类型正交。
    推理阶段两路合作（标准 PC），学习阶段 W⁺ Hebbian / W⁻ anti-Hebbian。
    """

    def __init__(self, base_pos: nn.Module, base_neg: nn.Module,
                 adv_lr_scale: float = 0.1):
        super().__init__()
        self.W_pos = base_pos
        self.W_neg = spectral_norm(base_neg)
        self.adv_lr_scale = adv_lr_scale
        self.is_adversarial = True
        self.half_pos = base_pos.out_features
        self.half_neg = base_neg.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        return torch.cat([h_pos, h_neg], dim=-1)

    def learn(self, epsilon: torch.Tensor, mu: torch.Tensor, lr: float):
        """对抗学习: W⁺ Hebbian + W⁻ anti-Hebbian (1D 张量，无 batch)"""
        eps_pos = epsilon[:self.half_pos]
        eps_neg = epsilon[self.half_pos:]

        with torch.no_grad():
            # W⁺: Hebbian
            self.W_pos.weight.data += lr * torch.outer(eps_pos, mu)

            # W⁻: anti-Hebbian
            adv_lr = lr * self.adv_lr_scale
            dW_neg = torch.outer(eps_neg, mu)
            if hasattr(self.W_neg, 'weight_orig'):
                self.W_neg.weight_orig.data -= adv_lr * dW_neg
            else:
                self.W_neg.weight.data -= adv_lr * dW_neg
