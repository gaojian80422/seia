"""
对抗预测编码器 — Cell 的可配置编码器选项。

W_pos 梯度下降（最小化预测误差）+ W_neg 梯度上升（最大化对抗信号），
拼接后 GELU 激活输出 pi_width 维编码。W_neg 使用谱归一化保持稳定。

详见 spec §5.0（对抗预测编码单元设计）。
"""
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class AdversarialEncoder(nn.Module):
    """对抗预测编码器：正向+负向双路径拼接。"""

    def __init__(self, input_width: int, pi_width: int):
        super().__init__()
        self.k_pos = pi_width // 2
        self.k_neg = pi_width - self.k_pos
        self.W_pos = nn.Linear(input_width, self.k_pos)
        self.W_neg = spectral_norm(nn.Linear(input_width, self.k_neg))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h_pos = self.W_pos(x)
        h_neg = self.W_neg(x)
        return self.act(torch.cat([h_pos, h_neg], dim=-1))

    def pos_parameters(self) -> list[nn.Parameter]:
        """正向路径参数（梯度下降）。"""
        return list(self.W_pos.parameters())

    def neg_parameters(self) -> list[nn.Parameter]:
        """负向路径参数（梯度上升）。"""
        # spectral_norm 包装后，原始权重名为 weight_orig
        params = []
        for name, p in self.W_neg.named_parameters():
            if p.requires_grad:
                params.append(p)
        return params
