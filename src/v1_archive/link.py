"""
Link — 统一连接通道。

横向连接和纵向连接是完全相同的机制：双向预测误差交换 + 残差融合。
唯一区别在于调用方式，而非 Link 本身：
  横向：link.exchange(z_a, z_b) — 两边都融合
  纵向：link.exchange(z_mother, z_child.detach()) — 只有母体侧有梯度

吸收：lateral.py + vertical.py
详见 spec §5.2.1（横向连接）、§5.1（纵向连接）。
"""
import torch
import torch.nn as nn

from src.config import SEIAConfig


class Link:
    """统一连接通道 —— 分形的胶水。

    同一个 predict → error → fuse 模式：
      A 预测 B 的 PI → 误差 = B - A的预测 → A 融合误差
      B 预测 A 的 PI → 误差 = A - B的预测 → B 融合误差
    """

    def __init__(self, config: SEIAConfig):
        pi_w = config.pi_width
        self.head_a = nn.Linear(pi_w, pi_w, bias=False)
        self.head_b = nn.Linear(pi_w, pi_w, bias=False)
        self.alpha_a = nn.Parameter(torch.tensor(config.alpha_init))
        self.alpha_b = nn.Parameter(torch.tensor(config.alpha_init))
        self.alpha_max = config.alpha_max

    def exchange(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """双向预测误差交换与融合。

        Args:
            z_a: A 侧 PI 编码
            z_b: B 侧 PI 编码

        Returns:
            z_a_fused: A 融合后的 PI 编码
            z_b_fused: B 融合后的 PI 编码
            error_a: A 对 B 的预测误差（MSE 标量）
            error_b: B 对 A 的预测误差（MSE 标量）
        """
        pred_ab = self.head_a(z_a)   # A 预测 B 的 PI
        pred_ba = self.head_b(z_b)   # B 预测 A 的 PI

        err_ab = z_b - pred_ab       # A 对 B 的预测误差
        err_ba = z_a - pred_ba       # B 对 A 的预测误差

        a = self.alpha_a.clamp(-self.alpha_max, self.alpha_max)
        b = self.alpha_b.clamp(-self.alpha_max, self.alpha_max)

        z_a_fused = z_a + a * err_ab
        z_b_fused = z_b + b * err_ba

        error_a = (err_ab ** 2).mean()
        error_b = (err_ba ** 2).mean()

        return z_a_fused, z_b_fused, error_a, error_b

    def parameters(self) -> list[nn.Parameter]:
        """所有可学习参数。"""
        params = list(self.head_a.parameters())
        params += list(self.head_b.parameters())
        params += [self.alpha_a, self.alpha_b]
        return params
