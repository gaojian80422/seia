"""
横向连接机制。

节点间双向预测误差交换与融合。
详见 spec §5.2.1 横向连接数学定义。
"""
import torch
import torch.nn as nn

from src.config import SEIAConfig


class LateralConnection:
    """两个节点间的横向连接。

    实现 spec §5.2.1 的三步流程：
    1. 独立预测（各节点各自编码）
    2. 交换预测误差（lateral_head 预测对方 PI 信号）
    3. 融合（残差修正方案）

    Phase 1 使用方案 a（残差修正）：z' = z + α · err
    """

    def __init__(self, config: SEIAConfig):
        self.config = config
        pi_width = config.prediction_interface_width

        # lateral_head：PI 宽度 → PI 宽度的线性层
        self.head_a_to_b = nn.Linear(pi_width, pi_width, bias=False)
        self.head_b_to_a = nn.Linear(pi_width, pi_width, bias=False)

        # α 为可学习参数，初始 ~0.01（详见 spec §5.2.1）
        self.alpha_a = nn.Parameter(
            torch.tensor(config.lateral_alpha_init)
        )
        self.alpha_b = nn.Parameter(
            torch.tensor(config.lateral_alpha_init)
        )

    def parameters(self) -> list[nn.Parameter]:
        """返回所有可学习参数，供 optimizer 使用。"""
        params = list(self.head_a_to_b.parameters())
        params += list(self.head_b_to_a.parameters())
        params += [self.alpha_a, self.alpha_b]
        return params

    def exchange_and_fuse(
        self,
        z_a: torch.Tensor,
        z_b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """执行横向预测误差交换与融合。

        Args:
            z_a: 节点 A 的 PI 编码，形状 (pi_width,)
            z_b: 节点 B 的 PI 编码，形状 (pi_width,)

        Returns:
            z_a_fused: A 融合后的 PI 编码
            z_b_fused: B 融合后的 PI 编码
            lateral_error_a: A 的横向预测误差（A 预测 B 的误差）
            lateral_error_b: B 的横向预测误差（B 预测 A 的误差）
        """
        # Step 2: 交换预测误差
        pred_a_to_b = self.head_a_to_b(z_a)  # A 预测 B 的 PI
        pred_b_to_a = self.head_b_to_a(z_b)  # B 预测 A 的 PI

        err_ab = z_b - pred_a_to_b  # A 对 B 的预测误差
        err_ba = z_a - pred_b_to_a  # B 对 A 的预测误差

        # Step 3: 融合（方案 a：残差修正）
        # A 接收 err_ab（A 对 B 的预测误差）= A 不知道的 B 的信息
        # B 接收 err_ba（B 对 A 的预测误差）= B 不知道的 A 的信息
        # α 通过 clamp 约束防止正反馈爆炸
        alpha_max = self.config.lateral_alpha_max
        eff_alpha_a = self.alpha_a.clamp(-alpha_max, alpha_max)
        eff_alpha_b = self.alpha_b.clamp(-alpha_max, alpha_max)
        z_a_fused = z_a + eff_alpha_a * err_ab
        z_b_fused = z_b + eff_alpha_b * err_ba

        # 横向预测误差（MSE），用于学习
        lateral_error_a = (err_ab ** 2).mean()
        lateral_error_b = (err_ba ** 2).mean()

        return z_a_fused, z_b_fused, lateral_error_a, lateral_error_b
