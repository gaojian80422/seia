"""
分裂触发与执行。

纵向分裂：预测误差平台期触发（spec §4.1.1）。
横向分裂：PI 方差（熵代理）激增触发（spec §4.1.2）。
Phase 1 使用 PI 输出的时间方差作为不确定性代理。
"""
import torch
from collections import deque

from src.config import SEIAConfig


class BifurcationTrigger:
    """分裂触发器，监控预测误差和 PI 方差。

    维护两个信号：
    1. 预测误差变化率 → 纵向分裂
    2. PI 输出方差 → 横向分裂
    """

    def __init__(self, config: SEIAConfig):
        self.config = config

        # 纵向分裂：误差历史
        self.error_history: list[float] = []
        self._plateau_count: int = 0

        # 横向分裂：PI 输出滑动窗口
        self._pi_window: deque[torch.Tensor] = deque(
            maxlen=config.pi_variance_window
        )

    def record_step(
        self,
        prediction_error: float,
        pi_output: torch.Tensor,
    ) -> None:
        """记录每步的误差和 PI 输出。

        Args:
            prediction_error: 当前步预测误差
            pi_output: 当前步 PI 层输出，形状 (pi_width,)
        """
        self.error_history.append(prediction_error)
        self._pi_window.append(pi_output.detach().clone())

        # 检查纵向分裂条件
        self._update_plateau_count()

    def _update_plateau_count(self) -> None:
        """更新误差平台期计数器。"""
        if len(self.error_history) < 2:
            self._plateau_count = 0
            return

        current = self.error_history[-1]
        previous = self.error_history[-2]
        avg = (abs(current) + abs(previous)) / 2
        if avg < 1e-10:
            avg = 1e-10  # 防零

        # |Δε| / ε_avg < α → 进入平台期（spec §4.1.1）
        change_rate = abs(current - previous) / avg
        if change_rate < self.config.vertical_split_alpha:
            self._plateau_count += 1
        else:
            self._plateau_count = 0

    def should_split_vertical(self) -> bool:
        """是否应触发纵向分裂。

        条件：预测误差变化率低于阈值持续 N 步（spec §4.1.1）。
        """
        return self._plateau_count >= self.config.vertical_split_patience

    def should_split_horizontal(self) -> bool:
        """是否应触发横向分裂。

        条件：PI 输出方差超过阈值（Phase 1 熵代理，spec §4.1.2）。
        """
        if len(self._pi_window) < self.config.pi_variance_window:
            return False

        pi_variance = self.compute_pi_variance()
        return pi_variance > self.config.horizontal_split_beta

    def compute_pi_variance(self) -> float:
        """计算 PI 输出的时间方差（Phase 1 熵代理）。

        $\\hat{H} = \\frac{1}{d} \\sum_{j=1}^{d} Var(z_j^{t-N:t})$
        """
        if len(self._pi_window) < 2:
            return 0.0

        # 堆叠为 (window_size, pi_width)
        stacked = torch.stack(list(self._pi_window))
        # 各维度方差的均值
        per_dim_var = stacked.var(dim=0)
        return per_dim_var.mean().item()

    def reset_plateau(self) -> None:
        """分裂后重置平台期计数器。"""
        self._plateau_count = 0
