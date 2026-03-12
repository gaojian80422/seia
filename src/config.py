"""
SEIA 分形配置。

pi_width 是物理常量（Tile 间带宽），禁止变异（spec §3.4）。
所有参数分为：物理常量、细胞维度、学习、自监控、连接、繁殖六类。
分形统一后从 ~40 参数精简到 ~20 参数。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SEIAConfig:
    """不可变配置。分形统一：覆盖全部机制。"""

    # 物理常量——禁止变异（spec §3.4）
    pi_width: int = 8

    # 细胞维度
    input_width: int = 16

    # 学习
    lr: float = 1e-2

    # 自监控（FM + 生长 + 冻结，统一窗口）
    history_window: int = 100
    plateau_alpha: float = 1e-4
    plateau_patience: int = 50
    entropy_z: float = 3.0
    freeze_patience: int = 100
    freeze_ratio: float = 0.05
    warmup_steps: int = 50

    # 连接（Link 统一参数）
    alpha_init: float = 0.01
    alpha_max: float = 0.5

    # 繁殖
    clone_mu: float = 0.1
    clone_sigma: float = 0.01
    spawn_cost: float = 0.0

    # 对抗编码器（spec §5.0）
    unit_type: str = "standard"        # "standard" 或 "adversarial"
    lr_neg_ratio: float = 0.3          # 负向路径学习率 = lr * lr_neg_ratio

    def __post_init__(self):
        assert self.pi_width > 0, f"pi_width 必须 > 0, got {self.pi_width}"
        assert self.input_width >= self.pi_width, (
            f"input_width({self.input_width}) 必须 >= pi_width({self.pi_width})"
        )
        assert self.lr > 0, f"lr 必须 > 0, got {self.lr}"
        assert self.history_window > 0
        assert self.freeze_patience >= 0
        assert 0 <= self.alpha_max
        assert self.unit_type in ("standard", "adversarial"), (
            f"unit_type 必须是 'standard' 或 'adversarial', got '{self.unit_type}'"
        )
        assert 0 < self.lr_neg_ratio <= 1.0, (
            f"lr_neg_ratio 必须在 (0, 1.0], got {self.lr_neg_ratio}"
        )
        if self.unit_type == "adversarial":
            assert self.pi_width >= 2, (
                f"对抗模式要求 pi_width >= 2, got {self.pi_width}"
            )
