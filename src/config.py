"""
SEIA 全局配置。

prediction_interface_width 是物理常量（对应 Tile 间带宽），禁止变异。
详见 spec §3.4。
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SEIAConfig:
    """不可变配置，物理常量与实验参数分离。"""

    # 物理常量——禁止变异
    prediction_interface_width: int = 8

    # 数据参数
    observation_frame_width: int = 16

    # 学习参数
    learning_rate: float = 1e-2

    # FM 参数（详见 spec §9，PROGRESS.md #4）
    fm_window_size: int = 100

    # 实验参数
    max_steps: int = 512
