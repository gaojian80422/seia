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

    # --- Step 1 新增：分裂与横向连接参数 ---

    # 横向连接（详见 spec §5.2.1）
    lateral_alpha_init: float = 0.01  # 融合系数 α 初始值，可学习
    lateral_alpha_max: float = 0.5  # α 绝对值上限，防止正反馈爆炸

    # 纵向分裂阈值（详见 spec §4.1.1，Phase 1 预设）
    vertical_split_alpha: float = 1e-4  # 误差变化率阈值
    vertical_split_patience: int = 50  # 持续步数 N

    # 横向分裂阈值（详见 spec §4.1.2，Phase 1 预设）
    horizontal_split_beta: float = 0.01  # PI 方差阈值
    pi_variance_window: int = 50  # PI 方差滑动窗口大小

    # 分裂成本（详见 spec §4.4，Phase 1 预设）
    spawn_cost: float = 0.0  # Phase 1 简化：暂不扣除 FM

    # 克隆变异参数（详见 spec §7.7）
    clone_mutation_rate: float = 0.1  # μ ≈ 0.1
    clone_noise_std: float = 0.01  # σ
