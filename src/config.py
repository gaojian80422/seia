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
    horizontal_split_beta: float = 0.01  # PI 方差阈值（warmup 期 fallback）
    horizontal_split_z: float = 3.0  # 自适应阈值 Z 值：mean + Z*std
    pi_variance_window: int = 50  # PI 方差滑动窗口大小

    # 分裂成本（详见 spec §4.4，Phase 1 预设）
    spawn_cost: float = 0.0  # Phase 1 简化：暂不扣除 FM（0=不检查成本）
    initial_fm_balance: float = 0.0  # 子代初始 FM 信用额度（0=不给初始信用）

    # 克隆变异参数（详见 spec §7.7）
    clone_mutation_rate: float = 0.1  # μ ≈ 0.1
    clone_noise_std: float = 0.01  # σ

    # --- Step 2 新增：冻结与挑战参数 ---

    # 冻结条件（详见 spec §8.1）
    freeze_error_threshold: float = 0.05  # 预测误差低于此值
    freeze_patience: int = 100  # 持续低于阈值的步数

    # 挑战条件（详见 spec §8.3）
    challenge_error_threshold: float = 0.15  # 冻结节点误差高于此值触发挑战
    challenge_patience: int = 50  # 持续高于阈值的步数
    challenge_win_margin: float = 0.1  # 挑战者误差低于冻结节点 10% 即胜出
    challenge_win_patience: int = 50  # 挑战者持续优于冻结节点的步数

    # --- 自适应阈值（详见 freezing.md 阈值自适应策略）---
    adaptive_threshold_warmup: int = 50  # warmup 步数，期间用绝对值 fallback
    freeze_relative_ratio: float = 0.05  # 冻结阈值 = warmup_mean * ratio
    challenge_relative_multiplier: float = 10.0  # 挑战阈值 = frozen_error * multiplier

    # --- Phase 2 新增：纵向连接（详见 spec §5.1）---
    vertical_scale_init: float = 0.01  # 缩放系数 s 初始值（"几乎不说话"）
    vertical_scale_max: float = 0.5  # s clamp 上限

    # --- Step 5 新增：变异原语参数（详见 spec §7）---
    mutation_fm_threshold: float = 1e-8  # FM 近零判定
    mutation_stagnation_patience: int = 50  # FM 停滞触发步数
    mutation_validation_steps: int = 50  # 变异后验证步数
    mutation_deepen_hidden_width: int = 0  # 0 = 自动（pi_width）
    mutation_widen_extra: int = 4  # 每次加宽神经元数
    mutation_narrow_min_width: int = 4  # 最小宽度
    mutation_narrow_percentile: float = 25.0  # 剪除百分位
    mutation_activation_window: int = 100  # 激活追踪窗口

    # --- Step 6 新增：算子库参数（详见 spec §12 + §8.3.4）---
    challenge_dramatic_multiplier: float = 3.0  # 误差飙升判定：current_error > frozen_error * multiplier → 从库检索
    library_similarity_threshold: float = 0.5  # 库检索最低余弦相似度

    # 挑战者来源选择策略（详见 freezing.md）
    # "error_ratio" — 默认，误差比判定（适用于连续值域，如热传导/Gray-Scott）
    # "library_first" — 有库就用库，无库退回 clone_mutate（适用于离散域，如 GoL）
    # "clone_only" — 始终 clone_mutate，禁用库挑战（调试用）
    challenge_source_strategy: str = "error_ratio"

    # 彻底冻结模式（详见 spec §8）
    # True = 冻结后永不挑战，参数永久只读（适用于需要知识保留的场景）
    # False = 默认行为，冻结后误差偏高可触发挑战
    freeze_permanent: bool = True

    # --- 节点热身训练（详见 warmup.py）---
    warmup_enabled: bool = False                # 默认不使能
    warmup_buffer_size: int = 100               # 输入快照缓冲区大小（帧对数量）
    warmup_max_steps: int = 200                 # 热身最大训练步数
    warmup_mask_ratio: float = 0.3              # 输入随机 mask 比例（0~1）
    warmup_convergence_window: int = 30         # 收敛检测窗口
    warmup_convergence_threshold: float = 1e-4  # loss 变化率 < 此值视为收敛

    def __post_init__(self):
        """校验配置约束（frozen=True 的 dataclass 允许只读 __post_init__）。"""
        assert self.prediction_interface_width > 0, \
            f"prediction_interface_width 必须 > 0，got {self.prediction_interface_width}"
        assert self.observation_frame_width >= self.prediction_interface_width, \
            f"observation_frame_width ({self.observation_frame_width}) 必须 >= " \
            f"prediction_interface_width ({self.prediction_interface_width})"
        assert self.learning_rate > 0, \
            f"learning_rate 必须 > 0，got {self.learning_rate}"
        assert self.fm_window_size > 0, \
            f"fm_window_size 必须 > 0，got {self.fm_window_size}"
        assert self.freeze_patience >= 0, \
            f"freeze_patience 必须 >= 0，got {self.freeze_patience}"
        assert 0.0 <= self.warmup_mask_ratio <= 1.0, \
            f"warmup_mask_ratio 必须在 [0, 1]，got {self.warmup_mask_ratio}"
        assert self.challenge_dramatic_multiplier >= 1.0, \
            f"challenge_dramatic_multiplier 必须 >= 1.0，got {self.challenge_dramatic_multiplier}"
        assert self.challenge_source_strategy in ("error_ratio", "library_first", "clone_only"), \
            f"challenge_source_strategy 必须是 error_ratio/library_first/clone_only，" \
            f"got {self.challenge_source_strategy}"
        assert self.warmup_convergence_window > 0, \
            f"warmup_convergence_window 必须 > 0，got {self.warmup_convergence_window}"
