"""系统配置与参数约束 — spec §12"""
from dataclasses import dataclass, field


@dataclass
class SystemConfig:
    """系统级配置（不可演化的搜索空间边界）— spec §12.2"""
    # 元学习开关
    meta_enabled: bool = True
    archive_enabled: bool = True
    # 规模约束
    max_cells: int = 1000
    max_depth: int = 10
    # 推理约束
    max_inference_steps: int = 50
    convergence_threshold: float = 1e-3
    # 带宽约束
    min_pi_bandwidth: int = 2
    max_pi_bandwidth: int = 256
    # 生命周期
    recycle_patience: int = 100
    coordinate_check_interval: int = 50
    # 算子库
    library_max_size: int = 500
    available_operators: list[str] = field(
        default_factory=lambda: ["linear", "conv1d", "conv2d", "attention"]
    )
    # 推理控制 — spec §10.1.1
    inference_mode: str = "jacobi"          # "jacobi" | "autonomous"
    # EXPAND 自适应阈值 — spec §5.1
    expand_warmup_min: int = 50             # warmup 最少方差样本数
    expand_z_threshold: float = 2.0         # Z 值
    min_receptor_length: int = 0            # 感受器下限（0=自适应: max(obs_dim//16, 4)）
    # 淘汰阈值 — spec §6.4
    si_threshold: float = 0.3              # SI 保护阈值
    ap_threshold: float = 0.01             # AP 保护阈值
    # 冻结休眠
    wake_ratio_override: float | None = None  # 非 None 时覆盖演化值（调试用）
    # 设备
    device: str = "auto"                   # "auto" | "cuda" | "cpu"


# 可演化参数的合法范围 — spec §12.3
PARAM_CONSTRAINTS = {
    # 基础训练参数
    "lr": {"min": 1e-6, "max": 1.0},
    "inference_steps": {"min": 1, "max": 50},
    "inference_alpha": {"min": 1e-4, "max": 1.0},
    "pi_bandwidth": {"min": 2, "max": 256},
    "width": {"min": 2, "max": 1024},
    "mutation_rate": {"min": 0.001, "max": 0.5},
    "adv_lr_scale": {"min": 0.01, "max": 1.0},
    # DevelopmentalGene 参数 — spec §3.6
    "expand_threshold": {"min": 0.01, "max": 5.0},
    "expand_aggression": {"min": 0.1, "max": 2.0},
    "expand_gain_estimate": {"min": 0.1, "max": 10.0},
    "struct_mutation_rate": {"min": 0.0, "max": 0.5},
    "freeze_patience": {"min": 10, "max": 200},
    "freeze_error_ratio": {"min": 0.01, "max": 0.5},
    "freeze_fm_min": {"min": 0.0, "max": 0.5},
    "wake_ratio": {"min": 0.5, "max": 3.0},
    "recycle_fm_threshold": {"min": -1.0, "max": 0.5},
    "recycle_buffer_steps": {"min": 0, "max": 100},
    "homeo_tau": {"min": 10.0, "max": 200.0},
    "homeo_target": {"min": 0.05, "max": 0.8},
    "lateral_inhibition_strength": {"min": 0.0, "max": 0.8},
    "complexity_alpha": {"min": 0.0, "max": 1.0},
}


def clamp_param(name: str, value: float) -> float:
    """将参数限制在合法范围内 — spec §12.3"""
    bounds = PARAM_CONSTRAINTS.get(name)
    if bounds is None:
        return value
    return max(bounds["min"], min(bounds["max"], value))
