"""FM + SI + AP 三维评价 — spec §6"""
import math
from collections import deque


def compute_energy(param_count: int, inference_steps: int) -> int:
    """计算能量 — spec §6.1

    Energy = param_count × inference_steps

    Args:
        param_count: 参数总数（来自生成模型 W）
        inference_steps: Cell.genome.inference_steps（推理迭代步数）

    Returns:
        能量值（标量）
    """
    return param_count * inference_steps


def compute_fm(error_history: deque, param_count: int,
               inference_steps: int,
               complexity_alpha: float = 0.0) -> float:
    """计算 FM（功能贡献度）— spec §6.1

    FM = (accuracy_gain - alpha * log(param_count)) / inference_steps

    其中：
    - accuracy_gain = mean(前半误差) - mean(后半误差)，正值表示误差在下降
    - complexity_alpha：MDL 复杂度惩罚系数，来自 genome.developmental.complexity_alpha
    - alpha=0.0 时退化为无惩罚：accuracy_gain / inference_steps

    Args:
        error_history: 预测误差历史（deque 格式）
        param_count: 参数总数
        inference_steps: 推理迭代步数
        complexity_alpha: MDL 复杂度惩罚系数（默认 0.0，即无惩罚）

    Returns:
        FM 值（标量）
    """
    if len(error_history) < 4:
        return 0.0

    history = list(error_history)
    mid = len(history) // 2
    first_half = sum(history[:mid]) / mid
    second_half = sum(history[mid:]) / (len(history) - mid)
    # 精度增益：前半均值 - 后半均值，正值表示误差在下降
    accuracy_gain = first_half - second_half

    if inference_steps == 0:
        return 0.0

    # MDL 复杂度惩罚：alpha * log(param_count)
    # alpha=0 时退化为无惩罚
    complexity_cost = complexity_alpha * math.log(param_count) if param_count > 0 else 0.0
    raw_fm = (accuracy_gain - complexity_cost) / inference_steps

    return raw_fm


def compute_ap(error_history: deque, window: int = 20) -> float:
    """计算 AP（适应潜力）— spec §6.2

    AP = -slope(recent_errors)
    正值 = 误差在下降 = 高适应潜力

    Args:
        error_history: 预测误差历史
        window: 回归窗口大小

    Returns:
        AP 值
    """
    history = list(error_history)[-window:]
    n = len(history)
    if n < 2:
        return 0.0
    # 线性回归斜率: slope = (n*Σxy - Σx*Σy) / (n*Σx² - (Σx)²)
    sum_x = n * (n - 1) / 2
    sum_x2 = n * (n - 1) * (2 * n - 1) / 6
    sum_y = sum(history)
    sum_xy = sum(i * y for i, y in enumerate(history))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0:
        return 0.0
    slope = (n * sum_xy - sum_x * sum_y) / denom
    return -slope


def compute_si(cell, all_cells: list) -> float:
    """计算 SI（结构健全度）— spec §6.2

    SI = coverage × stability

    coverage: 该 Cell 感受野被其他 peer 覆盖的比例
    stability: 1 / (1 + mean(mu_change_history[-20:]))

    Args:
        cell: 目标 Cell
        all_cells: 系统中所有 Cell 列表

    Returns:
        SI 值 ∈ [0, 1]
    """
    if cell.receptor is None:
        return 0.0
    my_start = cell.receptor.offset
    my_end = my_start + cell.receptor.length * cell.receptor.stride
    my_indices = set(range(my_start, my_end, cell.receptor.stride))
    if not my_indices:
        return 0.0

    peer_covered = set()
    for other in all_cells:
        if other is cell or other.receptor is None:
            continue
        o_start = other.receptor.offset
        o_end = o_start + other.receptor.length * other.receptor.stride
        o_indices = set(range(o_start, o_end, other.receptor.stride))
        peer_covered |= (my_indices & o_indices)

    coverage = len(peer_covered) / len(my_indices)

    # 推理稳定性
    history = list(cell.mu_change_history)[-20:]
    if not history:
        stability = 1.0  # 无历史时默认稳定
    else:
        stability = 1.0 / (1.0 + sum(history) / len(history))

    return coverage * stability
