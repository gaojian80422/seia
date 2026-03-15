"""FM + SI + AP 三维评价 — spec §6"""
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
               inference_steps: int) -> float:
    """计算 FM（功能贡献度）— spec §6.1

    FM = ΔPredictionQuality / Energy

    其中：
    - ΔPredictionQuality = mean(前半误差) - mean(后半误差)
    - 正值表示误差在下降
    - Energy = param_count × inference_steps

    Args:
        error_history: 预测误差历史（deque 格式）
        param_count: 参数总数
        inference_steps: 推理迭代步数

    Returns:
        FM 值（标量）
    """
    if len(error_history) < 4:
        return 0.0

    history = list(error_history)
    mid = len(history) // 2
    first_half = sum(history[:mid]) / mid
    second_half = sum(history[mid:]) / (len(history) - mid)
    delta = first_half - second_half  # 正值表示误差在下降

    energy = compute_energy(param_count, inference_steps)
    if energy == 0:
        return 0.0

    return delta / energy
