"""
FMTracker — FM（功勋值）追踪器。

Phase 1 退化版：FM = ΔPredictionAccuracy / (param_count × activations_in_window)
详见 spec §9.1、§9.3、fm-metrics rules。

Phase 1 单节点无 Tile，带宽和延迟项为零，FM 退化为纯计算效率。
"""
from typing import List


class FMTracker:
    """追踪节点的 FM 值，记录历史用于绘图和分析。

    FM_i = ΔPredictionAccuracy_i / E_i
    Phase 1: E_i ≈ param_count × activation_count（能量代理退化版）
    """

    def __init__(self, window_size: int = 100, initial_balance: float = 0.0):
        """
        Args:
            window_size: FM 计算的时间窗口大小（PROGRESS.md #4，初始值 100）
            initial_balance: FM 余额初始值（用于子代初始信用，详见 spec §4.4）
        """
        self.window_size = window_size
        self.error_history: List[float] = []
        self.fm_history: List[float] = []
        self.fm_balance: float = initial_balance

    def record_step(
        self, prediction_error: float, param_count: int, activation_count: int
    ) -> float:
        """记录一步并计算当前 FM 值。

        FM = ΔPredictionAccuracy / E
        其中 ΔPredictionAccuracy = 窗口起点误差 - 当前误差（误差下降为正）
        E = param_count × activation_count（Phase 1 能量代理）

        Args:
            prediction_error: 当前步的预测误差
            param_count: 节点参数量
            activation_count: 本步激活量

        Returns:
            fm_value: 当前 FM 值
        """
        self.error_history.append(prediction_error)

        # 能量代理（详见 spec §9.3，Phase 1 退化版）
        energy = param_count * activation_count
        if energy == 0:
            self.fm_history.append(0.0)
            return 0.0

        # 计算 ΔPredictionAccuracy
        n = len(self.error_history)
        if n < 2:
            # 第一步无法计算 Δ
            self.fm_history.append(0.0)
            return 0.0

        # 窗口起点：当前位置往回 window_size 步，或历史起点
        window_start = max(0, n - self.window_size)
        error_at_start = self.error_history[window_start]
        error_now = self.error_history[-1]

        # 误差下降为正（预测准确度提升）
        delta_accuracy = error_at_start - error_now

        fm_value = delta_accuracy / energy
        self.fm_history.append(fm_value)
        self.fm_balance += fm_value
        return fm_value

    @property
    def latest_fm(self) -> float:
        """最近一次 FM 值。"""
        if not self.fm_history:
            return 0.0
        return self.fm_history[-1]

    def try_spend(self, cost: float) -> bool:
        """尝试花费 FM 余额（详见 spec §4.4 生成代价）。

        余额足够则扣除并返回 True，否则不扣除返回 False。

        Args:
            cost: 要花费的 FM 值

        Returns:
            成功扣除返回 True，余额不足返回 False
        """
        if self.fm_balance >= cost:
            self.fm_balance -= cost
            return True
        return False

    def add_credit(self, amount: float) -> None:
        """直接增加 FM 余额（用于子代初始信用等场景）。

        Args:
            amount: 增加的 FM 值
        """
        self.fm_balance += amount

    @property
    def latest_error(self) -> float:
        """最近一次预测误差。"""
        if not self.error_history:
            return 0.0
        return self.error_history[-1]
