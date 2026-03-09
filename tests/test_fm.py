"""
FMTracker 测试。

覆盖：记录、FM 正/负/零、已知值排序。
"""
import pytest

from src.fm import FMTracker


class TestFMTrackerRecord:
    def test_first_step_fm_zero(self):
        """第一步 FM 应为 0（无法计算 Δ）"""
        tracker = FMTracker(window_size=10)
        fm = tracker.record_step(1.0, 100, 50)
        assert fm == 0.0

    def test_error_history_recorded(self):
        """每步的误差应被记录"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(1.0, 100, 50)
        tracker.record_step(0.8, 100, 50)
        tracker.record_step(0.5, 100, 50)
        assert len(tracker.error_history) == 3
        assert tracker.error_history == [1.0, 0.8, 0.5]

    def test_fm_history_recorded(self):
        """每步的 FM 应被记录"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(1.0, 100, 50)
        tracker.record_step(0.8, 100, 50)
        assert len(tracker.fm_history) == 2


class TestFMPositiveNegativeZero:
    def test_fm_positive_when_error_decreases(self):
        """误差下降 → FM 为正"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(1.0, 100, 50)
        fm = tracker.record_step(0.5, 100, 50)
        assert fm > 0, "误差下降但 FM 不为正"

    def test_fm_negative_when_error_increases(self):
        """误差上升 → FM 为负"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(0.5, 100, 50)
        fm = tracker.record_step(1.0, 100, 50)
        assert fm < 0, "误差上升但 FM 不为负"

    def test_fm_zero_when_error_unchanged(self):
        """误差不变 → FM 为零"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(0.5, 100, 50)
        fm = tracker.record_step(0.5, 100, 50)
        assert fm == 0.0

    def test_fm_zero_when_energy_zero(self):
        """能量为零 → FM 为零（防除零）"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(1.0, 0, 0)
        fm = tracker.record_step(0.5, 0, 0)
        assert fm == 0.0


class TestFMKnownValues:
    def test_known_value_calculation(self):
        """已知值验证 FM 计算正确性"""
        tracker = FMTracker(window_size=10)
        # 步 0: error=1.0
        tracker.record_step(1.0, 100, 50)
        # 步 1: error=0.5, Δ=1.0-0.5=0.5, E=100*50=5000, FM=0.5/5000=1e-4
        fm = tracker.record_step(0.5, 100, 50)
        assert abs(fm - 1e-4) < 1e-10

    def test_fm_ranking_correct(self):
        """高效节点（误差下降快、参数少）FM 应高于低效节点"""
        # 高效节点：参数少，误差下降大
        efficient = FMTracker(window_size=10)
        efficient.record_step(1.0, 50, 30)
        fm_efficient = efficient.record_step(0.2, 50, 30)

        # 低效节点：参数多，误差下降小
        inefficient = FMTracker(window_size=10)
        inefficient.record_step(1.0, 500, 100)
        fm_inefficient = inefficient.record_step(0.8, 500, 100)

        assert fm_efficient > fm_inefficient, "FM 排序错误：高效节点应排在前面"

    def test_window_size_effect(self):
        """窗口大小影响 Δ 的计算起点"""
        tracker = FMTracker(window_size=3)
        errors = [1.0, 0.8, 0.6, 0.5, 0.4]
        for e in errors:
            tracker.record_step(e, 100, 50)

        # 最后一步：窗口起点 = max(0, 5-3) = 2, error[2]=0.6
        # Δ = 0.6 - 0.4 = 0.2, E = 5000, FM = 0.2/5000 = 4e-5
        assert abs(tracker.fm_history[-1] - 4e-5) < 1e-10


class TestFMBalance:
    """FM 余额机制测试（技术债务 #7，详见 spec §4.4）。"""

    def test_initial_balance_default_zero(self):
        """默认初始余额为 0。"""
        tracker = FMTracker(window_size=10)
        assert tracker.fm_balance == 0.0

    def test_initial_balance_custom(self):
        """自定义初始余额。"""
        tracker = FMTracker(window_size=10, initial_balance=5.0)
        assert tracker.fm_balance == 5.0

    def test_balance_accumulates_on_record(self):
        """record_step 自动累积 FM 值到余额。"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(1.0, 100, 50)  # FM=0（第一步）
        assert tracker.fm_balance == 0.0
        tracker.record_step(0.5, 100, 50)  # FM>0（误差下降）
        assert tracker.fm_balance > 0.0

    def test_balance_known_value(self):
        """已知值验证余额累积。"""
        tracker = FMTracker(window_size=10)
        tracker.record_step(1.0, 100, 50)  # FM=0
        fm1 = tracker.record_step(0.5, 100, 50)  # FM=1e-4
        fm2 = tracker.record_step(0.3, 100, 50)  # FM=(1.0-0.3)/5000=1.4e-4
        assert abs(tracker.fm_balance - (fm1 + fm2)) < 1e-12

    def test_try_spend_success(self):
        """余额充足时扣除成功。"""
        tracker = FMTracker(window_size=10, initial_balance=10.0)
        assert tracker.try_spend(3.0) is True
        assert abs(tracker.fm_balance - 7.0) < 1e-12

    def test_try_spend_failure(self):
        """余额不足时扣除失败，余额不变。"""
        tracker = FMTracker(window_size=10, initial_balance=2.0)
        assert tracker.try_spend(5.0) is False
        assert abs(tracker.fm_balance - 2.0) < 1e-12

    def test_try_spend_exact(self):
        """余额恰好等于成本时扣除成功。"""
        tracker = FMTracker(window_size=10, initial_balance=5.0)
        assert tracker.try_spend(5.0) is True
        assert abs(tracker.fm_balance) < 1e-12

    def test_add_credit(self):
        """add_credit 直接增加余额。"""
        tracker = FMTracker(window_size=10, initial_balance=1.0)
        tracker.add_credit(3.5)
        assert abs(tracker.fm_balance - 4.5) < 1e-12


class TestFMTrackerProperties:
    def test_latest_fm(self):
        """latest_fm 返回最近值"""
        tracker = FMTracker(window_size=10)
        assert tracker.latest_fm == 0.0
        tracker.record_step(1.0, 100, 50)
        tracker.record_step(0.5, 100, 50)
        assert tracker.latest_fm == tracker.fm_history[-1]

    def test_latest_error(self):
        """latest_error 返回最近误差"""
        tracker = FMTracker(window_size=10)
        assert tracker.latest_error == 0.0
        tracker.record_step(0.42, 100, 50)
        assert tracker.latest_error == 0.42
