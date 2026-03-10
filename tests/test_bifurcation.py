"""
分裂触发机制测试。

验证纵向和横向分裂的触发逻辑。
详见 spec §4.1。
"""
import torch
import pytest
from src.config import SEIAConfig
from src.bifurcation import BifurcationTrigger


class TestVerticalSplit:
    """纵向分裂（误差平台期）测试。"""

    def test_no_trigger_initially(self):
        """初始不触发。"""
        config = SEIAConfig(vertical_split_patience=5)
        trigger = BifurcationTrigger(config)
        assert not trigger.should_split_vertical()

    def test_trigger_on_plateau(self):
        """误差平台期持续足够步数后触发。"""
        config = SEIAConfig(vertical_split_patience=5, vertical_split_alpha=1e-4)
        trigger = BifurcationTrigger(config)

        pi_out = torch.randn(config.prediction_interface_width)
        # 模拟平台期：误差几乎不变
        for _ in range(10):
            trigger.record_step(0.05, pi_out)

        assert trigger.should_split_vertical()

    def test_no_trigger_when_error_decreasing(self):
        """误差持续下降时不触发。"""
        config = SEIAConfig(vertical_split_patience=5, vertical_split_alpha=1e-4)
        trigger = BifurcationTrigger(config)

        pi_out = torch.randn(config.prediction_interface_width)
        for i in range(20):
            # 误差从 1.0 线性下降
            trigger.record_step(1.0 - i * 0.04, pi_out)

        assert not trigger.should_split_vertical()

    def test_reset_plateau(self):
        """分裂后重置。"""
        config = SEIAConfig(vertical_split_patience=3)
        trigger = BifurcationTrigger(config)

        pi_out = torch.randn(config.prediction_interface_width)
        for _ in range(5):
            trigger.record_step(0.05, pi_out)

        assert trigger.should_split_vertical()
        trigger.reset_plateau()
        assert not trigger.should_split_vertical()


class TestHorizontalSplit:
    """横向分裂（PI 方差）测试。"""

    def test_no_trigger_insufficient_data(self):
        """数据不足时不触发。"""
        config = SEIAConfig(pi_variance_window=50)
        trigger = BifurcationTrigger(config)
        assert not trigger.should_split_horizontal()

    def test_trigger_on_high_variance(self):
        """PI 方差高时触发。"""
        config = SEIAConfig(
            pi_variance_window=10,
            horizontal_split_beta=0.001,
        )
        trigger = BifurcationTrigger(config)

        # 模拟 PI 输出方差很大（随机值变化大）
        for _ in range(15):
            pi_out = torch.randn(config.prediction_interface_width) * 10
            trigger.record_step(0.05, pi_out)

        assert trigger.should_split_horizontal()

    def test_no_trigger_on_low_variance(self):
        """PI 方差低时不触发。"""
        config = SEIAConfig(
            pi_variance_window=10,
            horizontal_split_beta=1.0,  # 高阈值
        )
        trigger = BifurcationTrigger(config)

        # 模拟 PI 输出非常稳定
        fixed_pi = torch.zeros(config.prediction_interface_width)
        for _ in range(15):
            trigger.record_step(0.05, fixed_pi)

        assert not trigger.should_split_horizontal()

    def test_compute_pi_variance(self):
        """PI 方差计算正确。"""
        config = SEIAConfig(pi_variance_window=5)
        trigger = BifurcationTrigger(config)

        # 注入已知的 PI 序列
        pi_values = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        for pi in pi_values:
            trigger.record_step(0.05, pi)

        variance = trigger.compute_pi_variance()
        # dim 0: var([1,3]) = 2.0, dim 1: var([2,4]) = 2.0, mean = 2.0
        assert variance == pytest.approx(2.0, rel=0.01)


class TestAdaptiveHorizontalThreshold:
    """横向分裂自适应阈值测试（methodology/07）。"""

    def test_warmup_uses_fallback(self):
        """warmup 期间使用绝对值 fallback。"""
        config = SEIAConfig(
            pi_variance_window=5,
            adaptive_threshold_warmup=20,  # 远超步数
            horizontal_split_beta=1000.0,  # 极高 fallback，不触发
        )
        trigger = BifurcationTrigger(config)

        # 填满窗口（高方差），但 warmup 未完成，用 fallback
        for _ in range(8):
            pi_out = torch.randn(config.prediction_interface_width) * 10
            trigger.record_step(0.05, pi_out)

        assert trigger._adaptive_beta is None  # warmup 未完成
        assert not trigger.should_split_horizontal()

    def test_adaptive_threshold_computed_after_warmup(self):
        """warmup 完成后计算自适应阈值。"""
        config = SEIAConfig(
            pi_variance_window=3,
            adaptive_threshold_warmup=5,
            horizontal_split_beta=0.001,
            horizontal_split_z=3.0,
        )
        trigger = BifurcationTrigger(config)

        # 喂入确定性数据，确保窗口满且 warmup 完成
        # 需要 pi_variance_window(3) + adaptive_threshold_warmup(5) = 8 步
        for i in range(10):
            pi = torch.full((config.prediction_interface_width,), float(i % 3) * 0.1)
            trigger.record_step(0.05, pi)

        # warmup 完成后 _adaptive_beta 应已计算
        assert trigger._adaptive_beta is not None
        assert trigger._adaptive_beta >= 0

    def test_adaptive_blocks_normal_variance(self):
        """自适应阈值能阻止正常方差触发分裂。"""
        config = SEIAConfig(
            pi_variance_window=5,
            adaptive_threshold_warmup=5,
            horizontal_split_beta=0.001,
            horizontal_split_z=3.0,
        )
        trigger = BifurcationTrigger(config)

        # warmup 期：用确定性的中等方差数据
        torch.manual_seed(42)
        for i in range(15):
            # 每步 PI 在 [0, 0.5] 之间小幅变化
            pi_out = torch.full((config.prediction_interface_width,), (i % 5) * 0.1)
            trigger.record_step(0.05, pi_out)

        # 继续相同模式——不应触发（在 mean+3*std 之内）
        for i in range(10):
            pi_out = torch.full((config.prediction_interface_width,), (i % 5) * 0.1)
            trigger.record_step(0.05, pi_out)

        assert not trigger.should_split_horizontal()

    def test_adaptive_triggers_on_spike(self):
        """方差激增超过自适应阈值时触发。"""
        config = SEIAConfig(
            pi_variance_window=5,
            adaptive_threshold_warmup=5,
            horizontal_split_beta=0.001,
            horizontal_split_z=3.0,
        )
        trigger = BifurcationTrigger(config)

        # warmup 期：低方差确定性数据
        for i in range(12):
            pi = torch.full((config.prediction_interface_width,), 0.1)
            trigger.record_step(0.05, pi)

        # 方差突增：注入大幅变化的 PI 输出
        for i in range(10):
            val = 100.0 if i % 2 == 0 else -100.0
            pi_out = torch.full((config.prediction_interface_width,), val)
            trigger.record_step(0.05, pi_out)

        assert trigger.should_split_horizontal()


class TestSplitSelection:
    """分裂选择逻辑测试（spec §4.2）。"""

    def test_both_triggers_independent(self):
        """纵向和横向触发是独立判断的。"""
        config = SEIAConfig(
            vertical_split_patience=3,
            vertical_split_alpha=1e-4,
            pi_variance_window=5,
            horizontal_split_beta=0.001,
        )
        trigger = BifurcationTrigger(config)

        # 同时满足两个条件
        for _ in range(10):
            pi_out = torch.randn(config.prediction_interface_width) * 10
            trigger.record_step(0.05, pi_out)

        assert trigger.should_split_vertical()
        assert trigger.should_split_horizontal()
