"""
Config 校验测试。

验证 SEIAConfig.__post_init__ 的约束检查。
"""
import pytest
from dataclasses import replace

from src.config import SEIAConfig


class TestConfigValidation:
    """__post_init__ 校验逻辑。"""

    def test_default_config_valid(self):
        """默认配置应通过校验。"""
        config = SEIAConfig()
        assert config.prediction_interface_width == 8

    def test_custom_valid_config(self):
        """自定义合法配置。"""
        config = SEIAConfig(
            prediction_interface_width=16,
            observation_frame_width=794,
            learning_rate=1e-3,
            freeze_patience=200,
            warmup_mask_ratio=0.5,
            challenge_dramatic_multiplier=5.0,
            challenge_source_strategy="library_first",
        )
        assert config.observation_frame_width == 794

    def test_pi_width_zero_fails(self):
        """prediction_interface_width=0 应报错。"""
        with pytest.raises(AssertionError, match="prediction_interface_width"):
            SEIAConfig(prediction_interface_width=0)

    def test_pi_width_negative_fails(self):
        """prediction_interface_width<0 应报错。"""
        with pytest.raises(AssertionError, match="prediction_interface_width"):
            SEIAConfig(prediction_interface_width=-1)

    def test_obs_width_less_than_pi_fails(self):
        """observation_frame_width < prediction_interface_width 应报错。"""
        with pytest.raises(AssertionError, match="observation_frame_width"):
            SEIAConfig(prediction_interface_width=16, observation_frame_width=8)

    def test_obs_width_equal_pi_ok(self):
        """observation_frame_width == prediction_interface_width 合法（纵向子代场景）。"""
        config = SEIAConfig(prediction_interface_width=8, observation_frame_width=8)
        assert config.observation_frame_width == 8

    def test_learning_rate_zero_fails(self):
        """learning_rate=0 应报错。"""
        with pytest.raises(AssertionError, match="learning_rate"):
            SEIAConfig(learning_rate=0.0)

    def test_learning_rate_negative_fails(self):
        """learning_rate<0 应报错。"""
        with pytest.raises(AssertionError, match="learning_rate"):
            SEIAConfig(learning_rate=-0.01)

    def test_fm_window_zero_fails(self):
        """fm_window_size=0 应报错。"""
        with pytest.raises(AssertionError, match="fm_window_size"):
            SEIAConfig(fm_window_size=0)

    def test_freeze_patience_negative_fails(self):
        """freeze_patience<0 应报错。"""
        with pytest.raises(AssertionError, match="freeze_patience"):
            SEIAConfig(freeze_patience=-1)

    def test_freeze_patience_zero_ok(self):
        """freeze_patience=0 合法。"""
        config = SEIAConfig(freeze_patience=0)
        assert config.freeze_patience == 0

    def test_warmup_mask_ratio_out_of_range(self):
        """warmup_mask_ratio 超出 [0,1] 应报错。"""
        with pytest.raises(AssertionError, match="warmup_mask_ratio"):
            SEIAConfig(warmup_mask_ratio=1.5)
        with pytest.raises(AssertionError, match="warmup_mask_ratio"):
            SEIAConfig(warmup_mask_ratio=-0.1)

    def test_warmup_mask_ratio_boundaries_ok(self):
        """warmup_mask_ratio=0 和 1 合法。"""
        SEIAConfig(warmup_mask_ratio=0.0)
        SEIAConfig(warmup_mask_ratio=1.0)

    def test_challenge_dramatic_multiplier_below_one_fails(self):
        """challenge_dramatic_multiplier<1.0 应报错。"""
        with pytest.raises(AssertionError, match="challenge_dramatic_multiplier"):
            SEIAConfig(challenge_dramatic_multiplier=0.5)

    def test_challenge_source_strategy_invalid_fails(self):
        """非法 challenge_source_strategy 应报错。"""
        with pytest.raises(AssertionError, match="challenge_source_strategy"):
            SEIAConfig(challenge_source_strategy="invalid_strategy")

    def test_warmup_convergence_window_zero_fails(self):
        """warmup_convergence_window=0 应报错。"""
        with pytest.raises(AssertionError, match="warmup_convergence_window"):
            SEIAConfig(warmup_convergence_window=0)

    def test_dataclass_replace_preserves_validation(self):
        """dataclasses.replace 也触发校验。"""
        config = SEIAConfig()
        # 合法替换
        new = replace(config, observation_frame_width=100)
        assert new.observation_frame_width == 100
        # 非法替换
        with pytest.raises(AssertionError, match="observation_frame_width"):
            replace(config, observation_frame_width=2)  # < pi_width=8
