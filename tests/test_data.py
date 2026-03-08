"""
ShiftSequenceGenerator 测试。

验证帧形状、one-hot 编码、右移模式、周期性。
"""
import torch
import pytest

from src.data import ShiftSequenceGenerator


class TestShiftSequenceGenerator:
    def setup_method(self):
        self.gen = ShiftSequenceGenerator(width=16)

    def test_frame_shape(self):
        """帧形状应为 (width,)"""
        frame = self.gen.get_frame(0)
        assert frame.shape == (16,)

    def test_frame_is_one_hot(self):
        """每帧恰好一个 1.0，其余 0.0"""
        for t in range(32):
            frame = self.gen.get_frame(t)
            assert frame.sum().item() == 1.0
            assert frame.max().item() == 1.0
            assert frame.min().item() == 0.0

    def test_right_shift_pattern(self):
        """验证循环右移：位置 = t % width"""
        gen = ShiftSequenceGenerator(width=4)
        expected_positions = [0, 1, 2, 3, 0, 1, 2, 3]
        for t, expected_pos in enumerate(expected_positions):
            frame = gen.get_frame(t)
            assert frame.argmax().item() == expected_pos, f"时间步 {t} 位置错误"

    def test_periodicity(self):
        """周期 = width，frame(t) == frame(t + width)"""
        for t in range(16):
            frame_t = self.gen.get_frame(t)
            frame_t_plus_period = self.gen.get_frame(t + 16)
            assert torch.equal(frame_t, frame_t_plus_period), f"时间步 {t} 周期性失败"

    def test_consecutive_frames_differ(self):
        """相邻帧应不同"""
        for t in range(15):
            frame_t = self.gen.get_frame(t)
            frame_t1 = self.gen.get_frame(t + 1)
            assert not torch.equal(frame_t, frame_t1)

    def test_custom_width(self):
        """支持自定义宽度"""
        gen = ShiftSequenceGenerator(width=8)
        frame = gen.get_frame(0)
        assert frame.shape == (8,)
        assert gen.get_frame(7).argmax().item() == 7
        assert gen.get_frame(8).argmax().item() == 0  # 回到起点
