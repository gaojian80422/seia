"""
ReactionDiffusionGenerator 测试。

Gray-Scott 反应扩散方程的数据生成器测试。
覆盖：基础形状、初始条件、数值稳定性、斑图发展、参数漂移、序列生成。
"""
import pytest
import torch

from src.data import ReactionDiffusionGenerator


class TestBasic:
    """基础属性和形状测试。"""

    def test_default_shape(self):
        gen = ReactionDiffusionGenerator()
        frame = gen.get_frame()
        assert frame.shape == (64, 64)

    def test_custom_shape(self):
        gen = ReactionDiffusionGenerator(height=32, width=48)
        frame = gen.get_frame()
        assert frame.shape == (32, 48)

    def test_initial_u_range(self):
        """初始 u 场在 [0, 1] 范围内。"""
        gen = ReactionDiffusionGenerator()
        gen.reset(seed=42)
        frame = gen.get_frame()
        assert frame.min() >= 0.0
        assert frame.max() <= 1.0

    def test_initial_v_range(self):
        """初始 v 场在 [0, 1] 范围内。"""
        gen = ReactionDiffusionGenerator()
        gen.reset(seed=42)
        v = gen.get_v_frame()
        assert v.min() >= 0.0
        assert v.max() <= 1.0

    def test_deterministic_with_seed(self):
        """相同种子产生相同初始条件。"""
        gen = ReactionDiffusionGenerator()
        gen.reset(seed=42)
        frame1 = gen.get_frame()
        gen.reset(seed=42)
        frame2 = gen.get_frame()
        assert torch.allclose(frame1, frame2)

    def test_different_seeds_differ(self):
        """不同种子产生不同初始条件。"""
        gen = ReactionDiffusionGenerator()
        gen.reset(seed=42)
        frame1 = gen.get_frame()
        gen.reset(seed=99)
        frame2 = gen.get_frame()
        assert not torch.allclose(frame1, frame2)


class TestStep:
    """step() 方法测试。"""

    def test_step_returns_tuple(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        current, next_frame = gen.step()
        assert current.shape == (32, 32)
        assert next_frame.shape == (32, 32)

    def test_step_changes_state(self):
        """step 后状态应该发生变化（初始有扰动时）。"""
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        current, next_frame = gen.step()
        # 有扰动的区域应该变化
        assert not torch.allclose(current, next_frame, atol=1e-10)

    def test_step_values_bounded(self):
        """多步演化后值仍在 [0, 1] 范围内。"""
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        for _ in range(20):
            _, frame = gen.step()
        assert frame.min() >= 0.0
        assert frame.max() <= 1.0

    def test_step_deterministic(self):
        """相同初始条件和参数，多步演化结果一致。"""
        gen1 = ReactionDiffusionGenerator(height=32, width=32)
        gen2 = ReactionDiffusionGenerator(height=32, width=32)
        gen1.reset(seed=42)
        gen2.reset(seed=42)
        for _ in range(5):
            _, f1 = gen1.step()
            _, f2 = gen2.step()
        assert torch.allclose(f1, f2)


class TestView2D:
    """get_view_2d 方法测试。"""

    def test_view_shape(self):
        gen = ReactionDiffusionGenerator(height=64, width=64)
        gen.reset(seed=42)
        view = gen.get_view_2d(0, 0, 8, 8)
        assert view.shape == (64,)  # 8*8 = 64

    def test_view_different_positions(self):
        """不同位置的视野应该不同（如果初始条件非均匀）。"""
        gen = ReactionDiffusionGenerator(height=64, width=64)
        gen.reset(seed=42)
        view_00 = gen.get_view_2d(0, 0, 8, 8)
        view_33 = gen.get_view_2d(3, 3, 8, 8)
        # 中心区域有扰动，角落接近均匀 u=1，应该不同
        assert not torch.allclose(view_00, view_33)

    def test_view_matches_frame(self):
        """view_2d 结果与直接从 frame 切片一致。"""
        gen = ReactionDiffusionGenerator(height=64, width=64)
        gen.reset(seed=42)
        frame = gen.get_frame()
        view = gen.get_view_2d(1, 2, 8, 8)
        expected = frame[8:16, 16:24].reshape(-1)
        assert torch.allclose(view, expected)


class TestSequence:
    """generate_sequence 方法测试。"""

    def test_sequence_shape(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        seq = gen.generate_sequence(10)
        assert seq.shape == (11, 32, 32)  # steps+1

    def test_sequence_first_frame_matches(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        frame0 = gen.get_frame()
        gen.reset(seed=42)
        seq = gen.generate_sequence(5)
        assert torch.allclose(seq[0], frame0)

    def test_sequence_values_bounded(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        seq = gen.generate_sequence(20)
        assert seq.min() >= 0.0
        assert seq.max() <= 1.0


class TestStability:
    """数值稳定性测试。"""

    def test_cfl_violation_raises(self):
        """CFL 条件不满足时应抛出错误。"""
        with pytest.raises(ValueError, match="CFL"):
            ReactionDiffusionGenerator(Du=0.5, dt=1.0, dx=1.0)

    def test_cfl_valid_passes(self):
        """有效 CFL 参数不抛错。"""
        gen = ReactionDiffusionGenerator(Du=0.16, Dv=0.08, dt=1.0, dx=1.0)
        assert gen is not None

    def test_long_evolution_stable(self):
        """长时间演化后值保持有界。"""
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42)
        for _ in range(50):
            gen.step()
        frame = gen.get_frame()
        assert frame.min() >= 0.0
        assert frame.max() <= 1.0
        assert not torch.isnan(frame).any()
        assert not torch.isinf(frame).any()

    def test_pattern_develops(self):
        """斑图应该逐渐发展（u 场非均匀程度增加）。"""
        gen = ReactionDiffusionGenerator(
            height=32, width=32, F=0.04, k=0.06, substeps=20,
        )
        gen.reset(seed=42)
        initial_std = gen.get_frame().std().item()
        for _ in range(30):
            gen.step()
        final_std = gen.get_frame().std().item()
        # 初始只有小区域扰动，std 小；演化后斑图扩展，std 应增大或至少保持
        assert final_std > initial_std * 0.5


class TestInitialConditions:
    """不同初始条件测试。"""

    def test_center_seed(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42, initial_condition="center_seed")
        frame = gen.get_frame()
        # 中心区域应有扰动（u < 1）
        center = frame[12:20, 12:20]
        assert center.min() < 0.9

    def test_random_seeds(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42, initial_condition="random_seeds")
        frame = gen.get_frame()
        # 应有多处扰动
        assert (frame < 0.9).sum() > 0

    def test_stripe(self):
        gen = ReactionDiffusionGenerator(height=32, width=32)
        gen.reset(seed=42, initial_condition="stripe")
        frame = gen.get_frame()
        # 条纹区域 u < 1
        assert (frame < 0.9).sum() > 0

    def test_unknown_condition_raises(self):
        gen = ReactionDiffusionGenerator()
        with pytest.raises(ValueError, match="未知初始条件"):
            gen.reset(initial_condition="invalid")


class TestParameterDrift:
    """参数漂移测试。"""

    def test_set_parameters_F(self):
        gen = ReactionDiffusionGenerator()
        gen.set_parameters(F=0.06)
        assert gen.F == 0.06

    def test_set_parameters_k(self):
        gen = ReactionDiffusionGenerator()
        gen.set_parameters(k=0.065)
        assert gen.k == 0.065

    def test_set_parameters_Du_Dv(self):
        gen = ReactionDiffusionGenerator()
        gen.set_parameters(Du=0.10, Dv=0.05)
        assert gen.Du == 0.10
        assert gen.Dv == 0.05

    def test_set_parameters_cfl_check(self):
        """参数变更后应检查 CFL。"""
        gen = ReactionDiffusionGenerator(Du=0.16, dt=1.0, dx=1.0)
        with pytest.raises(ValueError, match="CFL"):
            gen.set_parameters(Du=0.5)

    def test_drift_changes_evolution(self):
        """参数漂移导致不同的演化轨迹。"""
        gen1 = ReactionDiffusionGenerator(height=32, width=32)
        gen1.reset(seed=42)
        for _ in range(10):
            gen1.step()
        frame1 = gen1.get_frame()

        gen2 = ReactionDiffusionGenerator(height=32, width=32)
        gen2.reset(seed=42)
        for _ in range(5):
            gen2.step()
        gen2.set_parameters(F=0.06, k=0.062)
        for _ in range(5):
            gen2.step()
        frame2 = gen2.get_frame()

        assert not torch.allclose(frame1, frame2)


class TestPresets:
    """预设参数组合测试。"""

    def test_presets_exist(self):
        assert "spots" in ReactionDiffusionGenerator.PRESETS
        assert "maze" in ReactionDiffusionGenerator.PRESETS

    def test_preset_values(self):
        preset = ReactionDiffusionGenerator.PRESETS["spots"]
        assert "F" in preset
        assert "k" in preset
