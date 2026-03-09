"""
热传导方程数据生成器测试。
"""
import torch
import pytest

from src.data import HeatDiffusionGenerator


class TestHeatDiffusionBasic:
    """基本功能测试。"""

    def test_initial_state_shape(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        frame = gen.get_frame()
        assert frame.shape == (8, 8)

    def test_initial_state_continuous(self):
        """初始状态是连续值（非二值）。"""
        gen = HeatDiffusionGenerator(height=16, width=16)
        gen.reset(seed=42)
        frame = gen.get_frame()
        unique = torch.unique(frame)
        # 连续值应有远多于 2 个唯一值
        assert len(unique) > 10

    def test_initial_state_range(self):
        """初始状态值域在 [0, 1]。"""
        gen = HeatDiffusionGenerator(height=16, width=16)
        gen.reset(seed=42)
        frame = gen.get_frame()
        assert frame.min() >= 0.0
        assert frame.max() <= 1.0

    def test_step_returns_current_and_next(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        current, next_frame = gen.step()
        assert current.shape == (8, 8)
        assert next_frame.shape == (8, 8)

    def test_deterministic_with_seed(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        _, frame1 = gen.step()

        gen.reset(seed=42)
        _, frame2 = gen.step()

        assert torch.equal(frame1, frame2)

    def test_step_changes_state(self):
        """非均匀场在扩散后应发生变化。"""
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42, initial_condition="step")
        frame0 = gen.get_frame()
        gen.step()
        frame1 = gen.get_frame()
        assert not torch.equal(frame0, frame1)

    def test_initial_conditions(self):
        """所有初始条件类型都可用。"""
        gen = HeatDiffusionGenerator(height=16, width=16)
        for ic in ["random", "gaussian", "multi_source", "step"]:
            gen.reset(seed=42, initial_condition=ic)
            frame = gen.get_frame()
            assert frame.shape == (16, 16)
            assert frame.min() >= 0.0
            assert frame.max() <= 1.0

    def test_gaussian_initial_center_peak(self):
        """高斯初始条件的峰值在中心。"""
        gen = HeatDiffusionGenerator(height=16, width=16)
        gen.reset(initial_condition="gaussian")
        frame = gen.get_frame()
        center = frame[8, 8]
        corner = frame[0, 0]
        assert center > corner

    def test_step_initial_condition(self):
        """阶跃初始条件：左半 1 右半 0。"""
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(initial_condition="step")
        frame = gen.get_frame()
        assert frame[:, :4].sum() > 0
        assert frame[:, 4:].sum() == 0.0

    def test_unknown_initial_condition_raises(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        with pytest.raises(ValueError, match="未知初始条件"):
            gen.reset(initial_condition="unknown")


class TestHeatDiffusionPhysics:
    """物理正确性测试。"""

    def test_uniform_field_unchanged(self):
        """均匀温度场不应变化（无梯度 → 无扩散）。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="wrap")
        uniform = torch.ones(8, 8) * 0.5
        gen.reset(initial_state=uniform)
        _, next_frame = gen.step()
        assert torch.allclose(next_frame, uniform, atol=1e-6)

    def test_heat_flows_high_to_low(self):
        """热量从高温流向低温。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="dirichlet",
                                      boundary_value=0.0)
        # 中心热点
        state = torch.zeros(8, 8)
        state[4, 4] = 1.0
        gen.reset(initial_state=state)
        gen.step()
        frame = gen.get_frame()
        # 中心温度应下降
        assert frame[4, 4] < 1.0
        # 邻居温度应上升
        assert frame[3, 4] > 0.0
        assert frame[5, 4] > 0.0
        assert frame[4, 3] > 0.0
        assert frame[4, 5] > 0.0

    def test_dirichlet_boundary(self):
        """Dirichlet 边界：边缘温度被拉向边界值。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="dirichlet",
                                      boundary_value=0.0)
        state = torch.ones(8, 8)
        gen.reset(initial_state=state)
        gen.step()
        frame = gen.get_frame()
        # 边缘温度应下降（被 0 边界拉低）
        assert frame[0, 0] < 1.0
        # 中心温度应变化较小
        assert frame[4, 4] > frame[0, 0]

    def test_neumann_energy_conservation(self):
        """Neumann（零通量）边界下总能量守恒。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="neumann")
        gen.reset(seed=42, initial_condition="step")
        initial_energy = gen.get_frame().sum().item()

        for _ in range(50):
            gen.step()

        final_energy = gen.get_frame().sum().item()
        assert abs(final_energy - initial_energy) < 0.1, (
            f"能量不守恒: initial={initial_energy:.4f}, final={final_energy:.4f}"
        )

    def test_cfl_violation_raises(self):
        """CFL 条件不满足时抛出 ValueError。"""
        with pytest.raises(ValueError, match="CFL"):
            HeatDiffusionGenerator(alpha=1.0, dt=1.0, dx=1.0)  # r=1.0 > 0.25

    def test_steady_state_convergence(self):
        """Dirichlet 边界下，温度场最终收敛到稳态。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="dirichlet",
                                      boundary_value=0.0)
        gen.reset(seed=42, initial_condition="gaussian")

        for _ in range(500):
            gen.step()

        frame = gen.get_frame()
        # Dirichlet=0 边界 → 稳态应接近全零
        assert frame.max() < 0.01, f"未收敛到稳态: max={frame.max():.4f}"

    def test_wrap_boundary_symmetry(self):
        """周期边界下均匀扰动保持对称。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="wrap")
        # 所有细胞相同值 → 步后不变
        uniform = torch.full((8, 8), 0.3)
        gen.reset(initial_state=uniform)
        gen.step()
        assert torch.allclose(gen.get_frame(), uniform, atol=1e-6)


class TestHeatDiffusionView:
    """2D 视野测试。"""

    def test_view_shape(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        view = gen.get_view_2d(0, 0, 4, 4)
        assert view.shape == (16,)  # 4×4 展平

    def test_view_coverage(self):
        """所有视野拼起来 = 完整网格。"""
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        patch_h, patch_w = 4, 4

        full = gen.get_frame()
        for r in range(2):
            for c in range(2):
                view = gen.get_view_2d(r, c, patch_h, patch_w)
                patch = view.reshape(patch_h, patch_w)
                expected = full[r * patch_h:(r + 1) * patch_h,
                               c * patch_w:(c + 1) * patch_w]
                assert torch.equal(patch, expected)

    def test_view_continuous_values(self):
        """视野包含连续值而非二值。"""
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        view = gen.get_view_2d(0, 0, 4, 4)
        unique = torch.unique(view)
        assert len(unique) > 2, "视野应含连续值，非二值"


class TestHeatDiffusionEnvironment:
    """环境漂移测试。"""

    def test_set_diffusion_params_alpha(self):
        """修改 alpha 影响扩散速率。"""
        gen = HeatDiffusionGenerator(height=8, width=8, alpha=0.25)
        gen.reset(seed=42, initial_condition="step")
        frame_before = gen.get_frame().clone()
        gen.step()
        diff_fast = (gen.get_frame() - frame_before).abs().sum().item()

        gen.set_diffusion_params(alpha=0.05)
        gen.reset(seed=42, initial_condition="step")
        frame_before = gen.get_frame().clone()
        gen.step()
        diff_slow = (gen.get_frame() - frame_before).abs().sum().item()

        assert diff_fast > diff_slow, "更高 alpha 应产生更大变化"

    def test_set_diffusion_params_boundary(self):
        """修改边界条件改变行为。"""
        gen = HeatDiffusionGenerator(height=8, width=8, boundary="dirichlet",
                                      boundary_value=0.0)
        gen.reset(seed=42, initial_condition="step")
        for _ in range(100):
            gen.step()
        dirichlet_energy = gen.get_frame().sum().item()

        gen.set_diffusion_params(boundary="neumann")
        gen.reset(seed=42, initial_condition="step")
        for _ in range(100):
            gen.step()
        neumann_energy = gen.get_frame().sum().item()

        # Dirichlet=0 会吸收能量，Neumann 守恒
        assert neumann_energy > dirichlet_energy

    def test_set_diffusion_params_cfl_check(self):
        """修改参数后仍检查 CFL。"""
        gen = HeatDiffusionGenerator(height=8, width=8, alpha=0.1)
        with pytest.raises(ValueError, match="CFL"):
            gen.set_diffusion_params(alpha=1.0)

    def test_sequence_shape(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        seq = gen.generate_sequence(10)
        assert seq.shape == (11, 8, 8)

    def test_sequence_deterministic(self):
        gen = HeatDiffusionGenerator(height=8, width=8)
        gen.reset(seed=42)
        seq1 = gen.generate_sequence(10)

        gen.reset(seed=42)
        seq2 = gen.generate_sequence(10)
        assert torch.equal(seq1, seq2)
