"""
Game of Life 数据生成器测试。
"""
import torch
import pytest

from src.data import GameOfLifeGenerator


class TestGameOfLifeBasic:
    """基本功能测试。"""

    def test_initial_state_shape(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        frame = gen.get_frame()
        assert frame.shape == (8, 8)

    def test_initial_state_binary(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        frame = gen.get_frame()
        unique = torch.unique(frame)
        assert all(v in [0.0, 1.0] for v in unique.tolist())

    def test_step_returns_current_and_next(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        current, next_frame = gen.step()
        assert current.shape == (8, 8)
        assert next_frame.shape == (8, 8)
        # current 和 next 不必相同（除非特殊初始条件）
        # 但 next 应该是二值的
        assert all(v in [0.0, 1.0] for v in torch.unique(next_frame).tolist())

    def test_deterministic_with_seed(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        _, frame1 = gen.step()

        gen.reset(seed=42)
        _, frame2 = gen.step()

        assert torch.equal(frame1, frame2)

    def test_step_changes_state(self):
        gen = GameOfLifeGenerator(height=16, width=16)
        gen.reset(seed=42)
        frame0 = gen.get_frame()
        gen.step()
        frame1 = gen.get_frame()
        # 大网格随机初始状态极不可能保持不变
        assert not torch.equal(frame0, frame1)


class TestGameOfLifeRules:
    """B3/S23 规则验证。"""

    def test_blinker_oscillation(self):
        """闪光灯（blinker）周期 2 振荡。"""
        gen = GameOfLifeGenerator(height=5, width=5)
        # 水平闪光灯：中间行 3 个活细胞
        state = torch.zeros(5, 5)
        state[2, 1:4] = 1.0  # (2,1), (2,2), (2,3)
        gen.reset(initial_state=state)

        gen.step()
        frame1 = gen.get_frame()
        # 应变为垂直
        assert frame1[1, 2] == 1.0
        assert frame1[2, 2] == 1.0
        assert frame1[3, 2] == 1.0
        assert frame1[2, 1] == 0.0
        assert frame1[2, 3] == 0.0

        gen.step()
        frame2 = gen.get_frame()
        # 应回到水平
        assert torch.equal(frame2, state)

    def test_block_stable(self):
        """方块（block）静物，不变化。"""
        gen = GameOfLifeGenerator(height=6, width=6)
        state = torch.zeros(6, 6)
        state[1:3, 1:3] = 1.0  # 2×2 方块
        gen.reset(initial_state=state)

        gen.step()
        assert torch.equal(gen.get_frame(), state)

    def test_death_by_overcrowding(self):
        """过度拥挤死亡（>3 邻居）。"""
        gen = GameOfLifeGenerator(height=5, width=5, boundary="zero")
        state = torch.zeros(5, 5)
        # 十字形：中心有 4 邻居，应该死亡
        state[2, 2] = 1.0
        state[1, 2] = 1.0
        state[3, 2] = 1.0
        state[2, 1] = 1.0
        state[2, 3] = 1.0
        gen.reset(initial_state=state)

        gen.step()
        frame = gen.get_frame()
        # 中心应死亡（4 邻居 > 3）
        assert frame[2, 2] == 0.0

    def test_birth_with_three_neighbors(self):
        """恰好 3 邻居 → 新生。"""
        gen = GameOfLifeGenerator(height=5, width=5, boundary="zero")
        state = torch.zeros(5, 5)
        state[1, 1] = 1.0
        state[1, 2] = 1.0
        state[2, 1] = 1.0
        # (2,2) 有 3 个活邻居，应新生
        gen.reset(initial_state=state)

        gen.step()
        assert gen.get_frame()[2, 2] == 1.0


class TestGameOfLifeView:
    """2D 视野测试。"""

    def test_view_shape(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        view = gen.get_view_2d(0, 0, 4, 4)
        assert view.shape == (16,)  # 4×4 展平

    def test_view_coverage(self):
        """所有视野拼起来 = 完整网格。"""
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        patch_h, patch_w = 4, 4

        views = []
        for r in range(2):
            for c in range(2):
                views.append(gen.get_view_2d(r, c, patch_h, patch_w))

        # 拼回 2D
        full = gen.get_frame()
        for r in range(2):
            for c in range(2):
                view = views[r * 2 + c]
                patch = view.reshape(patch_h, patch_w)
                expected = full[r * patch_h:(r + 1) * patch_h, c * patch_w:(c + 1) * patch_w]
                assert torch.equal(patch, expected)

    def test_view_non_overlap(self):
        """相邻视野不重叠。"""
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        v00 = gen.get_view_2d(0, 0, 4, 4)
        v01 = gen.get_view_2d(0, 1, 4, 4)
        # 不同视野不应完全相同（概率极低）
        # 更重要的是位置不同
        # 验证它们来自不同区域
        full = gen.get_frame()
        assert torch.equal(v00, full[0:4, 0:4].reshape(-1))
        assert torch.equal(v01, full[0:4, 4:8].reshape(-1))


class TestGameOfLifeSequence:
    """序列生成测试。"""

    def test_sequence_shape(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        seq = gen.generate_sequence(10)
        assert seq.shape == (11, 8, 8)

    def test_sequence_deterministic(self):
        gen = GameOfLifeGenerator(height=8, width=8)
        gen.reset(seed=42)
        seq1 = gen.generate_sequence(10)

        gen.reset(seed=42)
        seq2 = gen.generate_sequence(10)
        assert torch.equal(seq1, seq2)

    def test_wrap_boundary(self):
        """环面边界：边缘细胞的邻居包含对面边缘。"""
        gen = GameOfLifeGenerator(height=5, width=5, boundary="wrap")
        # 在边界放置细胞，验证环绕
        state = torch.zeros(5, 5)
        state[0, 0] = 1.0
        state[0, 4] = 1.0  # 水平环绕邻居
        state[4, 0] = 1.0  # 垂直环绕邻居
        gen.reset(initial_state=state)

        gen.step()
        frame = gen.get_frame()
        # (4, 4) 有 3 个活邻居 (0,0), (0,4), (4,0)，应新生
        assert frame[4, 4] == 1.0
