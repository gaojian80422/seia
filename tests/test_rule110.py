"""
Rule 110 数据生成器测试。

验证 Rule 110 细胞自动机的正确性。
"""
import torch
import pytest
from src.data import Rule110Generator


class TestRule110Basic:
    """基本规则验证。"""

    def test_rule_table(self):
        """Rule 110 = 01101110：查找表正确。"""
        gen = Rule110Generator(width=8)
        # 110 的二进制 = 01101110
        # index: 7  6  5  4  3  2  1  0
        # value: 0  1  1  0  1  1  1  0
        expected = [0, 1, 1, 1, 0, 1, 1, 0]
        assert gen.RULE_TABLE == expected

    def test_initial_state(self):
        """初始状态：中间位置为 1，其余为 0。"""
        gen = Rule110Generator(width=8)
        state = gen.get_frame()
        assert state.shape == (8,)
        assert state[4] == 1.0  # 中间
        assert state.sum() == 1.0

    def test_single_step(self):
        """单步演化：从已知状态验证。"""
        gen = Rule110Generator(width=8, boundary="zero")
        # 手动设置初始状态 [0,0,0,1,0,0,0,0]
        init = torch.zeros(8)
        init[3] = 1.0
        gen.reset(init)
        current, next_frame = gen.step()

        # 邻域 (0,1,0)→1, (1,0,0)→0, 其余 (0,0,0)→0, (0,0,1)→1
        # pos 0: (0,0,0)→0
        # pos 1: (0,0,0)→0
        # pos 2: (0,0,1)→1
        # pos 3: (0,1,0)→1
        # pos 4: (1,0,0)→0
        # pos 5: (0,0,0)→0
        # pos 6: (0,0,0)→0
        # pos 7: (0,0,0)→0
        expected = torch.tensor([0, 0, 1, 1, 0, 0, 0, 0], dtype=torch.float)
        assert torch.equal(next_frame, expected)

    def test_wrap_boundary(self):
        """周期边界条件正确。"""
        gen = Rule110Generator(width=4, boundary="wrap")
        # [0,0,1,0]
        init = torch.tensor([0, 0, 1, 0], dtype=torch.float)
        gen.reset(init)
        _, next_frame = gen.step()
        # pos 0: left=state[3]=0, center=0, right=0 → 0
        # pos 1: left=0, center=0, right=1 → 1
        # pos 2: left=0, center=1, right=0 → 1
        # pos 3: left=1, center=0, right=state[0]=0 → 0  (100→0)
        expected = torch.tensor([0, 1, 1, 0], dtype=torch.float)
        assert torch.equal(next_frame, expected)

    def test_frame_is_binary(self):
        """所有帧都是二进制的。"""
        gen = Rule110Generator(width=16)
        seq = gen.generate_sequence(20)
        assert ((seq == 0) | (seq == 1)).all()


class TestRule110Sequence:
    """序列生成验证。"""

    def test_sequence_shape(self):
        """generate_sequence 返回正确形状。"""
        gen = Rule110Generator(width=16)
        seq = gen.generate_sequence(10)
        assert seq.shape == (11, 16)  # 初始 + 10 步

    def test_sequence_deterministic(self):
        """相同初始条件产生相同序列。"""
        gen1 = Rule110Generator(width=16)
        gen2 = Rule110Generator(width=16)
        seq1 = gen1.generate_sequence(20)
        seq2 = gen2.generate_sequence(20)
        assert torch.equal(seq1, seq2)

    def test_step_consistent_with_sequence(self):
        """step() 逐步结果与 generate_sequence 一致。"""
        gen = Rule110Generator(width=16)
        seq = gen.generate_sequence(5)

        gen.reset()
        for t in range(5):
            current, _ = gen.step()
            assert torch.equal(current, seq[t])

    def test_nontrivial_evolution(self):
        """Rule 110 从单点产生非平凡演化（不全零也不全一）。"""
        gen = Rule110Generator(width=32)
        seq = gen.generate_sequence(30)

        # 非平凡：后续帧不应全零
        nonzero_rows = (seq.sum(dim=1) > 0).sum()
        assert nonzero_rows > 20  # 至少大部分行是非零的

        # 且不是固定点：不同行之间应有变化
        unique_rows = len(set(tuple(row.tolist()) for row in seq))
        assert unique_rows > 5


class TestRule110View:
    """视野切分测试（详见 spec §14.6.1）。"""

    def test_view_coverage(self):
        """不重叠视野覆盖完整输入。"""
        gen = Rule110Generator(width=16)
        gen.reset()
        view_width = 8  # 两个节点各看 8 格

        view_0 = gen.get_view(0, view_width)
        view_1 = gen.get_view(1, view_width)

        # 拼接应等于完整状态
        full = torch.cat([view_0, view_1])
        assert torch.equal(full, gen.get_frame())

    def test_view_shape(self):
        """视野形状正确。"""
        gen = Rule110Generator(width=16)
        view = gen.get_view(0, 8)
        assert view.shape == (8,)

    def test_view_non_overlap(self):
        """视野不重叠。"""
        gen = Rule110Generator(width=32)
        # 模拟 4 个节点各看 8 格
        views = [gen.get_view(i, 8) for i in range(4)]
        full = torch.cat(views)
        assert torch.equal(full, gen.get_frame())

    def test_reset_custom_state(self):
        """自定义初始状态重置。"""
        gen = Rule110Generator(width=8)
        custom = torch.ones(8)
        gen.reset(custom)
        assert torch.equal(gen.get_frame(), custom)
