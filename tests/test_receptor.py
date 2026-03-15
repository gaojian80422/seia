"""测试 Receptor 和 ObservationFrame — spec §8"""
import torch
import pytest
from src.receptor import Receptor, ObservationFrame, allocate_receptors


class TestObservationFrame:
    def test_creation(self):
        frame = ObservationFrame(raw=torch.randn(100), timestamp=0)
        assert frame.raw.shape == (100,)
        assert frame.timestamp == 0


class TestReceptor:
    def test_full_coverage(self):
        """种子 Cell 覆盖全量输入 — spec §8.2"""
        r = Receptor(offset=0, length=100, stride=1)
        obs = ObservationFrame(raw=torch.arange(100, dtype=torch.float), timestamp=0)
        extracted = r.extract(obs)
        assert extracted.shape == (100,)
        assert torch.allclose(extracted, obs.raw)

    def test_strided_extraction(self):
        """stride>1 降分辨率 — spec §8.2"""
        r = Receptor(offset=0, length=5, stride=2)
        obs = ObservationFrame(raw=torch.arange(10, dtype=torch.float), timestamp=0)
        extracted = r.extract(obs)
        assert extracted.shape == (5,)
        assert torch.allclose(extracted, torch.tensor([0., 2., 4., 6., 8.]))

    def test_offset_extraction(self):
        r = Receptor(offset=3, length=4, stride=1)
        obs = ObservationFrame(raw=torch.arange(10, dtype=torch.float), timestamp=0)
        extracted = r.extract(obs)
        assert torch.allclose(extracted, torch.tensor([3., 4., 5., 6.]))

    def test_output_dim(self):
        r = Receptor(offset=0, length=50, stride=2)
        assert r.output_dim == 50

    def test_split_stride_gt1(self):
        """EXPAND 分裂 stride>1 — spec §5.6 情况 A"""
        r = Receptor(offset=0, length=10, stride=4)
        mother, child = r.split()
        assert mother.stride == 2  # stride 减半
        assert child.stride == 2
        assert mother.length == 5
        assert child.length == 5
        assert child.offset == mother.offset + 5 * 2  # 紧接母体

    def test_split_stride_1(self):
        """EXPAND 分裂 stride=1 — spec §5.6 情况 B"""
        r = Receptor(offset=0, length=10, stride=1)
        mother, child = r.split()
        assert mother.stride == 1
        assert child.stride == 1
        assert mother.length == 5
        assert child.length == 5
        assert child.offset == 5

    def test_split_odd_length(self):
        r = Receptor(offset=0, length=7, stride=1)
        mother, child = r.split()
        assert mother.length == 3
        assert child.length == 4
        assert mother.length + child.length == 7


class TestAllocateReceptors:
    """测试 allocate_receptors 定向感受野分配 — spec §5.6"""

    def test_allocate_receptors_single_child(self):
        """单子代：母体和子代都有有效 length"""
        mother = Receptor(0, 32, 1)
        error_profile = [1.0] * 32
        new_mother, children = allocate_receptors(mother, error_profile, n_children=1)
        assert len(children) == 1
        assert new_mother.length > 0
        assert children[0].length > 0

    def test_allocate_receptors_multiple(self):
        """多子代：每个子代都有有效 length"""
        mother = Receptor(0, 64, 1)
        error_profile = [1.0] * 64
        new_mother, children = allocate_receptors(mother, error_profile, n_children=3)
        assert len(children) == 3
        for c in children:
            assert c.length > 0

    def test_allocate_receptors_overlap(self):
        """相邻子代感受野有重叠"""
        mother = Receptor(0, 64, 1)
        error_profile = [1.0] * 64
        new_mother, children = allocate_receptors(mother, error_profile, n_children=3)
        # 相邻子代有重叠：前一个 offset + length > 后一个 offset
        for i in range(len(children) - 1):
            c1_end = children[i].offset + children[i].length
            c2_start = children[i + 1].offset
            assert c1_end > c2_start, (
                f"子代 {i} (end={c1_end}) 与子代 {i+1} (start={c2_start}) 无重叠"
            )

    def test_allocate_receptors_zero_children(self):
        """0 子代：返回原母体和空列表"""
        mother = Receptor(5, 20, 2)
        error_profile = [1.0] * 20
        new_mother, children = allocate_receptors(mother, error_profile, n_children=0)
        assert children == []
        assert new_mother.offset == mother.offset
        assert new_mother.length == mother.length

    def test_allocate_receptors_no_zero_length(self):
        """所有产生的感受器 length 均大于 0"""
        mother = Receptor(0, 16, 1)
        error_profile = [float(i + 1) for i in range(16)]
        new_mother, children = allocate_receptors(mother, error_profile, n_children=3)
        assert new_mother.length > 0
        for c in children:
            assert c.length > 0, f"子代感受器 length=0，offset={c.offset}"

    def test_allocate_receptors_stride_preserved(self):
        """子代感受器继承母体的 stride"""
        mother = Receptor(0, 32, 2)
        error_profile = [1.0] * 32
        new_mother, children = allocate_receptors(mother, error_profile, n_children=2)
        assert new_mother.stride == 2
        for c in children:
            assert c.stride == 2
