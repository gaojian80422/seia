"""测试 Receptor 和 ObservationFrame — spec §8"""
import torch
import pytest
from src.receptor import Receptor, ObservationFrame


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
