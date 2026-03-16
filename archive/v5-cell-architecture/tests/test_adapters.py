"""测试数据适配器 — spec §8"""
import torch
import pytest
from src.adapters.image import ImageAdapter
from src.adapters.sequence import SequenceAdapter
from src.receptor import ObservationFrame


class TestImageAdapter:
    def test_mnist_flatten(self):
        """MNIST 28×28 → 784 + 10 one-hot — spec §8.4"""
        adapter = ImageAdapter(num_classes=10)
        img = torch.randn(28, 28)
        frame = adapter.to_frame(img, label=3, timestamp=0)
        assert frame.raw.shape == (794,)  # 784 + 10

    def test_inference_mode(self):
        """推理时标签区域为零 — spec §8.4"""
        adapter = ImageAdapter(num_classes=10)
        img = torch.randn(28, 28)
        frame = adapter.to_frame(img, label=None, timestamp=0)
        assert frame.raw[-10:].sum() == 0

    def test_cifar10_flatten(self):
        adapter = ImageAdapter(num_classes=10)
        img = torch.randn(3, 32, 32)
        frame = adapter.to_frame(img, label=5, timestamp=0)
        assert frame.raw.shape == (3082,)  # 3072 + 10


class TestSequenceAdapter:
    def test_1d_passthrough(self):
        adapter = SequenceAdapter()
        data = torch.randn(100)
        frame = adapter.to_frame(data, timestamp=0)
        assert frame.raw.shape == (100,)
