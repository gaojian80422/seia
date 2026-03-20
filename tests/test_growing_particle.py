"""GrowingParticleClassifier 单元测试"""
import torch
import pytest


def test_forward_shape():
    """初始 N=4 粒子，输入 batch=8, d_in=784，输出 (8, 10)。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(d_in=784, n_classes=10, n_init=4, d_hidden=16)
    x = torch.randn(8, 784)
    y = model(x)
    assert y.shape == (8, 10)


def test_initial_particle_count():
    """初始粒子数 = n_init。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    assert model.n_particles == 4


def test_positions_are_learnable():
    """位置参数有梯度。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    x = torch.randn(2, 784)
    y = model(x)
    y.sum().backward()
    assert model.positions.grad is not None
