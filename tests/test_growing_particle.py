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


def test_grow_increases_particle_count():
    """grow() 后粒子数 +1。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    old_n = model.n_particles
    model.grow(parent_idx=0)
    assert model.n_particles == old_n + 1
    assert model.positions.shape == (old_n + 1, 2)
    assert model.particle_embed.shape == (old_n + 1, model.d_hidden)


def test_grow_near_parent():
    """新粒子位置在父粒子附近（距离 < 0.3）。"""
    from src.growing_particle import GrowingParticleClassifier
    torch.manual_seed(42)
    model = GrowingParticleClassifier(n_init=4, seed=42)
    parent_pos = model.positions[1].detach().clone()
    model.grow(parent_idx=1)
    new_pos = model.positions[-1].detach()
    dist = torch.norm(new_pos - parent_pos).item()
    assert dist < 0.3, f"新粒子距父粒子 {dist:.3f}，应 < 0.3"


def test_grow_preserves_forward():
    """生长后 forward 仍然工作，输出维度正确。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    model.grow(parent_idx=0)
    model.grow(parent_idx=1)
    x = torch.randn(2, 784)
    y = model(x)
    assert y.shape == (2, 10)


def test_grow_records_history():
    """生长事件被记录。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    model.grow(parent_idx=2, epoch=100)
    assert len(model.growth_history) == 1
    assert model.growth_history[0]['parent_idx'] == 2
    assert model.growth_history[0]['epoch'] == 100
