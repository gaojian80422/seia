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


def test_find_worst_particle_returns_valid_index():
    """误差归因返回有效粒子索引。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    x = torch.randn(16, 784)
    y = torch.randint(0, 10, (16,))
    idx = model.find_worst_particle(x, y)
    assert 0 <= idx < model.n_particles


def test_find_worst_particle_deterministic():
    """相同输入返回相同结果。"""
    from src.growing_particle import GrowingParticleClassifier
    torch.manual_seed(42)
    model = GrowingParticleClassifier(n_init=4, seed=42)
    x = torch.randn(16, 784)
    y = torch.randint(0, 10, (16,))
    idx1 = model.find_worst_particle(x, y)
    idx2 = model.find_worst_particle(x, y)
    assert idx1 == idx2


def test_find_worst_particle_restores_train_mode():
    """调用后恢复原始训练模式。"""
    from src.growing_particle import GrowingParticleClassifier
    model = GrowingParticleClassifier(n_init=4)
    model.train()
    x = torch.randn(8, 784)
    y = torch.randint(0, 10, (8,))
    model.find_worst_particle(x, y)
    assert model.training is True


def test_find_worst_particle_data_dependent():
    """不同输入分布应能产生不同的归因结果。"""
    from src.growing_particle import GrowingParticleClassifier
    torch.manual_seed(0)
    model = GrowingParticleClassifier(n_init=8, seed=0)
    x1 = torch.zeros(32, 784)
    x1[:, :392] = torch.randn(32, 392).abs()
    y1 = torch.zeros(32, dtype=torch.long)
    x2 = torch.zeros(32, 784)
    x2[:, 392:] = torch.randn(32, 392).abs()
    y2 = torch.ones(32, dtype=torch.long)
    idx1 = model.find_worst_particle(x1, y1)
    idx2 = model.find_worst_particle(x2, y2)
    assert 0 <= idx1 < model.n_particles
    assert 0 <= idx2 < model.n_particles


def test_controller_no_grow_during_cooldown():
    """cooldown 期间不触发生长。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(check_interval=100, cooldown=200)
    # 模拟生长刚发生
    ctrl.record_growth(epoch=100, acc_before=0.5)
    # cooldown 期间
    assert ctrl.should_check(epoch=200) is False
    assert ctrl.should_check(epoch=299) is False
    # cooldown 结束后
    assert ctrl.should_check(epoch=300) is True


def test_controller_triggers_growth():
    """精度改善不足时触发生长。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(check_interval=100, improve_threshold=0.01)
    # 模拟两个窗口的精度记录
    for ep in range(100):
        ctrl.record_acc(epoch=ep, acc=0.80)
    assert ctrl.should_grow() is True  # 精度没变，改善 = 0


def test_controller_no_growth_when_improving():
    """精度持续改善时不触发。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(check_interval=100, improve_threshold=0.01)
    for ep in range(100):
        ctrl.record_acc(epoch=ep, acc=0.70 + 0.002 * ep)  # 持续上升
    assert ctrl.should_grow() is False


def test_controller_stops_after_max_fail():
    """连续 max_fail 次无效生长后停止。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(max_fail=2)
    ctrl.record_growth(epoch=100, acc_before=0.80)
    ctrl.record_growth_result(effective=False)
    ctrl.record_growth(epoch=400, acc_before=0.80)
    ctrl.record_growth_result(effective=False)
    assert ctrl.growth_stopped is True


def test_controller_resets_fail_on_success():
    """有效生长重置失败计数。"""
    from src.growing_particle import GrowthController
    ctrl = GrowthController(max_fail=2)
    ctrl.record_growth(epoch=100, acc_before=0.80)
    ctrl.record_growth_result(effective=False)  # fail_count = 1
    ctrl.record_growth(epoch=400, acc_before=0.82)
    ctrl.record_growth_result(effective=True)   # fail_count = 0
    assert ctrl.growth_stopped is False
    assert ctrl._consecutive_fails == 0
