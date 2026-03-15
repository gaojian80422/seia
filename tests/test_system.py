"""测试 System 运行循环 — spec §10, §5"""
import torch
import pytest
from src.system import System
from src.config import SystemConfig
from src.receptor import ObservationFrame


class TestSystemCreation:
    def test_seed_system(self):
        """系统从种子 Cell 开始 — spec §5.2"""
        sys = System(obs_dim=16)
        assert len(sys.cells) == 1
        assert sys.step_count == 0

    def test_custom_config(self):
        cfg = SystemConfig(meta_enabled=False, max_cells=10)
        sys = System(obs_dim=16, config=cfg)
        assert sys.config.meta_enabled is False


class TestRunLoop:
    def test_single_step(self):
        """单步运行不崩溃 — spec §10.1"""
        sys = System(obs_dim=16)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert sys.step_count == 1

    def test_multi_step_reduces_error(self):
        """多步运行应降低预测误差"""
        sys = System(obs_dim=16)
        signal = torch.randn(16)
        errors = []
        for t in range(100):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
            root = sys.cells[0]
            errors.append(root.epsilon.norm().item())
        assert errors[-1] < errors[0]


class TestGrowthSignals:
    def test_expand_direct(self):
        """直接测试 EXPAND 分裂机制 — spec §5.1"""
        sys = System(obs_dim=16, config=SystemConfig(max_cells=10))
        root = sys.cells[0]
        # 注入高方差误差历史，确保触发条件满足
        for i in range(60):
            err = 1.0 + (i % 2) * 2.0  # 交替 1.0 和 3.0
            root.error_history.append(err)
        initial_count = len(sys.cells)
        sys._structure_decisions()
        assert len(sys.cells) > initial_count, "高方差误差应触发 EXPAND"

    def test_expand_no_crash_in_loop(self):
        """多步运行含生长决策不崩溃"""
        sys = System(obs_dim=16, config=SystemConfig(max_cells=10))
        for t in range(200):
            signal = torch.randn(16) * (1 + t % 2)
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        assert len(sys.cells) >= 1
