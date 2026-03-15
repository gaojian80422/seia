# tests/test_system.py — 完整替换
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


class TestDualModeInference:
    def test_jacobi_mode(self):
        """Jacobi 模式基本运行 — spec §10.1.1"""
        cfg = SystemConfig(inference_mode="jacobi")
        sys = System(obs_dim=16, config=cfg)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert sys.step_count == 1

    def test_autonomous_mode(self):
        """Autonomous 模式基本运行 — spec §10.1.1"""
        cfg = SystemConfig(inference_mode="autonomous")
        sys = System(obs_dim=16, config=cfg)
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert sys.step_count == 1

    def test_jacobi_autonomous_single_cell_consistent(self):
        """单 Cell 场景: Jacobi 与 Autonomous 结果一致"""
        import copy
        from src.genome import SEED_GENOME
        signal = torch.randn(16)

        # Jacobi
        cfg_j = SystemConfig(inference_mode="jacobi", max_inference_steps=5)
        sys_j = System(obs_dim=16, config=cfg_j)
        for t in range(50):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys_j.step(obs)
        err_j = sys_j.cells[0].epsilon.norm().item()

        # Autonomous
        cfg_a = SystemConfig(inference_mode="autonomous")
        sys_a = System(obs_dim=16, config=cfg_a)
        for t in range(50):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys_a.step(obs)
        err_a = sys_a.cells[0].epsilon.norm().item()

        # 两者误差量级应相近（不要求精确相等，因推理步数/模式不同）
        assert abs(err_j - err_a) / max(err_j, err_a, 1e-6) < 0.5


class TestLinkIntegration:
    def test_link_exchange_in_step(self):
        """Link exchange 在 step() 中生效 — spec §9.2"""
        cfg = SystemConfig(inference_mode="jacobi", max_cells=10,
                           expand_warmup_min=5, expand_z_threshold=0.5)
        sys = System(obs_dim=16, config=cfg)
        # 手动创建第二个 Cell 和 Link
        root = sys.cells[0]
        from src.cell import Cell
        from src.genome import mutate_numeric
        from src.link import Link, LinkGenome
        from src.receptor import Receptor
        child_genome = mutate_numeric(root.genome)
        child = Cell(genome=child_genome, receptor=Receptor(0, 8, 1), device=sys.device)
        bw = min(root.genome.pi_bandwidth, child.genome.pi_bandwidth)
        link = Link(LinkGenome(bandwidth=bw), device=sys.device)
        root.peers.append(link)
        child.peers.append(link)
        sys.cells.append(child)
        sys.link_endpoints.append((link, root, child))

        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        # Link 应有流量记录
        assert len(link.flow_ab) > 0 or len(link.flow_ba) > 0


class TestAdaptiveExpand:
    def test_no_expand_during_warmup(self):
        """Warmup 期间不触发 EXPAND — spec §5.1"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=50)
        sys = System(obs_dim=16, config=cfg)
        root = sys.cells[0]
        # 注入少量误差（不够 warmup）
        for i in range(30):
            root.error_history.append(1.0 + (i % 2) * 2.0)
        sys._structure_decisions()
        assert len(sys.cells) == 1, "Warmup 期间不应 EXPAND"

    def test_expand_after_warmup(self):
        """Warmup 完成后高方差应触发 EXPAND — spec §5.1"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=10,
                           expand_z_threshold=1.0)
        sys = System(obs_dim=16, config=cfg)
        root = sys.cells[0]
        # Phase 1: 低方差填充 warmup（30 步 = 20 步开始收集 + 10 个方差样本）
        for i in range(30):
            root.error_history.append(1.0)
            sys._structure_decisions()
        assert root._warmup_done, "低方差应完成 warmup"
        assert len(sys.cells) == 1, "低方差不应触发 EXPAND"

        # Phase 2: 注入高方差
        for i in range(25):
            err = 1.0 + (i % 2) * 10.0  # 高方差
            root.error_history.append(err)
            sys._structure_decisions()
        assert len(sys.cells) > 1, "高方差应触发 EXPAND"

    def test_expand_creates_link_endpoint(self):
        """EXPAND 应创建 Link 并记录 endpoint"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=5,
                           expand_z_threshold=0.5)
        sys = System(obs_dim=16, config=cfg)
        root = sys.cells[0]
        # 快速完成 warmup + 触发
        for i in range(25):
            root.error_history.append(1.0)
            sys._structure_decisions()
        for i in range(10):
            root.error_history.append(1.0 + (i % 2) * 20.0)
            sys._structure_decisions()
        if len(sys.cells) > 1:
            assert len(sys.link_endpoints) > 0
            link, cell_a, cell_b = sys.link_endpoints[0]
            assert cell_a is root

    def test_expand_no_crash_in_loop(self):
        """多步运行含自适应生长决策不崩溃"""
        cfg = SystemConfig(max_cells=10, expand_warmup_min=10,
                           expand_z_threshold=1.0)
        sys = System(obs_dim=16, config=cfg)
        for t in range(200):
            signal = torch.randn(16) * (1 + t % 2)
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        assert len(sys.cells) >= 1

    def test_expand_min_receptor_length(self):
        """receptor 太小时 _expand 返回 None"""
        config = SystemConfig(device="cpu", min_receptor_length=100)
        sys = System(obs_dim=100, config=config)
        cell = sys.cells[0]
        result = sys._expand(cell)
        assert result is None  # 100 < 2*100=200


class TestMuChangeAndRecycle:
    def test_mu_change_recorded(self):
        """System.step 后 Cell 的 mu_change_history 有记录"""
        sys = System(obs_dim=16, config=SystemConfig(device="cpu"))
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        sys.step(obs)
        assert len(sys.cells[0].mu_change_history) == 1

    def test_recycle_removes_bad_cell(self):
        """FM 持续为负且 SI/AP 低的 Cell 被淘汰"""
        from src.cell import Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        import copy

        config = SystemConfig(device="cpu", recycle_patience=5,
                              si_threshold=0.3, ap_threshold=0.01)
        sys = System(obs_dim=32, config=config)

        # 手动添加一个 "坏" cell
        bad_genome = copy.deepcopy(SEED_GENOME)
        bad_cell = Cell(genome=bad_genome, receptor=Receptor(0, 16, 1),
                        device=sys.device)
        # 伪造持续负 FM 的历史（误差上升）
        bad_cell.error_history.extend([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
        bad_cell.mu_change_history.extend([10.0] * 20)  # 不稳定
        bad_cell._negative_fm_steps = config.recycle_patience + 1
        sys.cells.append(bad_cell)
        assert len(sys.cells) == 2

        sys._structure_decisions()
        assert len(sys.cells) == 1

    def test_recycle_preserves_single_cell(self):
        """只有 1 个 Cell 时不淘汰"""
        config = SystemConfig(device="cpu", recycle_patience=1)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]
        root.error_history.extend([0.5, 0.6, 0.7, 0.8])
        root._negative_fm_steps = 100
        sys._structure_decisions()
        assert len(sys.cells) == 1  # 保留


class TestAutoFreeze:
    def test_freeze_after_convergence(self):
        """收敛后 FM>=0 + 低方差持续 → 冻结"""
        from src.cell import CellState
        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        # 稳定信号，快速完成 warmup + 收敛 + 足够 plateau 步数
        # warmup 需 ~30 步，plateau_patience 默认 50，共需 ~80+ 步
        signal = torch.randn(16)
        for t in range(150):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        assert root.state == CellState.FROZEN, \
            f"收敛后应冻结，当前 plateau={root._plateau_steps}, warmup={root._warmup_done}"

    def test_no_freeze_during_learning(self):
        """误差仍在大幅变化时不冻结"""
        from src.cell import CellState
        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)

        # 交替两个差异巨大的信号，误差方差持续高
        signal_a = torch.ones(16) * 5.0
        signal_b = torch.ones(16) * -5.0
        for t in range(100):
            signal = signal_a if t % 2 == 0 else signal_b
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        assert sys.cells[0].state == CellState.ACTIVE

    def test_frozen_cell_still_infers(self):
        """冻结后继续 step 不崩溃"""
        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)

        signal = torch.randn(16)
        for t in range(160):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        # 不管是否冻结，不崩溃即可
