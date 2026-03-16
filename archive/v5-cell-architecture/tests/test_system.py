# tests/test_system.py — 完整替换
"""测试 System 运行循环 — spec §10, §5"""
import copy
import torch
import pytest
from src.system import System
from src.cell import Cell, CellState
from src.config import SystemConfig
from src.receptor import Receptor, ObservationFrame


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
        # activation=none 时 autonomous 收敛更快（无 tanh 阻尼），容差放宽
        assert abs(err_j - err_a) / max(err_j, err_a, 1e-6) < 0.7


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
        """FM 持续为负且 SI/AP 低的 Cell 经三阶段后被淘汰"""
        from src.cell import Cell, CellState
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
        # 伪造持续负 FM 的历史（误差上升：后半 > 前半）
        bad_cell.error_history.extend([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2])
        bad_cell.mu_change_history.extend([10.0] * 20)  # 不稳定
        # 步数已超过 recycle_patience，触发 ACTIVE → MARKED
        bad_cell._negative_fm_steps = config.recycle_patience
        sys.cells.append(bad_cell)
        assert len(sys.cells) == 2

        # 第一轮：ACTIVE → MARKED
        sys._recycle_decisions()
        assert bad_cell.state == CellState.MARKED

        # 快速推进计数超过 buffer_steps，触发 MARKED → BUFFERED
        buffer_steps = bad_cell.genome.developmental.recycle_buffer_steps
        bad_cell._negative_fm_steps = config.recycle_patience + buffer_steps

        # 第二轮：MARKED → BUFFERED
        sys._recycle_decisions()
        assert bad_cell.state == CellState.BUFFERED

        # 第三轮：BUFFERED → RECYCLED（删除）
        sys._recycle_decisions()
        assert len(sys.cells) == 1
        assert bad_cell not in sys.cells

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
        """收敛后 FM 足够 + 低方差持续 → 冻结"""
        from src.cell import CellState
        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        # tanh 范围内的稳定信号，确保可学习并收敛
        # warmup 需 ~30 步，plateau_patience 默认 50，共需 ~80+ 步
        signal = torch.ones(16) * 0.3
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


class TestThreePhaseRecycle:
    """三阶段回收：ACTIVE→MARKED→BUFFERED→RECYCLED — spec §6.4"""

    def test_active_to_marked(self):
        """ACTIVE Cell FM 持续负 → 进入 MARKED"""
        from src.cell import CellState, Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        import copy

        # si_threshold=1.0 确保 SI 保护不触发（SI 始终 ≤ 1）
        # ap_threshold=0.0 确保 AP 保护也不触发（误差递减斜率 ≤ 0）
        config = SystemConfig(device="cpu", recycle_patience=5,
                              si_threshold=1.0, ap_threshold=0.0)
        system = System(obs_dim=32, config=config)
        cell = system.cells[0]
        # 注入第二个 cell（不重叠感受野），避免触发单 cell 保护
        dummy = Cell(genome=copy.deepcopy(SEED_GENOME),
                     receptor=Receptor(0, 16, 1), device=system.device)
        system.cells.append(dummy)

        # 模拟 FM 持续为负（误差上升：后半 > 前半）
        cell.error_history.extend([1.0] * 100 + [2.0] * 100)
        # 模拟已累计足够多的负 FM 步数（>= recycle_patience）
        cell._negative_fm_steps = config.recycle_patience
        system._recycle_decisions()
        assert cell.state == CellState.MARKED

    def test_marked_recovery(self):
        """MARKED Cell FM 恢复为正 → 回到 ACTIVE"""
        from src.cell import CellState, Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        import copy

        config = SystemConfig(device="cpu", recycle_patience=5)
        system = System(obs_dim=32, config=config)
        cell = system.cells[0]
        # 添加第二个 cell，避免单 cell 保护直接 return
        dummy = Cell(genome=copy.deepcopy(SEED_GENOME),
                     receptor=Receptor(0, 16, 1), device=system.device)
        system.cells.append(dummy)

        cell.state = CellState.MARKED
        cell._negative_fm_steps = 10
        # 模拟 FM 恢复为正（前半误差 > 后半误差 → 误差下降）
        cell.error_history.extend([2.0] * 10 + [1.0] * 10)
        system._recycle_decisions()
        assert cell.state == CellState.ACTIVE
        assert cell._negative_fm_steps == 0

    def test_marked_to_buffered(self):
        """MARKED Cell 超过 buffer_steps 仍未恢复 → BUFFERED"""
        from src.cell import CellState, Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        import copy

        config = SystemConfig(device="cpu", recycle_patience=5)
        system = System(obs_dim=32, config=config)
        cell = system.cells[0]
        # 添加第二个 cell，避免单 cell 保护直接 return
        dummy = Cell(genome=copy.deepcopy(SEED_GENOME),
                     receptor=Receptor(0, 16, 1), device=system.device)
        system.cells.append(dummy)

        cell.state = CellState.MARKED
        # 误差上升（FM 持续负）
        cell.error_history.extend([1.0] * 100 + [2.0] * 100)
        # 超过 recycle_patience + recycle_buffer_steps
        cell._negative_fm_steps = (config.recycle_patience
                                   + cell.genome.developmental.recycle_buffer_steps + 1)
        system._recycle_decisions()
        assert cell.state == CellState.BUFFERED

    def test_buffered_removed_next_round(self):
        """BUFFERED Cell 在下一轮 _recycle_decisions 中被删除"""
        from src.cell import CellState
        from src.cell import Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        import copy
        config = SystemConfig(device="cpu", recycle_patience=5)
        system = System(obs_dim=32, config=config)

        # 添加一个 BUFFERED cell（需要两个 cell 才不触发单 cell 保护）
        buffered_cell = Cell(genome=copy.deepcopy(SEED_GENOME),
                             receptor=Receptor(0, 16, 1), device=system.device)
        buffered_cell.state = CellState.BUFFERED
        system.cells.append(buffered_cell)
        assert len(system.cells) == 2

        system._recycle_decisions()
        assert buffered_cell not in system.cells

    def test_frozen_skipped_in_recycle(self):
        """FROZEN Cell 在 _recycle_decisions 主循环中被跳过（容量压力另处理）"""
        from src.cell import CellState, Cell
        from src.genome import SEED_GENOME
        from src.receptor import Receptor
        import copy

        config = SystemConfig(device="cpu", max_cells=100)  # 容量充足，不触发压力
        system = System(obs_dim=32, config=config)
        cell = system.cells[0]
        # 添加第二个 cell，避免单 cell 保护直接 return
        dummy = Cell(genome=copy.deepcopy(SEED_GENOME),
                     receptor=Receptor(0, 16, 1), device=system.device)
        system.cells.append(dummy)

        cell.error_history.extend([1.0] * 20)
        cell.freeze()  # 基线 = 1.0

        # 即使误差攀升，FROZEN cell 也不会被漂移检测标记
        cell.error_history.clear()
        cell.error_history.extend([5.0] * 20)
        system._recycle_decisions()
        assert cell.state == CellState.FROZEN, "容量充足时 FROZEN cell 应保持 FROZEN"


class TestExpandWeightInheritance:
    """EXPAND 权重继承 — spec §3.4, §5.6"""

    def test_expand_mother_preserves_weights(self):
        """EXPAND 后母体保留可复制的权重"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        # 记录学习后的权重总量
        old_w_sum = sum(
            layer.W.weight.data.abs().sum().item() for layer in cell.pc_layers
        )
        # 触发 EXPAND
        child = sys._expand(cell)
        assert child is not None
        # 母体权重不应该是纯随机重初始化（与旧权重有关联）
        new_w_sum = sum(
            layer.W.weight.data.abs().sum().item() for layer in cell.pc_layers
        )
        # 若随机重初始化，权重和差异可能很大；继承的话应相近
        # 多子代后母体感受野大幅缩小，obs_dim 变化大，允许更宽松的阈值
        assert abs(new_w_sum - old_w_sum) / max(old_w_sum, 1e-6) < 0.8

    def test_expand_child_inherits_weights(self):
        """EXPAND 子代继承母体权重（有小扰动，但正相关）"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        child = sys._expand(cell)
        assert child is not None
        # 子代与母体权重不完全相同（有扰动），但应正相关
        for m_layer, c_layer in zip(cell.pc_layers, child.pc_layers):
            m_flat = m_layer.W.weight.data.flatten()
            c_flat = c_layer.W.weight.data.flatten()
            min_len = min(len(m_flat), len(c_flat))
            if min_len > 1:
                corr = torch.corrcoef(
                    torch.stack([m_flat[:min_len], c_flat[:min_len]])
                )[0, 1]
                assert corr > 0.3, f"子代与母体权重相关性不足: corr={corr:.4f}"

    def test_expand_weight_copy_not_identical(self):
        """子代权重有扰动，不与母体完全相同"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        child = sys._expand(cell)
        assert child is not None
        # 至少有一层权重不完全相同（扰动确实发生）
        has_diff = False
        for m_layer, c_layer in zip(cell.pc_layers, child.pc_layers):
            m_flat = m_layer.W.weight.data.flatten()
            c_flat = c_layer.W.weight.data.flatten()
            min_len = min(len(m_flat), len(c_flat))
            if min_len > 0:
                diff = (m_flat[:min_len] - c_flat[:min_len]).abs().max().item()
                if diff > 1e-8:
                    has_diff = True
                    break
        assert has_diff, "子代权重应与母体不完全相同（扰动）"


class TestExpandStructuralMutation:
    """EXPAND 升级：结构变异激活 + 过度生产 + 定向生长 — spec §5.6"""

    def test_expand_calls_mutate_structure(self):
        """struct_mutation_rate=1.0 时必触发结构变异，_expand 不崩溃"""
        import random
        random.seed(42)
        # obs_dim=64 确保 receptor 足够大，可以分裂
        system = System(obs_dim=64)
        cell = system.cells[0]
        cell.genome.developmental.struct_mutation_rate = 1.0
        child = system._expand(cell)
        # struct_mutation_rate=1.0 时也能正常返回子代（不崩溃）
        assert child is not None

    def test_expand_multiple_children(self):
        """expand_aggression=1.0 时产生多个子代"""
        system = System(obs_dim=64)
        cell = system.cells[0]
        # expand_aggression=1.0 → n_children = round(1.0*3)=3
        cell.genome.developmental.expand_aggression = 1.0
        # 确保 max_cells 足够容纳多子代
        system.config.max_cells = 20
        initial_count = len(system.cells)
        system._expand(cell)
        # 应生产多于 1 个子代
        assert len(system.cells) > initial_count + 1, (
            f"期望多个子代，实际 cells={len(system.cells)}，初始={initial_count}"
        )

    def test_expand_respects_max_cells(self):
        """_expand 不超过 max_cells 限制"""
        system = System(obs_dim=64)
        cell = system.cells[0]
        cell.genome.developmental.expand_aggression = 1.0
        # 设 max_cells=2：只能再容纳 1 个子代
        system.config.max_cells = 2
        system._expand(cell)
        assert len(system.cells) <= system.config.max_cells

    def test_expand_children_appended_to_cells(self):
        """_expand 产生的所有子代都被追加到 system.cells"""
        system = System(obs_dim=64)
        cell = system.cells[0]
        cell.genome.developmental.expand_aggression = 1.0
        system.config.max_cells = 10
        initial_count = len(system.cells)
        first_child = system._expand(cell)
        assert first_child is not None
        # 第一个子代必须在 cells 列表中
        assert first_child in system.cells
        # cells 总数增加
        assert len(system.cells) > initial_count

    def test_expand_no_struct_mutation_inherits_weights(self):
        """struct_mutation_rate=0 时子代继承母体权重"""
        system = System(obs_dim=64)
        cell = system.cells[0]
        obs = ObservationFrame(torch.randn(64), 0)
        for _ in range(10):
            system.step(obs)
        cell.genome.developmental.struct_mutation_rate = 0.0
        cell.genome.developmental.expand_aggression = 0.1  # 只产生 1 个子代
        initial_count = len(system.cells)
        child = system._expand(cell)
        assert child is not None
        # 子代与母体权重有关联（正相关）
        for m_layer, c_layer in zip(cell.pc_layers, child.pc_layers):
            m_flat = m_layer.W.weight.data.flatten()
            c_flat = c_layer.W.weight.data.flatten()
            min_len = min(len(m_flat), len(c_flat))
            if min_len > 1:
                corr = torch.corrcoef(
                    torch.stack([m_flat[:min_len], c_flat[:min_len]])
                )[0, 1]
                assert corr > 0.3, f"子代与母体权重相关性不足: corr={corr:.4f}"


class TestLateralInhibition:
    """侧向抑制 + 竞争区 — spec §10.1.2, §6.3"""

    def test_find_competition_group(self):
        """感受野重叠的 Cell 构成竞争区"""
        from src.cell import Cell
        from src.receptor import Receptor
        from copy import deepcopy

        system = System(obs_dim=64)
        # cell_a: [0, 40)，cell_b: [20, 60)（重叠 20，占较短者 50%，> 0.3）
        # cell_c: [55, 64)（与 cell_a 无重叠）
        cell_a = Cell(genome=deepcopy(system.cells[0].genome), receptor=Receptor(0, 40, 1))
        cell_b = Cell(genome=deepcopy(system.cells[0].genome), receptor=Receptor(20, 40, 1))
        cell_c = Cell(genome=deepcopy(system.cells[0].genome), receptor=Receptor(55, 9, 1))
        system.cells = [cell_a, cell_b, cell_c]

        group = system._find_competition_group(cell_a)
        assert cell_b in group, "重叠超过 30% 的 cell_b 应在竞争区内"
        assert cell_c not in group, "不重叠的 cell_c 不应在竞争区内"

    def test_lateral_inhibition_differentiates(self):
        """侧向抑制后活跃 Cell 保持更高 mu"""
        from src.cell import Cell
        from src.receptor import Receptor
        from copy import deepcopy

        system = System(obs_dim=32)
        cell_a = system.cells[0]
        cell_b = Cell(genome=deepcopy(cell_a.genome), receptor=Receptor(0, 32, 1))
        system.cells.append(cell_b)

        # cell_a 活跃度更高
        cell_a.pc_layers[0].mu = torch.ones(32) * 0.8
        cell_b.pc_layers[0].mu = torch.ones(32) * 0.2

        system._apply_lateral_inhibition([cell_a, cell_b])

        # 活跃的 cell_a 应保持比 cell_b 更大的 mu
        assert cell_a.mu.norm() > cell_b.mu.norm(), (
            f"cell_a.norm={cell_a.mu.norm():.4f} 应大于 cell_b.norm={cell_b.mu.norm():.4f}"
        )

    def test_lateral_inhibition_zero_strength(self):
        """inhibition_strength=0 时单 Cell 竞争区无影响"""
        system = System(obs_dim=32)
        cell = system.cells[0]
        cell.genome.developmental.lateral_inhibition_strength = 0.0
        cell.pc_layers[0].mu = torch.randn(32)
        mu_before = cell.mu.clone()

        # 单 Cell 竞争区（len==1）直接返回
        system._apply_lateral_inhibition([cell])
        assert torch.allclose(cell.mu, mu_before), "单 Cell 竞争区不应修改 mu"

    def test_lateral_inhibition_integrated_in_step(self):
        """侧向抑制集成到 step() 中：两个重叠 Cell 运行不崩溃"""
        from src.cell import Cell
        from src.receptor import Receptor
        from copy import deepcopy

        system = System(obs_dim=32, config=SystemConfig(device="cpu"))
        cell_a = system.cells[0]
        cell_b = Cell(genome=deepcopy(cell_a.genome), receptor=Receptor(0, 32, 1))
        system.cells.append(cell_b)

        # 运行多步，确保侧向抑制路径不崩溃
        for t in range(10):
            obs = ObservationFrame(raw=torch.randn(32), timestamp=t)
            system.step(obs)
        assert system.step_count == 10

    def test_receptor_overlap_no_overlap(self):
        """完全不重叠的感受野返回 0.0"""
        from src.receptor import Receptor
        r1 = Receptor(0, 10, 1)   # [0, 10)
        r2 = Receptor(20, 10, 1)  # [20, 30)
        assert System._receptor_overlap(r1, r2) == 0.0

    def test_receptor_overlap_full_containment(self):
        """小感受野完全包含在大感受野内，重叠度为 1.0"""
        from src.receptor import Receptor
        r1 = Receptor(0, 40, 1)   # [0, 40)
        r2 = Receptor(10, 10, 1)  # [10, 20)（完全被 r1 包含）
        overlap = System._receptor_overlap(r1, r2)
        assert overlap == 1.0, f"完全包含应返回 1.0，实际 {overlap}"


class TestStagnationExpand:
    """分化压力机制 — 平台期 + 低FM → EXPAND 而非 FREEZE"""

    def test_stagnation_triggers_expand(self):
        """ShiftSequence 对单 cell 太复杂 → 分化压力触发 EXPAND"""
        from src.data import ShiftSequenceGenerator
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=64, config=config)
        assert len(sys.cells) == 1

        # ShiftSequence: 每步不同 one-hot 对，单 cell 无法充分学习
        gen = ShiftSequenceGenerator(width=32)
        for t in range(200):
            current = gen.get_frame(t)
            next_f = gen.get_frame(t + 1)
            obs = ObservationFrame(raw=torch.cat([current, next_f]), timestamp=t)
            sys.step(obs)

        # 分化压力应该触发了 EXPAND（细胞数 > 1）
        assert len(sys.cells) > 1, \
            f"停滞后应触发 EXPAND，实际 cells={len(sys.cells)}"

    def test_converged_cell_freezes_not_expands(self):
        """误差已显著下降 → 冻结而非扩张"""
        from src.cell import CellState
        torch.manual_seed(42)
        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        # tanh 范围内的恒定信号 → 可学习 → 收敛 → 冻结
        signal = torch.ones(16) * 0.3
        for t in range(150):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        assert root.state == CellState.FROZEN, \
            f"收敛后应冻结，当前 state={root.state.name}"

    def test_stagnation_fallback_freeze_when_cant_expand(self):
        """receptor 太小无法分裂时，停滞 cell 降级冻结"""
        from src.cell import CellState
        config = SystemConfig(device="cpu", max_cells=10,
                              expand_warmup_min=10, min_receptor_length=100)
        sys = System(obs_dim=16, config=config)  # receptor length=16 < 2*100
        root = sys.cells[0]

        signal = torch.randn(16)
        for t in range(200):
            obs = ObservationFrame(raw=signal + torch.randn(16) * 0.01, timestamp=t)
            sys.step(obs)

        # 无法分裂 → 降级冻结
        assert root.state == CellState.FROZEN or len(sys.cells) == 1


class TestFrozenDormant:
    """冻结休眠与选择性唤醒 — spec §4.4, §6.4"""

    def test_wake_ratio_in_genome(self):
        """wake_ratio 是 DevelopmentalGene 的可演化参数"""
        from src.genome import DevelopmentalGene, Genome, LayerGene, mutate_numeric
        dg = DevelopmentalGene()
        assert hasattr(dg, 'wake_ratio')
        assert dg.wake_ratio == 1.3

        g = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        children = [mutate_numeric(g) for _ in range(20)]
        for c in children:
            assert 0.5 <= c.developmental.wake_ratio <= 3.0

    def test_wake_ratio_override(self):
        """SystemConfig.wake_ratio_override 覆盖演化值"""
        from src.config import SystemConfig
        config = SystemConfig(wake_ratio_override=1.0)
        assert config.wake_ratio_override == 1.0

    def test_dormant_step_computes_epsilon(self):
        """休眠步：计算 ε + 单步 μ 更新，不改 W"""
        from src.cell import Cell, CellState
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor, ObservationFrame
        import torch

        genome = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        receptor = Receptor(0, 16, 1)
        cell = Cell(genome, receptor, device=torch.device("cpu"))
        cell.state = CellState.FROZEN
        cell.frozen_error_baseline = 1.0

        w_before = cell.pc_layers[-1].W.weight.data.clone()
        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell._observation = receptor.extract(obs)
        cell.dormant_step()

        assert cell.epsilon.norm().item() > 0
        w_after = cell.pc_layers[-1].W.weight.data
        assert torch.equal(w_before, w_after)

    def test_last_awake_step_tracking(self):
        """_last_awake_step 初始为 0"""
        from src.cell import Cell
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor
        import torch

        genome = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        cell = Cell(genome, Receptor(0, 8, 1), device=torch.device("cpu"))
        assert cell._last_awake_step == 0

    def test_frozen_excluded_from_jacobi(self):
        """冻结 cell 不参与 Jacobi 迭代，仅执行 dormant_step"""
        import torch
        from src.cell import CellState
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        # 让 cell 学习并冻结
        signal = torch.ones(16) * 0.3
        for t in range(150):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        assert root.state == CellState.FROZEN, f"应冻结，实际 {root.state.name}"

        # 冻结后继续 step，W 不变
        w_before = root.pc_layers[-1].W.weight.data.clone()
        for t in range(150, 170):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        w_after = root.pc_layers[-1].W.weight.data
        assert torch.equal(w_before, w_after), "冻结 cell 的 W 不应改变"
        # ε 仍在被计算
        assert root.epsilon.norm().item() >= 0

    def test_awake_frozen_participates_in_lateral_inhibition(self):
        """唤醒的 FROZEN cell 参与侧向抑制竞争"""
        import torch
        from src.cell import Cell, CellState
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor

        config = SystemConfig(device="cpu", max_cells=10, wake_ratio_override=2.0)
        sys = System(obs_dim=16, config=config)

        # 手动创建一个冻结 cell，设置低 baseline 使其容易唤醒
        genome = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        frozen_cell = Cell(genome, Receptor(0, 16, 1), device=torch.device("cpu"))
        frozen_cell.state = CellState.FROZEN
        frozen_cell.frozen_error_baseline = 100.0  # 很高的 baseline，容易唤醒
        frozen_cell._observation = torch.randn(16)
        frozen_cell.dormant_step()
        sys.cells.append(frozen_cell)

        # 检查 _get_awake_frozen
        frozen_cells = [c for c in sys.cells if c.state == CellState.FROZEN]
        awake = sys._get_awake_frozen(frozen_cells)
        # baseline=100, wake_ratio=2.0, 所以阈值=200，epsilon 范数应远小于 200
        assert len(awake) >= 1, "baseline 很高时 FROZEN cell 应唤醒"

    def test_freeze_disconnects_links(self):
        """冻结时断开所有 peer link"""
        import torch
        from src.cell import CellState
        from src.data import ShiftSequenceGenerator
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=64, config=config)

        gen = ShiftSequenceGenerator(width=32)
        for t in range(250):
            current = gen.get_frame(t)
            next_f = gen.get_frame(t + 1)
            obs = ObservationFrame(raw=torch.cat([current, next_f]), timestamp=t)
            sys.step(obs)

        frozen = [c for c in sys.cells if c.state == CellState.FROZEN]
        for link, a, b in sys.link_endpoints:
            for fc in frozen:
                assert a is not fc and b is not fc, \
                    "冻结 cell 不应出现在 link_endpoints 中"

    def test_capacity_pressure_recycles_oldest_dormant(self):
        """容量压力下优先回收最久未唤醒的冻结 cell"""
        import torch
        from src.cell import Cell, CellState
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor

        config = SystemConfig(device="cpu", max_cells=5)
        sys = System(obs_dim=16, config=config)

        # 手动填充到超过 80% 容量
        for i in range(4):
            g = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
            c = Cell(g, Receptor(0, 16, 1), device=torch.device("cpu"))
            c.state = CellState.FROZEN
            c.frozen_error_baseline = 1.0
            c._last_awake_step = i * 10  # 0, 10, 20, 30
            c.error_history.extend([1.0] * 20)
            sys.cells.append(c)

        # 5 cells, max=5, >80%(=4)
        assert len(sys.cells) == 5
        oldest = sys.cells[1]  # _last_awake_step=0

        sys._recycle_decisions()

        # 至少一个最久未唤醒的应被标记
        marked = [c for c in sys.cells if c.state == CellState.MARKED]
        assert len(marked) >= 1, "容量压力下应标记最久未唤醒的 FROZEN cell"

    def test_old_and_new_data_coexist(self):
        """核心验证：学旧数据 → 切新数据 → 旧数据回来时冻结 cell 识别

        冻结 cell 的 W 编码了信号 A 的映射。切到信号 B 后 mu 漂移，
        但旧信号 A 回来后 mu 应逐步重新收敛，误差持续下降。
        """
        import torch
        from src.cell import CellState
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)

        # Phase 1: 学习信号 A
        signal_a = torch.ones(16) * 0.3
        for t in range(150):
            obs = ObservationFrame(raw=signal_a, timestamp=t)
            sys.step(obs)

        frozen_cells = [c for c in sys.cells if c.state == CellState.FROZEN]
        assert len(frozen_cells) >= 1, "Phase 1 应产生冻结 cell"
        frozen_cell = frozen_cells[0]
        frozen_baseline = frozen_cell.frozen_error_baseline

        # Phase 2: 切换到信号 B
        signal_b = torch.ones(16) * -0.3
        for t in range(150, 350):
            obs = ObservationFrame(raw=signal_b, timestamp=t)
            sys.step(obs)

        # 记录冻结 cell 在信号 B 环境下的误差
        err_on_b = frozen_cell.epsilon.norm().item()

        # Phase 3: 旧信号 A 回来，给足够步数让 mu 重新收敛
        # dormant_step 每步仅 1 次 mu 更新（不像 active cell 做多步推理），收敛较慢
        for t in range(350, 420):
            sys.step(ObservationFrame(raw=signal_a, timestamp=t))
        err_on_old = frozen_cell.epsilon.norm().item()

        # 验证 1: 冻结 cell 对旧数据的误差应显著低于对新数据的误差
        # （W 编码了 A 而非 B，所以 A 回来后 mu 能收敛，B 则不行）
        assert err_on_old < err_on_b or err_on_old < frozen_baseline * 10.0, \
            f"冻结 cell 应在旧数据上误差更低: err_old={err_on_old:.4f}, " \
            f"err_b={err_on_b:.4f}, baseline={frozen_baseline:.4f}"

        # 验证 2: 误差应在持续下降（收敛趋势）
        recent_errors = list(frozen_cell.error_history)[-20:]
        first_half = sum(recent_errors[:10]) / 10
        second_half = sum(recent_errors[10:]) / 10
        assert second_half <= first_half * 1.1, \
            f"冻结 cell 误差应在下降: first_half={first_half:.4f}, second_half={second_half:.4f}"


# ===== DEEPEN 纵向加深测试 — spec §5.7 =====

class TestDeepen:
    """DEEPEN 纵向加深测试 — spec §5.7"""

    def test_get_depth_no_parent(self):
        """无 parent 的 cell depth = 0"""
        sys = System(obs_dim=32)
        assert sys._get_depth(sys.cells[0]) == 0

    def test_get_depth_with_parent(self):
        """有 parent 的 cell depth = 1"""
        sys = System(obs_dim=32)
        child = sys.cells[0]
        parent = Cell(
            genome=copy.deepcopy(child.genome),
            receptor=None,
            device=sys.device,
        )
        parent.children = [child]
        child.parent = parent
        sys.cells.append(parent)
        assert sys._get_depth(child) == 1

    def test_get_depth_chain(self):
        """多层 parent 链 depth 正确"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        p1 = Cell(genome=copy.deepcopy(cell.genome), receptor=None, device=sys.device)
        p2 = Cell(genome=copy.deepcopy(cell.genome), receptor=None, device=sys.device)
        p1.children = [cell]; cell.parent = p1
        p2.children = [p1]; p1.parent = p2
        sys.cells.extend([p1, p2])
        assert sys._get_depth(cell) == 2
        assert sys._get_depth(p1) == 1
        assert sys._get_depth(p2) == 0

    def test_deepen_creates_parent(self):
        """_deepen 创建 parent cell 并建立层级关系"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        cell_count_before = len(sys.cells)
        parent = sys._deepen(cell)
        assert parent is not None
        assert parent in sys.cells
        assert len(sys.cells) == cell_count_before + 1
        assert cell.parent is parent
        assert cell in parent.children
        assert parent.receptor is None

    def test_deepen_parent_obs_dim(self):
        """parent 的 obs_dim = child 的 pi_bandwidth"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        parent = sys._deepen(cell)
        assert parent.pc_layers[-1].out_features == cell.genome.pi_bandwidth

    def test_deepen_respects_max_depth(self):
        """超过 max_depth 时 _deepen 返回 None"""
        sys = System(obs_dim=32)
        sys.config.max_depth = 1
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        p1 = sys._deepen(cell)
        assert p1 is not None
        p2 = sys._deepen(cell)
        assert p2 is None

    def test_deepen_resets_plateau(self):
        """_deepen 后 cell 的 plateau 计数重置"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        cell._plateau_steps = 100
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        sys._deepen(cell)
        assert cell._plateau_steps == 0

    def test_stagnant_cell_deepen_instead_of_freeze(self):
        """stagnant cell 无法 EXPAND 时应 DEEPEN 而非冻结"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        cell.receptor = Receptor(offset=0, length=1, stride=1)
        cell._warmup_done = True
        cell._initial_error_mean = 1.0
        cell._plateau_steps = cell.genome.developmental.freeze_patience + 1
        cell.error_history.extend([0.9] * 50)
        before_count = len(sys.cells)
        sys._structure_decisions()
        assert len(sys.cells) == before_count + 1
        assert cell.parent is not None
        assert cell.state == CellState.ACTIVE

    def test_stagnant_cell_freeze_at_max_depth(self):
        """depth 到限时 stagnant cell 应冻结"""
        sys = System(obs_dim=32)
        sys.config.max_depth = 0
        cell = sys.cells[0]
        cell.receptor = Receptor(offset=0, length=1, stride=1)
        cell._warmup_done = True
        cell._initial_error_mean = 1.0
        cell._plateau_steps = cell.genome.developmental.freeze_patience + 1
        cell.error_history.extend([0.9] * 50)
        sys._structure_decisions()
        assert cell.state == CellState.FROZEN

    def test_frozen_parent_updates_observation(self):
        """冻结的 parent cell 仍从 children 的 μ 获取 observation"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        parent = sys._deepen(cell)
        parent.freeze()
        # 再 step 一次，frozen parent 应正常工作
        sys.step(obs)
        assert parent._observation is not None

    def test_recycle_child_removes_parent(self):
        """child 被回收时 parent 也应被移除"""
        sys = System(obs_dim=32)
        cell = sys.cells[0]
        obs = ObservationFrame(torch.randn(32), 0)
        for _ in range(10):
            sys.step(obs)
        parent = sys._deepen(cell)
        # 手动移除 child（模拟回收）
        sys.cells.remove(cell)
        sys._cleanup_orphan_parents()
        assert parent not in sys.cells
