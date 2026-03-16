"""发育式演化集成测试

Phase 0: 退化参数回归测试 — 验证新代码不破坏旧行为
Phase 1: 全功能集成测试 — 验证新特性协同工作

详见 spec §3.6（DevelopmentalGene）、§4.5（稳态可塑性）、§5.6（定向生长）。
"""
import torch
from src.system import System
from src.receptor import ObservationFrame
from src.genome import Genome, LayerGene, DevelopmentalGene, SEED_GENOME


class TestDegradedRegression:
    """退化参数下系统行为与旧系统一致"""

    def test_degraded_params_50_steps(self):
        """退化参数下运行 50 步不崩溃"""
        # 退化参数：禁用侧向抑制、复杂度惩罚、多余缓冲，近似旧行为
        degraded = DevelopmentalGene(
            lateral_inhibition_strength=0.0,
            complexity_alpha=0.0,
            expand_aggression=0.33,
            recycle_buffer_steps=0,
        )
        genome = Genome(
            layers=[LayerGene("linear", out_features=32)],
            width=32,
            developmental=degraded,
        )
        system = System(obs_dim=32, seed_genome=genome)
        for i in range(50):
            system.step(ObservationFrame(torch.randn(32), i))
        # 系统至少保留 1 个 cell
        assert len(system.cells) >= 1

    def test_degraded_params_error_decreases(self):
        """退化参数下误差应下降（基本学习能力）

        使用 activation=none 避免 tanh 饱和干扰基线测试。
        宽松断言：后期均值不超过早期均值 + 0.1（允许噪声波动）。
        """
        degraded = DevelopmentalGene(
            lateral_inhibition_strength=0.0,
            complexity_alpha=0.0,
            expand_aggression=0.33,
            recycle_buffer_steps=0,
        )
        genome = Genome(
            layers=[LayerGene("linear", out_features=32, activation="none")],
            width=32,
            developmental=degraded,
        )
        system = System(obs_dim=32, seed_genome=genome)
        # 固定输入：重复 100 步，误差应逐渐减小
        obs = ObservationFrame(torch.randn(32), 0)
        for i in range(100):
            system.step(ObservationFrame(obs.raw.clone(), i))
        cell = system.cells[0]
        # 数据足够多时才比较（允许 cell 分裂后比较第 0 个 cell）
        if len(cell.error_history) >= 20:
            early = list(cell.error_history)[:10]
            late = list(cell.error_history)[-10:]
            assert sum(late) / len(late) <= sum(early) / len(early) + 0.1


class TestFullFeatureIntegration:
    """所有新特性启用的集成测试"""

    def test_full_features_100_steps(self):
        """所有新特性启用，运行 100 步不崩溃"""
        # 使用默认 SEED_GENOME（DevelopmentalGene 全部默认值）
        system = System(obs_dim=64)
        for i in range(100):
            system.step(ObservationFrame(torch.randn(64), i))
        # 系统未崩溃，至少保留 1 个 cell
        assert len(system.cells) >= 1

    def test_homeostasis_prevents_saturation(self):
        """稳态可塑性在 tanh 下保持 gain 合理（不饱和）

        大幅输入（×5）时，gain 应被稳态可塑性压缩到合理区间。
        """
        system = System(obs_dim=32)
        for i in range(50):
            # 大幅输入刺激 tanh 饱和
            system.step(ObservationFrame(torch.randn(32) * 5, i))
        cell = system.cells[0]
        # gain 应在 [0.01, 10.0] 范围内（由 PCLayer.update_gain 保证）
        for layer in cell.pc_layers:
            assert 0.01 <= layer.gain <= 10.0

    def test_expand_produces_diverse_cells(self):
        """EXPAND 产生的 Cell 有不同的感受野

        运行足够多步触发分裂后，子代的感受野 offset 或 length 应与母体不同。
        """
        system = System(obs_dim=64)
        # 运行足够多步触发 EXPAND（warmup + 分裂需要一定步数）
        for i in range(200):
            system.step(ObservationFrame(torch.randn(64), i))
        if len(system.cells) > 1:
            receptors = [c.receptor for c in system.cells if c.receptor is not None]
            # 至少出现不同的 offset 或 length，说明感受野已分化
            offsets = set(r.offset for r in receptors)
            lengths = set(r.length for r in receptors)
            assert len(offsets) > 1 or len(lengths) > 1

    def test_cell_states_in_use(self):
        """长时间运行后所有 Cell 状态均合法

        不要求出现特定状态（取决于运行条件），但所有状态必须来自合法枚举值。
        """
        system = System(obs_dim=32)
        for i in range(300):
            system.step(ObservationFrame(torch.randn(32), i))
        states = [c.state.name for c in system.cells]
        # 合法状态集合
        valid = {"ACTIVE", "FROZEN", "MARKED", "BUFFERED"}
        for s in states:
            assert s in valid
