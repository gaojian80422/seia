"""自演化验证 runner — 多 Phase 连续演化"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Callable

import torch

from src.system import System
from src.cell import CellState
from src.config import SystemConfig
from src.genome import Genome, LayerGene
from src.data import ShiftSequenceGenerator
from src.receptor import ObservationFrame


class ShiftAdapter:
    """ShiftSequenceGenerator → step() 接口适配"""
    def __init__(self, gen: ShiftSequenceGenerator):
        self._gen = gen
        self._t = 0

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        current = self._gen.get_frame(self._t)
        self._t += 1
        next_frame = self._gen.get_frame(self._t)
        return current, next_frame


@dataclass
class Phase:
    """一个演化阶段"""
    name: str
    generator_fn: Callable  # () -> 有 step() 方法的生成器
    steps: int
    obs_dim: int


@dataclass
class PhaseMetrics:
    """阶段指标"""
    phase_name: str
    step_range: tuple[int, int]
    initial_error: float
    final_error: float
    first_half_error: float = 0.0
    second_half_error: float = 0.0
    cell_count: int = 0
    frozen_count: int = 0
    expand_events: int = 0
    recycle_events: int = 0
    freeze_events: int = 0


class EvolutionRunner:
    """多 Phase 连续演化 runner"""

    def __init__(self, device: str = "auto"):
        self.device = device

    def run(self, phases: list[Phase], seed_width: int = 8,
            seed_genome: Genome | None = None) -> list[PhaseMetrics]:
        """执行多 Phase 连续演化"""
        if seed_genome is None:
            seed_genome = Genome(
                layers=[LayerGene("linear", out_features=seed_width, activation="tanh")],
                width=seed_width,
            )

        config = SystemConfig(device=self.device)
        system = System(obs_dim=phases[0].obs_dim, config=config,
                        seed_genome=copy.deepcopy(seed_genome))

        results = []
        global_step = 0

        for phase in phases:
            print(f"\n{'=' * 50}")
            print(f"Phase: {phase.name} ({phase.steps} 步, obs_dim={phase.obs_dim})")
            print(f"{'=' * 50}")

            gen = phase.generator_fn()
            phase_start = global_step
            expand_events = 0
            recycle_events = 0
            freeze_events = 0
            errors = []

            for i in range(phase.steps):
                # step 前快照
                ids_before = {id(c) for c in system.cells}
                states_before = {id(c): c.state for c in system.cells}

                # 生成 observation = [current | next]（与 MNIST [pixels|label] 同构）
                current_frame, next_frame = gen.step()
                full_obs = torch.cat([current_frame, next_frame])
                obs = ObservationFrame(raw=full_obs, timestamp=global_step)
                system.step(obs)

                # 记录误差
                root = system.cells[0]
                err = root.epsilon.norm().item()
                errors.append(err)

                # 事件检测（id 集合 + 状态快照）
                ids_after = {id(c) for c in system.cells}
                new_ids = ids_after - ids_before
                removed_ids = ids_before - ids_after
                frozen_ids = {
                    cid for cid in ids_after & ids_before
                    if states_before.get(cid) == CellState.ACTIVE
                    and any(id(c) == cid and c.state == CellState.FROZEN
                            for c in system.cells)
                }

                if new_ids:
                    expand_events += len(new_ids)
                    print(f"  [step={global_step}] EXPAND +{len(new_ids)} cells (total={len(system.cells)})")
                if removed_ids:
                    recycle_events += len(removed_ids)
                    print(f"  [step={global_step}] RECYCLE -{len(removed_ids)} cells (total={len(system.cells)})")
                if frozen_ids:
                    freeze_events += len(frozen_ids)

                global_step += 1

                # 每 100 步汇总
                if (i + 1) % 100 == 0:
                    recent_err = sum(errors[-100:]) / min(100, len(errors))
                    n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)
                    print(f"  [{i+1}/{phase.steps}] err={recent_err:.4f}, cells={len(system.cells)}, frozen={n_frozen}")

            # Phase 汇总
            initial_err = sum(errors[:20]) / min(20, len(errors)) if errors else 0
            final_err = sum(errors[-20:]) / min(20, len(errors)) if errors else 0
            mid = len(errors) // 2
            first_half_err = sum(errors[:mid]) / mid if mid > 0 else 0
            second_half_err = sum(errors[mid:]) / (len(errors) - mid) if len(errors) > mid else 0
            n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)

            metrics = PhaseMetrics(
                phase_name=phase.name,
                step_range=(phase_start, global_step),
                initial_error=initial_err,
                final_error=final_err,
                first_half_error=first_half_err,
                second_half_error=second_half_err,
                cell_count=len(system.cells),
                frozen_count=n_frozen,
                expand_events=expand_events,
                recycle_events=recycle_events,
                freeze_events=freeze_events,
            )
            results.append(metrics)
            self._print_phase_summary(metrics)

        self._print_comparison(results)
        return results

    def _print_phase_summary(self, m: PhaseMetrics):
        print(f"\n--- {m.phase_name} 汇总 ---")
        print(f"  误差: {m.initial_error:.4f} → {m.final_error:.4f}")
        print(f"  Cells: {m.cell_count} (frozen={m.frozen_count})")
        print(f"  事件: EXPAND={m.expand_events}, FREEZE={m.freeze_events}, RECYCLE={m.recycle_events}")

    def _print_comparison(self, results: list[PhaseMetrics]):
        print(f"\n{'=' * 60}")
        print("全阶段对比")
        print(f"{'=' * 60}")
        print(f"{'Phase':<15} {'初始err':>10} {'最终err':>10} {'Cells':>6} {'Frozen':>7} {'EXPAND':>7} {'FREEZE':>7} {'RECYCLE':>8}")
        for r in results:
            print(f"{r.phase_name:<15} {r.initial_error:>10.4f} {r.final_error:>10.4f} {r.cell_count:>6} {r.frozen_count:>7} {r.expand_events:>7} {r.freeze_events:>7} {r.recycle_events:>8}")
