# 自演化验证框架实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 验证 SEIA 自演化机制端到端可工作：自动冻结 + 环境切换 + EXPAND/淘汰，从 seed 到适应

**Architecture:** System._freeze_decisions() 实现自动冻结，EvolutionRunner 驱动多 Phase 连续演化并检测结构事件，step34 验证实验跑 ShiftSequence → Rule110

**Tech Stack:** Python 3.10+, PyTorch 2.7.1, CUDA

**Spec:** `docs/superpowers/specs/2026-03-15-evolution-validation-design.md`

---

## Chunk 1: 自动冻结

### Task 1: Cell 新增 _plateau_steps + System._freeze_decisions()

**Files:**
- Modify: `src/cell.py`
- Modify: `src/system.py`
- Test: `tests/test_system.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_system.py 追加

class TestAutoFreeze:
    def test_freeze_after_convergence(self):
        """收敛后 FM>=0 + 低方差持续 → 冻结"""
        import torch
        from src.system import System
        from src.config import SystemConfig
        from src.cell import CellState
        from src.receptor import ObservationFrame

        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        # Phase 1: 快速完成 warmup（30 步稳定信号）
        signal = torch.randn(16)
        for t in range(30):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        assert root._warmup_done, "应完成 warmup"

        # Phase 2: 继续跑足够步数触发冻结
        # plateau_patience 默认 50，再跑 60 步
        for t in range(30, 90):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        assert root.state == CellState.FROZEN, "收敛后应触发冻结"

    def test_no_freeze_during_learning(self):
        """误差仍在下降时不冻结"""
        import torch
        from src.system import System
        from src.config import SystemConfig
        from src.cell import CellState
        from src.receptor import ObservationFrame

        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)

        # 不断变化的信号 → 误差方差不会低
        for t in range(100):
            signal = torch.randn(16)  # 每步不同
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        assert sys.cells[0].state == CellState.ACTIVE, "学习中不应冻结"

    def test_frozen_cell_still_infers(self):
        """冻结后推理仍工作"""
        import torch
        from src.system import System
        from src.config import SystemConfig
        from src.cell import CellState
        from src.receptor import ObservationFrame

        config = SystemConfig(device="cpu", expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        signal = torch.randn(16)
        for t in range(90):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        # 不管是否冻结，继续 step 不崩溃
        for t in range(90, 100):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestAutoFreeze -v'`
Expected: FAIL — `CellState.FROZEN` 未触发

- [ ] **Step 3: 实现**

**cell.py** — 在 `__init__` 自监控部分追加：
```python
        self._plateau_steps: int = 0
```

**system.py** — 在 `_structure_decisions()` 中淘汰和 EXPAND 之间插入：
```python
    def _structure_decisions(self):
        """生长/冻结/淘汰决策 — spec §5, §6.4"""
        self._recycle_decisions()
        self._freeze_decisions()  # 新增

        if len(self.cells) >= self.config.max_cells:
            return
        ...
```

**system.py** — 新增 `_freeze_decisions()` 方法：
```python
    def _freeze_decisions(self):
        """自动冻结 — spec §6.4：FM>=0 + 误差平台期 → 冻结"""
        for cell in self.cells:
            if cell.state != CellState.ACTIVE:
                continue
            if not cell._warmup_done:
                continue
            if len(cell.error_history) < 20:
                continue

            recent = list(cell.error_history)[-20:]
            variance = torch.tensor(recent).var().item()
            error_mean = sum(recent) / len(recent)

            # 平台期检测：方差 < 误差均值 × freeze_ratio
            threshold = error_mean * cell.genome.freeze_ratio
            if threshold > 0 and variance < threshold:
                cell._plateau_steps += 1
            else:
                cell._plateau_steps = 0

            if cell._plateau_steps < cell.genome.plateau_patience:
                continue

            # FM 检查
            param_count = sum(
                p.numel() for layer in cell.pc_layers
                for p in (layer.W.parameters() if hasattr(layer.W, 'parameters') else [])
            )
            fm = compute_fm(cell.error_history, param_count, cell.genome.inference_steps)
            if fm >= 0:
                cell.state = CellState.FROZEN
                print(f"  [step={self.step_count}] FREEZE (FM={fm:.4f}, plateau={cell._plateau_steps})")
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py -v'`
Expected: 全部 PASS

- [ ] **Step 5: 提交**

```bash
git add src/cell.py src/system.py tests/test_system.py
git commit -m "feat: 自动冻结 — FM>=0 + 误差平台期触发"
```

---

## Chunk 2: EvolutionRunner

### Task 2: EvolutionRunner 核心 + 事件检测

**Files:**
- Create: `experiments/evolution_runner.py`
- Create: `tests/test_evolution_runner.py`

- [ ] **Step 1: 写失败测试**

```python
# tests/test_evolution_runner.py
"""自演化验证 runner 测试"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.data import ShiftSequenceGenerator, Rule110Generator
from experiments.evolution_runner import Phase, EvolutionRunner


def _shift_factory():
    """ShiftSequence 适配为 step() 接口"""
    from experiments.evolution_runner import ShiftAdapter
    return ShiftAdapter(ShiftSequenceGenerator(width=16))


def _rule110_factory():
    return Rule110Generator(width=16)


def test_single_phase():
    """单 Phase 运行不崩溃"""
    phases = [Phase(name="shift", generator_fn=_shift_factory, steps=20, obs_dim=16)]
    runner = EvolutionRunner(device="cpu")
    results = runner.run(phases, seed_width=8)
    assert len(results) == 1
    assert results[0].phase_name == "shift"
    assert results[0].cell_count >= 1


def test_two_phases_same_system():
    """两 Phase 共享同一 System"""
    phases = [
        Phase(name="shift", generator_fn=_shift_factory, steps=20, obs_dim=16),
        Phase(name="rule110", generator_fn=_rule110_factory, steps=20, obs_dim=16),
    ]
    runner = EvolutionRunner(device="cpu")
    results = runner.run(phases, seed_width=8)
    assert len(results) == 2
    # 第二个 phase 的 step_range 从第一个之后开始
    assert results[1].step_range[0] == 20


def test_event_detection():
    """事件检测格式正确"""
    phases = [Phase(name="shift", generator_fn=_shift_factory, steps=10, obs_dim=16)]
    runner = EvolutionRunner(device="cpu")
    results = runner.run(phases, seed_width=8)
    r = results[0]
    assert isinstance(r.expand_events, int)
    assert isinstance(r.freeze_events, int)
    assert isinstance(r.recycle_events, int)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evolution_runner.py -v'`
Expected: FAIL — `ModuleNotFoundError`

- [ ] **Step 3: 实现**

```python
# experiments/evolution_runner.py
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
    cell_count: int
    frozen_count: int
    expand_events: int
    recycle_events: int
    freeze_events: int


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

        # 用第一个 Phase 的 obs_dim 初始化 System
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

                # 生成 observation
                _, next_frame = gen.step()
                obs = ObservationFrame(raw=next_frame, timestamp=global_step)
                system.step(obs)

                # 记录误差
                root = system.cells[0]
                err = root.epsilon.norm().item()
                errors.append(err)

                # 事件检测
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
                    # freeze 日志由 system._freeze_decisions 打印

                global_step += 1

                # 每 100 步汇总
                if (i + 1) % 100 == 0:
                    recent_err = sum(errors[-100:]) / min(100, len(errors))
                    n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)
                    print(f"  [{i+1}/{phase.steps}] err={recent_err:.4f}, cells={len(system.cells)}, frozen={n_frozen}")

            # Phase 汇总
            initial_err = sum(errors[:20]) / min(20, len(errors)) if errors else 0
            final_err = sum(errors[-20:]) / min(20, len(errors)) if errors else 0
            n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)

            metrics = PhaseMetrics(
                phase_name=phase.name,
                step_range=(phase_start, global_step),
                initial_error=initial_err,
                final_error=final_err,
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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_evolution_runner.py -v'`
Expected: 3 tests PASS

- [ ] **Step 5: 提交**

```bash
git add experiments/evolution_runner.py tests/test_evolution_runner.py
git commit -m "feat: EvolutionRunner — 多 Phase 连续演化 + 事件检测"
```

---

## Chunk 3: 验证实验

### Task 3: step34 验证实验脚本

**Files:**
- Create: `experiments/step34_evolution.py`

- [ ] **Step 1: 创建实验脚本**

```python
# experiments/step34_evolution.py
"""Step 34: 自演化验证 — ShiftSequence → Rule110

验证目标:
S1: Phase 1 误差下降（final < initial × 0.5）
S2: Phase 1 触发冻结（freeze_events >= 1）
S3: Phase 2 触发 EXPAND（expand_events >= 1）
S4: Phase 2 误差下降（后半段 < 前半段）
S5: 无崩溃（cells >= 1）

用法:
    bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step34_evolution.py'
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import ShiftSequenceGenerator, Rule110Generator
from experiments.evolution_runner import Phase, ShiftAdapter, EvolutionRunner


def make_shift():
    return ShiftAdapter(ShiftSequenceGenerator(width=32))


def make_rule110():
    return Rule110Generator(width=32)


def check_criteria(results):
    """检查成功标准"""
    p1, p2 = results[0], results[1]
    criteria = {
        "S1 Phase1 误差下降": p1.final_error < p1.initial_error * 0.5,
        "S2 Phase1 触发冻结": p1.freeze_events >= 1,
        "S3 Phase2 触发 EXPAND": p2.expand_events >= 1,
        "S4 Phase2 误差下降": p2.final_error < p2.initial_error,
        "S5 无崩溃": p1.cell_count >= 1 and p2.cell_count >= 1,
    }
    print(f"\n{'=' * 50}")
    print("成功标准检查")
    print(f"{'=' * 50}")
    all_pass = True
    for name, passed in criteria.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False
    print(f"\n{'全部通过!' if all_pass else '有失败项，需分析原因。'}")
    return all_pass


if __name__ == "__main__":
    phases = [
        Phase(name="ShiftSequence", generator_fn=make_shift, steps=1000, obs_dim=32),
        Phase(name="Rule110", generator_fn=make_rule110, steps=1000, obs_dim=32),
    ]
    runner = EvolutionRunner(device="auto")
    results = runner.run(phases, seed_width=8)
    check_criteria(results)
```

- [ ] **Step 2: 验证语法**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -c "import experiments.step34_evolution; print(\"OK\")"'`
Expected: `OK`

- [ ] **Step 3: 提交**

```bash
git add experiments/step34_evolution.py
git commit -m "feat: Step 34 自演化验证实验脚本"
```

---

### Task 4: 运行验证实验

- [ ] **Step 1: 运行实验**

Run: `bash -c 'source /root/gaojian/seia_env/enable && PYTHONUNBUFFERED=1 python3 experiments/step34_evolution.py'`

- [ ] **Step 2: 分析结果，记录到 devlog**

将结果写入 `devlog/step34-findings.md`，包括：
- 各 Phase 的误差曲线（初始→最终）
- 结构事件时间线（何时冻结、何时 EXPAND、何时淘汰）
- 成功标准通过情况
- 失败项的根因分析和下一步

- [ ] **Step 3: 如有失败标准，调试修复后重新运行**

常见问题及对策：
- S1 失败（误差不降）：检查 Hebbian 学习在时序预测上是否有效，可能需调 lr
- S2 失败（不冻结）：检查 plateau_patience 是否太大，freeze_ratio 是否太小
- S3 失败（不 EXPAND）：检查 warmup 参数，Rule110 的方差是否足够大
- S4 失败（Phase 2 误差不降）：检查 EXPAND 后新 Cell 是否在学习

- [ ] **Step 4: 更新 PROGRESS.md**

- [ ] **Step 5: 提交实验记录**

```bash
git add devlog/step34-findings.md PROGRESS.md
git commit -m "docs: Step 34 自演化验证实验结果"
```

- [ ] **Step 6: 推送**

```bash
git push origin main
```
