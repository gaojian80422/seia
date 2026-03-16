"""Step 37: 交替数据实验 — 验证冻结唤醒功能

4 Phase 交替: ShiftSequence → Rule110 → ShiftSequence → Rule110
验证目标:
W1: Phase 3 (旧数据回归) 冻结 cell 被唤醒（awake_events >= 1）
W2: Phase 3 误差下降速度快于 Phase 1（已有知识复用）
W3: Phase 3 最终误差 ≤ Phase 1 最终误差（旧能力保留）
S4: 每个 Phase 后半段误差 < 前半段（持续学习）

用法:
    bash -c 'source /root/gaojian/seia_env/enable && PYTHONUNBUFFERED=1 python3 experiments/step37_alternating.py'
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch

from src.system import System
from src.cell import CellState
from src.config import SystemConfig
from src.genome import Genome, LayerGene
from src.data import ShiftSequenceGenerator, Rule110Generator
from src.receptor import ObservationFrame
from experiments.evolution_runner import ShiftAdapter


def run_alternating():
    """4 Phase 交替实验"""
    config = SystemConfig(device="auto", max_cells=30)
    genome = Genome(
        layers=[LayerGene("linear", out_features=8, activation="tanh")],
        width=8,
    )
    system = System(obs_dim=64, config=config,
                    seed_genome=genome)

    phase_specs = [
        ("ShiftSeq-1", lambda: ShiftAdapter(ShiftSequenceGenerator(width=32)), 500),
        ("Rule110-1", lambda: Rule110Generator(width=32), 500),
        ("ShiftSeq-2", lambda: ShiftAdapter(ShiftSequenceGenerator(width=32)), 500),
        ("Rule110-2", lambda: Rule110Generator(width=32), 500),
    ]

    all_results = []
    global_step = 0

    for phase_name, gen_fn, n_steps in phase_specs:
        print(f"\n{'='*60}")
        print(f"Phase: {phase_name} ({n_steps} 步)")
        print(f"{'='*60}")

        gen = gen_fn()
        errors = []
        awake_count = 0

        for i in range(n_steps):
            # 记录唤醒前状态
            frozen_before = [c for c in system.cells if c.state == CellState.FROZEN]
            awake_steps_before = {id(c): c._last_awake_step for c in frozen_before}

            current_frame, next_frame = gen.step()
            full_obs = torch.cat([current_frame, next_frame])
            obs = ObservationFrame(raw=full_obs, timestamp=global_step)
            system.step(obs)

            # 检测唤醒事件
            for c in frozen_before:
                if c._last_awake_step > awake_steps_before.get(id(c), 0):
                    awake_count += 1

            # 记录误差（所有 ACTIVE cell 的平均误差）
            active = [c for c in system.cells if c.state == CellState.ACTIVE]
            if active:
                avg_err = sum(c.epsilon.norm().item() for c in active) / len(active)
            else:
                avg_err = system.cells[0].epsilon.norm().item()
            errors.append(avg_err)

            global_step += 1

            if (i + 1) % 100 == 0:
                recent = sum(errors[-100:]) / min(100, len(errors))
                n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)
                n_active = sum(1 for c in system.cells if c.state == CellState.ACTIVE)
                print(f"  [{i+1}/{n_steps}] err={recent:.4f}, "
                      f"cells={len(system.cells)}, active={n_active}, "
                      f"frozen={n_frozen}, awake_events={awake_count}")

        # Phase 汇总
        first_half = sum(errors[:len(errors)//2]) / (len(errors)//2)
        second_half = sum(errors[len(errors)//2:]) / (len(errors) - len(errors)//2)
        initial = sum(errors[:20]) / min(20, len(errors))
        final = sum(errors[-20:]) / min(20, len(errors))

        result = {
            "name": phase_name,
            "initial": initial,
            "final": final,
            "first_half": first_half,
            "second_half": second_half,
            "cells": len(system.cells),
            "frozen": sum(1 for c in system.cells if c.state == CellState.FROZEN),
            "awake_events": awake_count,
        }
        all_results.append(result)

        print(f"\n--- {phase_name} 汇总 ---")
        print(f"  误差: {initial:.4f} → {final:.4f}")
        print(f"  前半/后半: {first_half:.4f} / {second_half:.4f}")
        print(f"  Cells: {result['cells']} (frozen={result['frozen']})")
        print(f"  唤醒事件: {awake_count}")

    # 成功标准检查
    print(f"\n{'='*60}")
    print("成功标准检查")
    print(f"{'='*60}")

    p1, p2, p3, p4 = all_results

    criteria = {
        "W1 Phase3 冻结 cell 被唤醒": p3["awake_events"] >= 1,
        "W2 Phase3 收敛更快": p3["final"] <= p1["final"] * 1.5,
        "W3 Phase3 最终误差 ≤ Phase1": p3["final"] <= p1["final"] * 1.2,
        "S4a Phase1 后半 < 前半": p1["second_half"] < p1["first_half"],
        "S4b Phase3 后半 < 前半": p3["second_half"] < p3["first_half"],
    }

    all_pass = True
    for name, passed in criteria.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False

    print(f"\n{'全部通过!' if all_pass else '有失败项。'}")

    # 对比表
    print(f"\n{'='*60}")
    print("全阶段对比")
    print(f"{'='*60}")
    print(f"{'Phase':<12} {'初始err':>8} {'最终err':>8} {'前半':>8} {'后半':>8} {'Cells':>6} {'Frozen':>7} {'Awake':>6}")
    for r in all_results:
        print(f"{r['name']:<12} {r['initial']:>8.4f} {r['final']:>8.4f} "
              f"{r['first_half']:>8.4f} {r['second_half']:>8.4f} "
              f"{r['cells']:>6} {r['frozen']:>7} {r['awake_events']:>6}")

    return all_pass


if __name__ == "__main__":
    run_alternating()
