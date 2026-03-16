"""Step 39: DEEPEN 机制验证 — Rule110 管线

对比有/无 DEEPEN 在 Rule110（#25 场景）上的表现。

成功标准:
  D1: DEEPEN 被触发（至少 1 次）
  D2: 有 DEEPEN 时最终误差 < 无 DEEPEN 时
  D3: 有 DEEPEN 时后半段误差 < 前半段（持续学习）
"""
import sys
sys.path.insert(0, "/root/gaojian/working/seia")

import copy
import torch
from src.system import System
from src.cell import CellState
from src.config import SystemConfig
from src.genome import Genome, LayerGene
from src.data import Rule110Generator
from src.receptor import ObservationFrame


def run_pipeline(steps: int, max_depth: int, label: str,
                 obs_dim: int = 64, rule110_width: int = 32) -> dict:
    """运行 Rule110 管线"""
    torch.manual_seed(42)
    gen = Rule110Generator(width=rule110_width)

    from src.genome import DevelopmentalGene
    # 高 freeze_fm_min 使 cell 更难被判为"收敛"，更容易进入停滞→DEEPEN 路径
    dev = DevelopmentalGene(
        freeze_fm_min=0.5,        # 大幅提高冻结门槛
        freeze_patience=30,       # 更快检测平台期
        expand_aggression=0.3,
    )
    config = SystemConfig(
        device="auto", max_depth=max_depth,
        min_receptor_length=4,
    )
    seed = Genome(
        layers=[LayerGene("linear", out_features=8, activation="none")],
        width=8,
        developmental=dev,
    )
    system = System(obs_dim=obs_dim, config=config, seed_genome=seed)

    errors = []
    deepen_events = 0

    for t in range(steps):
        current = gen.get_frame(t)
        next_frame = gen.get_frame(t + 1)
        full_obs = torch.cat([current, next_frame])
        obs = ObservationFrame(raw=full_obs, timestamp=t)

        cells_before = len(system.cells)
        has_parent_before = any(c.parent is not None for c in system.cells)

        system.step(obs)

        # 检测 DEEPEN 事件
        has_parent_after = any(c.parent is not None for c in system.cells)
        if has_parent_after and not has_parent_before:
            deepen_events += 1

        err = system.cells[0].epsilon.norm().item()
        errors.append(err)

        if (t + 1) % 500 == 0:
            n_frozen = sum(1 for c in system.cells if c.state == CellState.FROZEN)
            n_parents = sum(1 for c in system.cells if c.children)
            recent = sum(errors[-50:]) / 50
            print(f"  [{label}] step={t+1}: err={recent:.4f}, "
                  f"cells={len(system.cells)}, frozen={n_frozen}, "
                  f"parents={n_parents}, deepen={deepen_events}")

    mid = len(errors) // 2
    first_half = sum(errors[:mid]) / mid if mid > 0 else 0
    second_half = sum(errors[mid:]) / (len(errors) - mid) if len(errors) > mid else 0
    final = sum(errors[-50:]) / 50

    # Cell 详情
    print(f"\n  [{label}] 最终 Cell 详情:")
    for i, cell in enumerate(system.cells):
        depth = 0
        c = cell
        while c.parent is not None:
            depth += 1
            c = c.parent
        act = type(cell.pc_layers[-1].activation_fn).__name__ if cell.pc_layers[-1].activation_fn else "none"
        has_children = "parent" if cell.children else "leaf"
        print(f"    Cell#{i} {cell.state.name:>8} depth={depth} "
              f"{has_children:>6} act={act} layers={len(cell.pc_layers)}")

    return {
        "label": label,
        "first_half": first_half,
        "second_half": second_half,
        "final": final,
        "cells": len(system.cells),
        "frozen": sum(1 for c in system.cells if c.state == CellState.FROZEN),
        "deepen_events": deepen_events,
        "errors": errors,
    }


def main():
    print("=" * 60)
    print("Step 39: DEEPEN 验证 — Rule110 管线")
    print("=" * 60)

    # 使用较小的 obs_dim 加速 receptor 缩小到 DEEPEN 触发阈值
    # Rule110 width=8 → obs_dim=16 → 几轮 EXPAND 后 receptor 到最小
    steps = 1000
    obs_dim = 16
    rule110_width = 8

    # A) 无 DEEPEN（max_depth=0）
    print(f"\n--- A) 无 DEEPEN (max_depth=0, obs_dim={obs_dim}) ---")
    r_no = run_pipeline(steps, max_depth=0, label="无DEEPEN",
                        obs_dim=obs_dim, rule110_width=rule110_width)

    # B) 有 DEEPEN（max_depth=3）
    print(f"\n--- B) 有 DEEPEN (max_depth=3, obs_dim={obs_dim}) ---")
    r_yes = run_pipeline(steps, max_depth=3, label="有DEEPEN",
                        obs_dim=obs_dim, rule110_width=rule110_width)

    # 汇总
    print("\n" + "=" * 60)
    print("汇总判定")
    print("=" * 60)

    print(f"\n{'指标':<20} {'无DEEPEN':>12} {'有DEEPEN':>12}")
    print("-" * 46)
    print(f"{'前半段误差':<20} {r_no['first_half']:>12.4f} {r_yes['first_half']:>12.4f}")
    print(f"{'后半段误差':<20} {r_no['second_half']:>12.4f} {r_yes['second_half']:>12.4f}")
    print(f"{'最终误差':<20} {r_no['final']:>12.4f} {r_yes['final']:>12.4f}")
    print(f"{'Cells':<20} {r_no['cells']:>12} {r_yes['cells']:>12}")
    print(f"{'Frozen':<20} {r_no['frozen']:>12} {r_yes['frozen']:>12}")
    print(f"{'DEEPEN 次数':<20} {r_no['deepen_events']:>12} {r_yes['deepen_events']:>12}")

    # 判定
    d1 = r_yes["deepen_events"] >= 1
    d2 = r_yes["final"] < r_no["final"]
    d3 = r_yes["second_half"] < r_yes["first_half"]

    print(f"\nD1 (DEEPEN 触发): {'PASS' if d1 else 'FAIL'} — {r_yes['deepen_events']} 次")
    print(f"D2 (误差改善): {'PASS' if d2 else 'FAIL'} — "
          f"{r_no['final']:.4f} → {r_yes['final']:.4f}")
    print(f"D3 (持续学习): {'PASS' if d3 else 'FAIL'} — "
          f"前半={r_yes['first_half']:.4f} 后半={r_yes['second_half']:.4f}")

    all_pass = d1 and d2 and d3
    print(f"\n{'✅ DEEPEN 验证通过' if all_pass else '❌ 部分标准未通过，需分析'}")


if __name__ == "__main__":
    main()
