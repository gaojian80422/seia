"""
Step 22b: every_chunk 语义策略对照实验。

Step 22 发现 last_only 策略下分类信号密度仅 1/N_chunks，是准确率瓶颈（P1）。
本实验将语义改为 every_chunk（每帧都含标签），信号密度对齐 patch 方案后重新比较。

Phase C: every_chunk 单 Cell
  C1 - stride=100%, 有PI, every_chunk
  C2 - stride=50%,  有PI, every_chunk

Phase D: every_chunk WTA 公平对比
  D1 - stride=100%, 有PI, WTA=8, every_chunk（对比 82.9%）
  D2 - stride=50%,  有PI, WTA=8, every_chunk

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step22b_every_chunk.py'
"""
import sys
import time

import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState
from src.serializer import Serializer
from src.data import MNISTGenerator

from experiments.step22_serialized_mnist import (
    CHUNK_WIDTH, SEMANTIC_WIDTH, PI_WIDTH, FRAME_WIDTH,
    LR, BLOCK_SIZE, SEED_STEPS, WTA_STEPS,
    SEMANTIC_WEIGHT, MAX_WTA_NODES, EVAL_SAMPLES_PER_CLASS, DEVICE,
    create_config, move_cell, reset_growth_state,
    extract_pixels_and_label,
    train_single_cell, train_wta, evaluate,
)


def main():
    print("=" * 70)
    print("Step 22b: every_chunk 语义策略对照实验")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  帧结构: [chunk={CHUNK_WIDTH} | semantic={SEMANTIC_WIDTH} | PI={PI_WIDTH}] = {FRAME_WIDTH}")
    print(f"  语义策略: every_chunk（对照 Step 22 的 last_only）")

    t_total = time.time()
    results = {}

    ser_100 = Serializer(CHUNK_WIDTH, stride_pct=1.0)
    ser_50 = Serializer(CHUNK_WIDTH, stride_pct=0.5)

    # ===== Phase C: every_chunk 单 Cell =====
    print("\n" + "=" * 70)
    print("Phase C: every_chunk 单 Cell")
    print("=" * 70)

    # C1: stride=100%, 有PI, every_chunk
    cell_c1, stats_c1 = train_single_cell(
        ser_100, use_pi=True,
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="C1: stride=100%, 有PI, every_chunk",
        semantic_mode="every_chunk",
    )
    eval_c1 = evaluate(
        [cell_c1], ser_100, use_pi=True,
        label="C1", semantic_mode="every_chunk",
    )
    results["C1"] = {
        **eval_c1, **stats_c1,
        "stride": "100%", "pi": True, "semantic": "every_chunk",
    }

    # C2: stride=50%, 有PI, every_chunk
    cell_c2, stats_c2 = train_single_cell(
        ser_50, use_pi=True,
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="C2: stride=50%, 有PI, every_chunk",
        semantic_mode="every_chunk",
    )
    eval_c2 = evaluate(
        [cell_c2], ser_50, use_pi=True,
        label="C2", semantic_mode="every_chunk",
    )
    results["C2"] = {
        **eval_c2, **stats_c2,
        "stride": "50%", "pi": True, "semantic": "every_chunk",
    }

    # ===== Phase D: every_chunk WTA =====
    print("\n" + "=" * 70)
    print("Phase D: every_chunk WTA 公平对比")
    print("=" * 70)

    # D1: stride=100%, WTA=8, every_chunk
    cells_d1 = train_wta(
        ser_100, seed_steps=SEED_STEPS, wta_steps=WTA_STEPS,
        semantic_mode="every_chunk",
    )
    eval_d1 = evaluate(
        cells_d1, ser_100, use_pi=True,
        label="D1 (WTA stride=100%)", semantic_mode="every_chunk",
    )
    results["D1"] = {
        **eval_d1,
        "stride": "100%", "semantic": "every_chunk",
        "total_nodes": len(cells_d1),
        "frozen": sum(1 for c in cells_d1 if c.state == CellState.FROZEN),
    }

    # D2: stride=50%, WTA=8, every_chunk
    cells_d2 = train_wta(
        ser_50, seed_steps=SEED_STEPS, wta_steps=WTA_STEPS,
        semantic_mode="every_chunk",
    )
    eval_d2 = evaluate(
        cells_d2, ser_50, use_pi=True,
        label="D2 (WTA stride=50%)", semantic_mode="every_chunk",
    )
    results["D2"] = {
        **eval_d2,
        "stride": "50%", "semantic": "every_chunk",
        "total_nodes": len(cells_d2),
        "frozen": sum(1 for c in cells_d2 if c.state == CellState.FROZEN),
    }

    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    best_d = max(["D1", "D2"], key=lambda k: results[k]["accuracy"])
    best_acc = results[best_d]["accuracy"]

    criteria = [
        (f"C1 > Step22-A2 45.8%（every_chunk 改善 last_only）: {results['C1']['accuracy']:.1%}",
         results["C1"]["accuracy"] > 0.458),
        (f"最佳 WTA ≥ 80%: {best_d} = {best_acc:.1%}",
         best_acc >= 0.80),
        (f"最佳 WTA 接近基线 82.9%: {best_d} = {best_acc:.1%} (差距 {(best_acc - 0.829)*100:+.1f}%)",
         best_acc >= 0.82),
    ]

    all_pass = True
    for desc, passed in criteria:
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    # ===== 对比总结 =====
    print("\n" + "=" * 70)
    print("Step 22 完整对比")
    print("=" * 70)
    print(f"  {'配置':<30} {'准确率':>8} {'语义':>12} {'stride':>8}")
    print(f"  {'-'*62}")
    # Step 22 last_only 结果（手动记录）
    print(f"  {'A1 (无PI)':<30} {'36.7%':>8} {'last_only':>12} {'100%':>8}")
    print(f"  {'A2 (有PI)':<30} {'45.8%':>8} {'last_only':>12} {'100%':>8}")
    print(f"  {'A3 (有PI)':<30} {'23.6%':>8} {'last_only':>12} {'50%':>8}")
    print(f"  {'B1 (WTA)':<30} {'58.2%':>8} {'last_only':>12} {'100%':>8}")
    print(f"  {'-'*62}")
    for key in ["C1", "C2", "D1", "D2"]:
        r = results[key]
        print(f"  {key + ' (' + r.get('stride', '') + ')':<30} "
              f"{r['accuracy']:>7.1%} {'every_chunk':>12} {r.get('stride', ''):>8}")
    print(f"  {'-'*62}")
    print(f"  {'Step21 基线':<30} {'82.9%':>8} {'per-tile':>12} {'patch':>8}")
    print(f"\n  总耗时: {t_total:.1f}s")
    print()

    return results


if __name__ == "__main__":
    results = main()
