"""
Step 25: 纯自监督（无语义区）PI 聚类实验。

去掉语义区，Cell 纯自监督数据重建（无标签）。
验证：PI 空间是否自然形成可区分类别的结构。

Phase A: 纯自监督训练
  2x2 patch, seed=1500, WTA=8000, 最多 8 cell/tile
  loss = MSE(decoder_output, target_data)，无标签

Phase B: 线性探针评估
  冻结 encoder，训练 Linear(8,10) 分类器
  两种聚合: per-tile probe 平均 / 拼接 PI probe

Phase C: PI 空间分析
  Fisher 判别比（类间/类内方差）

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step25_pure_selfsupervised.py'
"""
import sys
import time
import statistics

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.data import MNISTGenerator

# ============================================================
# 常量（与 Step 23 完全一致的控制变量）
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
PI_WIDTH = 8
MAX_NODES_PER_TILE = 8

POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]

LR = 5e-4
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000

EVAL_SAMPLES_PER_CLASS = 100
PROBE_TRAIN_STEPS = 5000
PROBE_LR = 1e-3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 工具函数
# ============================================================
def create_config() -> SEIAConfig:
    return SEIAConfig(
        pi_width=PI_WIDTH,
        input_width=PERCEPTION_WIDTH,
        lr=LR,
        history_window=100,
        plateau_patience=50,
        entropy_z=2.5,
        freeze_patience=80,
        freeze_ratio=0.3,
        warmup_steps=100,
    )


def move_cell(cell: Cell, device: torch.device) -> None:
    cell.encoder.to(device)
    cell.decoder.to(device)
    cell.optimizer = torch.optim.Adam(cell._all_params(), lr=cell.config.lr)


def split_frame(frame_794: torch.Tensor):
    return frame_794[:784].reshape(28, 28), frame_794[784:]


def extract_patches(pixels_28x28: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    patches = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = pixels_28x28[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = patch
    return patches


def perception_error(cell: Cell, data_patch: torch.Tensor) -> float:
    with torch.no_grad():
        pred = cell.predict(data_patch)
        return ((pred - data_patch) ** 2).mean().item()


def reset_growth_state(cell: Cell) -> None:
    cell._plateau_count = 0
    cell._pi_buffer.clear()
    cell._warmup_pi_vars = []
    cell._adaptive_entropy_th = None


# ============================================================
# Phase A: 纯自监督训练
# ============================================================
def phase_a_train() -> dict[tuple[int, int], list[Cell]]:
    print("\n" + "=" * 70)
    print("Phase A: 纯自监督训练（无标签）")
    print("=" * 70)
    print(f"  input_width={PERCEPTION_WIDTH}, pi_width={PI_WIDTH}")
    print(f"  loss = MSE(decoder_output, target_data)")

    torch.manual_seed(42)
    config = create_config()

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    for pos in POSITIONS:
        cell = Cell(config)
        move_cell(cell, DEVICE)
        tile_cells[pos] = [cell]

    # === Seed ===
    print(f"\n  Seed ({SEED_STEPS} steps)...")
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=1.0, input_semantic_dropout=1.0,
    )

    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen_seed.step()
        inp_pixels, _ = split_frame(input_frame)
        tgt_pixels, _ = split_frame(target_frame)
        inp_patches = extract_patches(inp_pixels)
        tgt_patches = extract_patches(tgt_pixels)

        for pos in POSITIONS:
            inp = inp_patches[pos].to(DEVICE)
            tgt = tgt_patches[pos].to(DEVICE)
            cell = tile_cells[pos][0]

            pred = cell.predict(inp)
            err = cell.compute_error(pred, tgt)
            loss = cell.learn(err)
            z = cell.encode(inp)
            cell.record(loss, z)

    print(f"    完成 ({time.time()-t0:.1f}s)")

    # === WTA ===
    print(f"\n  WTA ({WTA_STEPS} steps)...")
    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=142,
        semantic_weight=1.0, input_semantic_dropout=1.0,
    )

    split_events: list[tuple] = []
    freeze_events: list[tuple] = []
    deepen_signals = 0

    t0 = time.time()
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        inp_pixels, _ = split_frame(input_frame)
        tgt_pixels, _ = split_frame(target_frame)
        inp_patches = extract_patches(inp_pixels)
        tgt_patches = extract_patches(tgt_pixels)

        for pos in POSITIONS:
            inp = inp_patches[pos].to(DEVICE)
            tgt = tgt_patches[pos].to(DEVICE)
            cells = tile_cells[pos]

            best_idx, best_err = 0, float("inf")
            for i, cell in enumerate(cells):
                err = perception_error(cell, inp)
                if err < best_err:
                    best_idx, best_err = i, err

            winner = cells[best_idx]

            if winner.state == CellState.ACTIVE:
                pred = winner.predict(inp)
                err = winner.compute_error(pred, tgt)
                loss = winner.learn(err)
                z = winner.encode(inp)
                winner.record(loss, z)

                if winner.should_freeze():
                    winner.freeze(z.detach())
                    freeze_events.append((step, pos, best_idx))

                if len(cells) < MAX_NODES_PER_TILE:
                    signal = winner.growth_signal()
                    if signal == GrowthSignal.EXPAND:
                        child = winner.clone_mutate()
                        move_cell(child, DEVICE)
                        cells.append(child)
                        reset_growth_state(winner)
                        split_events.append((step, pos))
                    elif signal == GrowthSignal.DEEPEN:
                        deepen_signals += 1

        if (step + 1) % 2000 == 0:
            total_n = sum(len(c) for c in tile_cells.values())
            total_f = sum(
                sum(1 for c in cs if c.state == CellState.FROZEN)
                for cs in tile_cells.values()
            )
            print(f"    Step {step+1}/{WTA_STEPS}: nodes={total_n}, "
                  f"frozen={total_f}, splits={len(split_events)}")

    t_wta = time.time() - t0
    total_nodes = sum(len(c) for c in tile_cells.values())
    total_frozen = sum(
        sum(1 for c in cs if c.state == CellState.FROZEN)
        for cs in tile_cells.values()
    )
    print(f"    完成 ({t_wta:.1f}s): nodes={total_nodes}, "
          f"frozen={total_frozen}, splits={len(split_events)}, "
          f"deepen={deepen_signals}")

    print(f"\n    Tile 节点分布:")
    for pos in POSITIONS:
        cs = tile_cells[pos]
        n_f = sum(1 for c in cs if c.state == CellState.FROZEN)
        print(f"      {pos}: {len(cs)} nodes ({n_f} frozen)")

    # 冻结所有参数
    for cs in tile_cells.values():
        for cell in cs:
            for p in cell._all_params():
                p.requires_grad = False

    return tile_cells


# ============================================================
# Phase B: 线性探针评估
# ============================================================
def encode_sample(
    tile_cells: dict[tuple[int, int], list[Cell]],
    frame_794: torch.Tensor,
) -> tuple[dict[tuple[int, int], torch.Tensor], torch.Tensor]:
    """编码一个样本：每个 tile 的 WTA winner PI + 拼接 PI。"""
    pixels, _ = split_frame(frame_794)
    patches = extract_patches(pixels)

    tile_pis: dict[tuple[int, int], torch.Tensor] = {}
    pi_list: list[torch.Tensor] = []
    for pos in POSITIONS:
        patch = patches[pos].to(DEVICE)
        cells = tile_cells[pos]

        best_err, best_z = float("inf"), None
        for cell in cells:
            err = perception_error(cell, patch)
            if err < best_err:
                best_err = err
                best_z = cell.encode(patch)

        tile_pis[pos] = best_z.detach()
        pi_list.append(best_z.detach())

    concat_pi = torch.cat(pi_list)  # 4 * PI_WIDTH = 32
    return tile_pis, concat_pi


def phase_b_linear_probe(
    tile_cells: dict[tuple[int, int], list[Cell]],
) -> dict:
    print("\n" + "=" * 70)
    print("Phase B: 线性探针评估")
    print("=" * 70)

    concat_dim = len(POSITIONS) * PI_WIDTH  # 32

    # --- 方案 1: Per-tile 探针（4 个独立探针平均）---
    tile_probes = {
        pos: nn.Linear(PI_WIDTH, 10).to(DEVICE) for pos in POSITIONS
    }
    tile_probe_opts = {
        pos: torch.optim.Adam(tile_probes[pos].parameters(), lr=PROBE_LR)
        for pos in POSITIONS
    }

    # --- 方案 2: 拼接探针（32→10）---
    concat_probe = nn.Linear(concat_dim, 10).to(DEVICE)
    concat_opt = torch.optim.Adam(concat_probe.parameters(), lr=PROBE_LR)

    # === 训练探针 ===
    print(f"\n  训练线性探针 ({PROBE_TRAIN_STEPS} steps)...")
    gen_probe = MNISTGenerator(
        block_size=1, train=True, seed=777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )

    t0 = time.time()
    for step in range(PROBE_TRAIN_STEPS):
        input_frame, _ = gen_probe.step()
        _, semantic = split_frame(input_frame)
        label = semantic.to(DEVICE)

        tile_pis, concat_pi = encode_sample(tile_cells, input_frame)

        # Per-tile probe
        for pos in POSITIONS:
            pred = tile_probes[pos](tile_pis[pos])
            loss = ((pred - label) ** 2).mean()
            tile_probe_opts[pos].zero_grad()
            loss.backward()
            tile_probe_opts[pos].step()

        # Concat probe
        pred_c = concat_probe(concat_pi)
        loss_c = ((pred_c - label) ** 2).mean()
        concat_opt.zero_grad()
        loss_c.backward()
        concat_opt.step()

    print(f"    完成 ({time.time()-t0:.1f}s)")

    # 冻结探针
    for p in tile_probes.values():
        for param in p.parameters():
            param.requires_grad = False
    for param in concat_probe.parameters():
        param.requires_grad = False

    # === 评估 ===
    print(f"\n  评估 ({EVAL_SAMPLES_PER_CLASS} 样本/类)...")
    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen_eval.reset(seed=9999)

    correct_tile = 0
    correct_concat = 0
    total = 0
    per_class_correct_tile = {c: 0 for c in range(10)}
    per_class_correct_concat = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}

    with torch.no_grad():
        for cls in range(10):
            for _ in range(EVAL_SAMPLES_PER_CLASS):
                input_frame, _ = gen_eval.step()
                true_label = input_frame[784:].argmax().item()
                tile_pis, concat_pi = encode_sample(tile_cells, input_frame)

                # Per-tile: 4 个探针输出平均
                sem_preds = []
                for pos in POSITIONS:
                    sem_preds.append(tile_probes[pos](tile_pis[pos]))
                avg_pred = torch.stack(sem_preds).mean(dim=0)
                if avg_pred.argmax().item() == true_label:
                    correct_tile += 1
                    per_class_correct_tile[true_label] += 1

                # Concat: 拼接探针
                pred_c = concat_probe(concat_pi)
                if pred_c.argmax().item() == true_label:
                    correct_concat += 1
                    per_class_correct_concat[true_label] += 1

                per_class_total[true_label] += 1
                total += 1

    acc_tile = correct_tile / total if total > 0 else 0.0
    acc_concat = correct_concat / total if total > 0 else 0.0

    per_class_acc_tile = {}
    per_class_acc_concat = {}
    for c in range(10):
        n = per_class_total[c]
        per_class_acc_tile[c] = per_class_correct_tile[c] / n if n > 0 else 0.0
        per_class_acc_concat[c] = per_class_correct_concat[c] / n if n > 0 else 0.0

    print(f"\n    Per-tile 探针准确率: {acc_tile:.1%}")
    print(f"    Concat 探针准确率:  {acc_concat:.1%}")
    print(f"\n    各类准确率 (per-tile / concat):")
    for c in range(10):
        bar_t = "█" * int(per_class_acc_tile[c] * 20)
        bar_c = "█" * int(per_class_acc_concat[c] * 20)
        print(f"      类 {c}: {per_class_acc_tile[c]:>5.1%} {bar_t}")
        print(f"            {per_class_acc_concat[c]:>5.1%} {bar_c}")

    return {
        "acc_tile": acc_tile,
        "acc_concat": acc_concat,
        "per_class_acc_tile": per_class_acc_tile,
        "per_class_acc_concat": per_class_acc_concat,
    }


# ============================================================
# Phase C: PI 空间分析
# ============================================================
def phase_c_pi_analysis(
    tile_cells: dict[tuple[int, int], list[Cell]],
) -> dict:
    print("\n" + "=" * 70)
    print("Phase C: PI 空间分析")
    print("=" * 70)

    gen_analysis = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen_analysis.reset(seed=8888)

    class_pis: dict[int, list[torch.Tensor]] = {c: [] for c in range(10)}
    n_samples = 50

    with torch.no_grad():
        for cls in range(10):
            for _ in range(n_samples):
                input_frame, _ = gen_analysis.step()
                true_label = input_frame[784:].argmax().item()
                _, concat_pi = encode_sample(tile_cells, input_frame)
                class_pis[true_label].append(concat_pi.cpu())

    # 类内方差和类间距离
    class_means = {}
    class_intra_vars = {}
    for c in range(10):
        if class_pis[c]:
            stacked = torch.stack(class_pis[c])
            class_means[c] = stacked.mean(dim=0)
            class_intra_vars[c] = stacked.var(dim=0).mean().item()

    global_mean = torch.stack(list(class_means.values())).mean(dim=0)

    inter_var = 0.0
    for c in range(10):
        inter_var += ((class_means[c] - global_mean) ** 2).mean().item()
    inter_var /= 10

    mean_intra_var = statistics.mean(class_intra_vars.values())
    fisher_ratio = inter_var / mean_intra_var if mean_intra_var > 1e-10 else float("inf")

    print(f"\n  类间方差 (inter): {inter_var:.6f}")
    print(f"  类内方差 (intra): {mean_intra_var:.6f}")
    print(f"  Fisher 判别比:    {fisher_ratio:.3f}")

    # 类间距离矩阵（显示部分）
    print(f"\n  类均值 PI (concat 32 dim, 前 4 维):")
    for c in range(10):
        vals = class_means[c][:4].tolist()
        print(f"    类 {c}: [{', '.join(f'{v:+.3f}' for v in vals)}, ...]")

    # 最近/最远类对
    min_dist, max_dist = float("inf"), 0.0
    min_pair, max_pair = (0, 0), (0, 0)
    for i in range(10):
        for j in range(i + 1, 10):
            dist = ((class_means[i] - class_means[j]) ** 2).mean().item()
            if dist < min_dist:
                min_dist, min_pair = dist, (i, j)
            if dist > max_dist:
                max_dist, max_pair = dist, (i, j)

    print(f"\n  最近类对: {min_pair} (距离 {min_dist:.6f})")
    print(f"  最远类对: {max_pair} (距离 {max_dist:.6f})")

    return {
        "inter_var": inter_var,
        "intra_var": mean_intra_var,
        "fisher_ratio": fisher_ratio,
        "class_intra_vars": class_intra_vars,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 25: 纯自监督（无语义区）PI 聚类实验")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  架构: Encoder({PERCEPTION_WIDTH}→{PI_WIDTH}) → Decoder({PI_WIDTH}→{PERCEPTION_WIDTH})")
    print(f"  训练: 纯数据重建，无标签")

    t_total = time.time()

    tile_cells = phase_a_train()
    probe_results = phase_b_linear_probe(tile_cells)
    pi_analysis = phase_c_pi_analysis(tile_cells)

    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    best_acc = max(probe_results["acc_tile"], probe_results["acc_concat"])
    criteria = [
        (f"线性探针 > 随机(10%): {best_acc:.1%}",
         best_acc > 0.10),
        (f"Fisher 判别比 > 1: {pi_analysis['fisher_ratio']:.3f}",
         pi_analysis["fisher_ratio"] > 1.0),
    ]

    all_pass = True
    for desc, passed in criteria:
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}")

    # ===== 对比总结 =====
    print("\n" + "=" * 70)
    print("对比总结")
    print("=" * 70)
    print(f"  {'方案':<30} {'准确率':>8} {'标签':>12}")
    print(f"  {'-'*52}")
    print(f"  {'Step21 (patch+共享dec+sw50)':<30} {'82.9%':>8} {'语义区':>12}")
    print(f"  {'Step23 (patch+独立head)':<30} {'83.3%':>8} {'SemHead':>12}")
    print(f"  {'-'*52}")
    print(f"  {'Step25 per-tile 探针':<30} {probe_results['acc_tile']:>7.1%} {'线性探针':>12}")
    print(f"  {'Step25 concat 探针':<30} {probe_results['acc_concat']:>7.1%} {'线性探针':>12}")
    print(f"  {'-'*52}")
    print(f"  {'随机基线':<30} {'10.0%':>8} {'—':>12}")

    gap = best_acc - 0.833
    print(f"\n  纯自监督 vs Step23 差距: {gap*100:+.1f}%")
    print(f"  Fisher 判别比: {pi_analysis['fisher_ratio']:.3f}")
    print(f"  总耗时: {t_total:.1f}s")
    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")
    print()

    return {
        "probe": probe_results,
        "pi_analysis": pi_analysis,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
