"""
Step 27B: CIFAR-10 — SEIA 架构在复杂 2D 数据上的泛化验证。

核心问题：PI=8 在 768 维 patch 上是否太激进？PI=32（与 MNIST 同压缩比）能否大幅改善？

Phase A: Patch + 监督, PI=8  (压缩比 96:1)
Phase B: Patch + 监督, PI=32 (压缩比 24:1)
Phase C: Patch + 纯自监督, PI=8
Phase D: Patch + 纯自监督, PI=32

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step27b_cifar10.py'
"""
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.data import CIFAR10Generator

# ============================================================
# 常量
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
IMAGE_H, IMAGE_W, IMAGE_C = 32, 32, 3
PATCH_H, PATCH_W = IMAGE_H // GRID_ROWS, IMAGE_W // GRID_COLS
PERCEPTION_WIDTH = PATCH_H * PATCH_W * IMAGE_C  # 16*16*3 = 768
SEMANTIC_WIDTH = 10
MAX_WTA_NODES = 8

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
def create_config(pi_width: int) -> SEIAConfig:
    return SEIAConfig(
        pi_width=pi_width,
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


def reset_growth_state(cell: Cell) -> None:
    cell._plateau_count = 0
    cell._pi_buffer.clear()
    cell._warmup_pi_vars = []
    cell._adaptive_entropy_th = None


def extract_pixels(frame: torch.Tensor) -> torch.Tensor:
    """frame = [3072 pixels | 10 semantic] → 3072 pixels as (32,32,3)."""
    return frame[:IMAGE_H * IMAGE_W * IMAGE_C].reshape(IMAGE_H, IMAGE_W, IMAGE_C)


def extract_label_vec(frame: torch.Tensor) -> torch.Tensor:
    return frame[IMAGE_H * IMAGE_W * IMAGE_C:]


def extract_patches(image_hwc: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    patches = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = image_hwc[
                r * PATCH_H: (r + 1) * PATCH_H,
                c * PATCH_W: (c + 1) * PATCH_W,
                :,
            ].reshape(-1)
            patches[(r, c)] = patch
    return patches


def perception_error(cell: Cell, patch: torch.Tensor) -> float:
    with torch.no_grad():
        pred = cell.predict(patch)
        return ((pred - patch) ** 2).mean().item()


# ============================================================
# 通用训练 + 评估（监督 + 独立语义头）
# ============================================================
def train_and_eval_supervised(pi_width: int, label: str) -> dict:
    print(f"\n{'=' * 70}")
    print(f"{label}")
    print(f"{'=' * 70}")
    print(f"  CIFAR-10 2x2, patch={PERCEPTION_WIDTH}, PI={pi_width}, 压缩比={PERCEPTION_WIDTH//pi_width}:1")

    torch.manual_seed(42)
    config = create_config(pi_width)

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    tile_heads: dict[tuple[int, int], list[nn.Linear]] = {}
    tile_head_opts: dict[tuple[int, int], list[torch.optim.Adam]] = {}

    for pos in POSITIONS:
        c = Cell(config)
        move_cell(c, DEVICE)
        tile_cells[pos] = [c]
        h = nn.Linear(pi_width, SEMANTIC_WIDTH).to(DEVICE)
        tile_heads[pos] = [h]
        tile_head_opts[pos] = [torch.optim.Adam(h.parameters(), lr=LR)]

    gen = CIFAR10Generator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)

    # --- Seed ---
    print(f"\n  Seed ({SEED_STEPS} steps)...")
    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen.step()
        img_in = extract_pixels(input_frame).to(DEVICE)
        img_tgt = extract_pixels(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)
        patches_in = extract_patches(img_in)
        patches_tgt = extract_patches(img_tgt)

        for pos in POSITIONS:
            cell = tile_cells[pos][0]
            head = tile_heads[pos][0]
            pred = cell.predict(patches_in[pos])
            data_err = ((pred - patches_tgt[pos]) ** 2).mean()
            z = cell.encode(patches_in[pos])
            sem_pred = head(z)
            sem_err = ((sem_pred - label_tgt) ** 2).mean()
            loss = data_err + sem_err
            cell.optimizer.zero_grad()
            tile_head_opts[pos][0].zero_grad()
            loss.backward()
            cell.optimizer.step()
            tile_head_opts[pos][0].step()
            cell.record(data_err.item(), z.detach())

    print(f"  Seed 完成 ({time.time()-t0:.1f}s)")

    # --- WTA ---
    print(f"\n  WTA ({WTA_STEPS} steps)...")
    gen_wta = CIFAR10Generator(block_size=BLOCK_SIZE, seed=142, semantic_weight=1.0, input_semantic_dropout=1.0)
    split_events = 0
    t0 = time.time()

    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        img_in = extract_pixels(input_frame).to(DEVICE)
        img_tgt = extract_pixels(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)
        patches_in = extract_patches(img_in)
        patches_tgt = extract_patches(img_tgt)

        for pos in POSITIONS:
            cells = tile_cells[pos]
            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error(c, patches_in[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci

            winner = cells[best_idx]
            head = tile_heads[pos][best_idx]
            head_opt = tile_head_opts[pos][best_idx]

            if winner.state == CellState.ACTIVE:
                pred = winner.predict(patches_in[pos])
                data_err = ((pred - patches_tgt[pos]) ** 2).mean()
                z = winner.encode(patches_in[pos])
                sem_pred = head(z)
                sem_err = ((sem_pred - label_tgt) ** 2).mean()
                loss = data_err + sem_err
                winner.optimizer.zero_grad()
                head_opt.zero_grad()
                loss.backward()
                winner.optimizer.step()
                head_opt.step()
                winner.record(data_err.item(), z.detach())

                signal = winner.growth_signal()
                if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                    child = winner.clone_mutate()
                    move_cell(child, DEVICE)
                    cells.append(child)
                    ch = nn.Linear(pi_width, SEMANTIC_WIDTH).to(DEVICE)
                    ch.load_state_dict(head.state_dict())
                    tile_heads[pos].append(ch)
                    tile_head_opts[pos].append(torch.optim.Adam(ch.parameters(), lr=LR))
                    reset_growth_state(winner)
                    split_events += 1

        if (step + 1) % 2000 == 0:
            total_nodes = sum(len(v) for v in tile_cells.values())
            print(f"    Step {step+1}/{WTA_STEPS}: nodes={total_nodes}, splits={split_events}")

    total_nodes = sum(len(v) for v in tile_cells.values())
    print(f"  WTA 完成 ({time.time()-t0:.1f}s): nodes={total_nodes}, splits={split_events}")

    # --- 评估 ---
    gen_eval = CIFAR10Generator(block_size=1, train=False, seed=7777, semantic_weight=1.0, input_semantic_dropout=0.0)
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            img = extract_pixels(input_frame).to(DEVICE)
            true_label = extract_label_vec(input_frame).argmax().item()
            patches = extract_patches(img)

            votes = torch.zeros(SEMANTIC_WIDTH, device=DEVICE)
            for pos in POSITIONS:
                cells = tile_cells[pos]
                heads = tile_heads[pos]
                best_idx, best_err = 0, float("inf")
                for ci, c in enumerate(cells):
                    e = perception_error(c, patches[pos])
                    if e < best_err:
                        best_err = e
                        best_idx = ci
                z = cells[best_idx].encode(patches[pos])
                votes += heads[best_idx](z)

            pred_label = votes.argmax().item()
            if pred_label == true_label:
                correct += 1
                per_class[true_label][0] += 1
            per_class[true_label][1] += 1
            total += 1

    acc = correct / total if total > 0 else 0.0
    per_class_acc = {c: per_class[c][0] / per_class[c][1] if per_class[c][1] > 0 else 0.0 for c in range(10)}

    print(f"\n  准确率: {acc:.1%}")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"    类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {
        "accuracy": acc, "per_class_acc": per_class_acc,
        "pi_width": pi_width, "nodes": total_nodes, "splits": split_events,
    }


# ============================================================
# 通用训练 + 评估（纯自监督 + 线性探针）
# ============================================================
def train_and_eval_selfsupervised(pi_width: int, label: str) -> dict:
    print(f"\n{'=' * 70}")
    print(f"{label}")
    print(f"{'=' * 70}")
    print(f"  CIFAR-10 2x2, patch={PERCEPTION_WIDTH}, PI={pi_width}, 纯数据重建")

    torch.manual_seed(42)
    config = create_config(pi_width)

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    for pos in POSITIONS:
        c = Cell(config)
        move_cell(c, DEVICE)
        tile_cells[pos] = [c]

    # --- Seed ---
    gen = CIFAR10Generator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)
    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen.step()
        img_in = extract_pixels(input_frame).to(DEVICE)
        img_tgt = extract_pixels(target_frame).to(DEVICE)
        patches_in = extract_patches(img_in)
        patches_tgt = extract_patches(img_tgt)
        for pos in POSITIONS:
            cell = tile_cells[pos][0]
            pred = cell.predict(patches_in[pos])
            err = ((pred - patches_tgt[pos]) ** 2).mean()
            cell.optimizer.zero_grad()
            err.backward()
            cell.optimizer.step()
            z = cell.encode(patches_in[pos])
            cell.record(err.item(), z.detach())

    # --- WTA ---
    gen_wta = CIFAR10Generator(block_size=BLOCK_SIZE, seed=142, semantic_weight=1.0, input_semantic_dropout=1.0)
    split_events = 0
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        img_in = extract_pixels(input_frame).to(DEVICE)
        img_tgt = extract_pixels(target_frame).to(DEVICE)
        patches_in = extract_patches(img_in)
        patches_tgt = extract_patches(img_tgt)

        for pos in POSITIONS:
            cells = tile_cells[pos]
            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error(c, patches_in[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci
            winner = cells[best_idx]
            if winner.state == CellState.ACTIVE:
                pred = winner.predict(patches_in[pos])
                err = ((pred - patches_tgt[pos]) ** 2).mean()
                winner.optimizer.zero_grad()
                err.backward()
                winner.optimizer.step()
                z = winner.encode(patches_in[pos])
                winner.record(err.item(), z.detach())
                signal = winner.growth_signal()
                if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                    child = winner.clone_mutate()
                    move_cell(child, DEVICE)
                    cells.append(child)
                    reset_growth_state(winner)
                    split_events += 1

        if (step + 1) % 2000 == 0:
            total_nodes = sum(len(v) for v in tile_cells.values())
            print(f"    Step {step+1}/{WTA_STEPS}: nodes={total_nodes}, splits={split_events}")

    total_nodes = sum(len(v) for v in tile_cells.values())
    print(f"  训练完成 ({time.time()-t0:.1f}s): nodes={total_nodes}, splits={split_events}")

    # 冻结
    for cs in tile_cells.values():
        for c in cs:
            for p in c._all_params():
                p.requires_grad = False

    # --- 线性探针 ---
    concat_dim = len(POSITIONS) * pi_width
    tile_probes = {pos: nn.Linear(pi_width, 10).to(DEVICE) for pos in POSITIONS}
    tile_probe_opts = {pos: torch.optim.Adam(tile_probes[pos].parameters(), lr=PROBE_LR) for pos in POSITIONS}
    concat_probe = nn.Linear(concat_dim, 10).to(DEVICE)
    concat_opt = torch.optim.Adam(concat_probe.parameters(), lr=PROBE_LR)

    gen_probe = CIFAR10Generator(block_size=1, seed=777, semantic_weight=1.0, input_semantic_dropout=0.0)
    print(f"  训练探针 ({PROBE_TRAIN_STEPS} steps)...")
    t0_probe = time.time()

    for step in range(PROBE_TRAIN_STEPS):
        input_frame, _ = gen_probe.step()
        img = extract_pixels(input_frame).to(DEVICE)
        label_vec = extract_label_vec(input_frame).to(DEVICE)
        patches = extract_patches(img)

        pi_list = []
        for pos in POSITIONS:
            cells = tile_cells[pos]
            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error(c, patches[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci
            z = cells[best_idx].encode(patches[pos]).detach()
            pi_list.append(z)
            tp = tile_probes[pos](z)
            loss_t = ((tp - label_vec) ** 2).mean()
            tile_probe_opts[pos].zero_grad()
            loss_t.backward()
            tile_probe_opts[pos].step()

        concat_pi = torch.cat(pi_list)
        cp = concat_probe(concat_pi)
        loss_c = ((cp - label_vec) ** 2).mean()
        concat_opt.zero_grad()
        loss_c.backward()
        concat_opt.step()

    print(f"  探针训练完成 ({time.time()-t0_probe:.1f}s)")

    # 评估
    gen_eval = CIFAR10Generator(block_size=1, train=False, seed=7777, semantic_weight=1.0, input_semantic_dropout=0.0)
    gen_eval.reset(seed=9999)
    correct_tile = 0
    correct_concat = 0
    total = 0
    per_class_concat = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            img = extract_pixels(input_frame).to(DEVICE)
            true_label = extract_label_vec(input_frame).argmax().item()
            patches = extract_patches(img)

            tile_votes = torch.zeros(10, device=DEVICE)
            pi_list = []
            for pos in POSITIONS:
                cells = tile_cells[pos]
                best_idx, best_err = 0, float("inf")
                for ci, c in enumerate(cells):
                    e = perception_error(c, patches[pos])
                    if e < best_err:
                        best_err = e
                        best_idx = ci
                z = cells[best_idx].encode(patches[pos])
                pi_list.append(z)
                tile_votes += tile_probes[pos](z)

            if tile_votes.argmax().item() == true_label:
                correct_tile += 1

            concat_pi = torch.cat(pi_list)
            if concat_probe(concat_pi).argmax().item() == true_label:
                correct_concat += 1
                per_class_concat[true_label][0] += 1
            per_class_concat[true_label][1] += 1
            total += 1

    acc_tile = correct_tile / total
    acc_concat = correct_concat / total
    per_class_acc = {c: per_class_concat[c][0] / per_class_concat[c][1]
                     if per_class_concat[c][1] > 0 else 0.0 for c in range(10)}

    print(f"\n  Per-tile 探针: {acc_tile:.1%}")
    print(f"  Concat 探针:  {acc_concat:.1%}")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"    类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {
        "acc_tile": acc_tile, "acc_concat": acc_concat,
        "per_class_acc": per_class_acc, "pi_width": pi_width,
        "nodes": total_nodes, "splits": split_events,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 27B: CIFAR-10 — SEIA 架构泛化验证")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  图像: {IMAGE_H}x{IMAGE_W}x{IMAGE_C} = {IMAGE_H*IMAGE_W*IMAGE_C}")
    print(f"  Patch: {GRID_ROWS}x{GRID_COLS}, 每 patch {PERCEPTION_WIDTH} dim")

    t_total = time.time()

    res_a = train_and_eval_supervised(pi_width=8, label="Phase A: Patch + 监督, PI=8")
    res_b = train_and_eval_supervised(pi_width=32, label="Phase B: Patch + 监督, PI=32")
    res_c = train_and_eval_selfsupervised(pi_width=8, label="Phase C: Patch + 自监督, PI=8")
    res_d = train_and_eval_selfsupervised(pi_width=32, label="Phase D: Patch + 自监督, PI=32")

    t_total = time.time() - t_total

    # ===== 汇总 =====
    print(f"\n{'=' * 70}")
    print("汇总对比")
    print(f"{'=' * 70}")
    print(f"  {'方案':<50} {'准确率':>8}")
    print(f"  {'-'*60}")
    print(f"  {'Phase A: 监督 PI=8 (96:1)':<50} {res_a['accuracy']:>7.1%}")
    print(f"  {'Phase B: 监督 PI=32 (24:1)':<50} {res_b['accuracy']:>7.1%}")
    diff_pi = res_b['accuracy'] - res_a['accuracy']
    print(f"  {'  → PI=32 vs PI=8 (监督)':<50} {diff_pi:>+7.1%}")
    print(f"  {'-'*60}")
    print(f"  {'Phase C: 自监督 PI=8 concat':<50} {res_c['acc_concat']:>7.1%}")
    print(f"  {'Phase C: 自监督 PI=8 per-tile':<50} {res_c['acc_tile']:>7.1%}")
    print(f"  {'Phase D: 自监督 PI=32 concat':<50} {res_d['acc_concat']:>7.1%}")
    print(f"  {'Phase D: 自监督 PI=32 per-tile':<50} {res_d['acc_tile']:>7.1%}")
    diff_pi_ss = res_d['acc_concat'] - res_c['acc_concat']
    print(f"  {'  → PI=32 vs PI=8 concat (自监督)':<50} {diff_pi_ss:>+7.1%}")
    print(f"  {'-'*60}")
    print(f"  MNIST 对照: 监督 83.3%, 自监督 concat 69.7% (PI=8, patch=196)")
    print(f"  {'-'*60}")
    print(f"  总耗时: {t_total:.1f}s\n")

    return {"A": res_a, "B": res_b, "C": res_c, "D": res_d}


if __name__ == "__main__":
    main()
