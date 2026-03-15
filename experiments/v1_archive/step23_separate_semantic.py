"""
Step 23: 语义区独立处理对照实验。

当前 Step 21 基线（82.9%）中，数据重建和语义分类共享同一 Decoder(8→206)，
8 维 PI 的有限容量在两任务间竞争。

本实验将语义从观察帧中分离，Cell 只处理纯数据（196 维），
语义分类由独立 SemHead(8→10) 完成。对比共享 vs 独立的效果。

Phase A: 独立语义头（196 输入 + SemHead）
Phase B: 基线复现（206 输入，共享 decoder，复现 Step 21）

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step23_separate_semantic.py'
"""
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.data import MNISTGenerator

# ============================================================
# 常量（与 Step 21 完全一致的控制变量）
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
SEMANTIC_WIDTH = 10
COMBINED_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 206
PI_WIDTH = 8
MAX_NODES_PER_TILE = 8

POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]

LR = 5e-4
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000
SEMANTIC_WEIGHT = 50.0
EVAL_SAMPLES_PER_CLASS = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 工具函数
# ============================================================
def create_config_data_only() -> SEIAConfig:
    """独立头配置：Cell 只处理数据，input_width=196。"""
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


def create_config_combined() -> SEIAConfig:
    """基线配置：Cell 处理数据+语义，input_width=206。"""
    return SEIAConfig(
        pi_width=PI_WIDTH,
        input_width=COMBINED_WIDTH,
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
    """794 维帧 → (28x28 像素, 10 语义)。"""
    return frame_794[:784].reshape(28, 28), frame_794[784:]


def extract_patches(pixels_28x28: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    """28x28 像素 → 4 个 196 维 patch（纯数据，不含语义）。"""
    patches = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = pixels_28x28[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = patch
    return patches


def split_patches_combined(frame_794: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    """794 维帧 → 4 个 206 维 patch（数据+语义，Step 21 方式）。"""
    pixels, semantic = split_frame(frame_794)
    patches = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = pixels[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = torch.cat([patch, semantic.clone()])
    return patches


def apply_semantic_dropout(frame_206: torch.Tensor) -> torch.Tensor:
    out = frame_206.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def perception_error_data(cell: Cell, data_patch: torch.Tensor) -> tuple[float, torch.Tensor]:
    """纯数据感知误差（196 维）。"""
    with torch.no_grad():
        pred = cell.predict(data_patch)
        err = ((pred - data_patch) ** 2).mean().item()
    return err, pred


def perception_error_combined(cell: Cell, frame_206: torch.Tensor) -> tuple[float, torch.Tensor]:
    """组合帧感知误差（只比较前 196 维数据区）。"""
    with torch.no_grad():
        pred = cell.predict(frame_206)
        err = ((pred[:PERCEPTION_WIDTH] - frame_206[:PERCEPTION_WIDTH]) ** 2).mean().item()
    return err, pred


def reset_growth_state(cell: Cell) -> None:
    cell._plateau_count = 0
    cell._pi_buffer.clear()
    cell._warmup_pi_vars = []
    cell._adaptive_entropy_th = None


def create_sem_head(device: torch.device) -> nn.Linear:
    head = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH)
    head.to(device)
    return head


def clone_sem_head(
    parent_head: nn.Linear, config: SEIAConfig, device: torch.device
) -> nn.Linear:
    """克隆+变异语义头（与 Cell.clone_mutate 一致的变异策略）。"""
    child_head = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH)
    child_head.load_state_dict(parent_head.state_dict())
    mu, sigma = config.clone_mu, config.clone_sigma
    for p in child_head.parameters():
        noise = torch.randn_like(p.data) * sigma
        p.data = p.data * (1 - mu) + noise * mu
    child_head.to(device)
    return child_head


# ============================================================
# Phase A: 独立语义头
# ============================================================
def phase_a_separate() -> dict:
    print("\n" + "=" * 70)
    print("Phase A: 独立语义头（196 输入 + SemHead）")
    print("=" * 70)
    print(f"  Cell input_width={PERCEPTION_WIDTH}, SemHead: {PI_WIDTH}→{SEMANTIC_WIDTH}")

    torch.manual_seed(42)
    config = create_config_data_only()

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    tile_heads: dict[tuple[int, int], list[nn.Linear]] = {}
    tile_head_opts: dict[tuple[int, int], list[torch.optim.Adam]] = {}

    for pos in POSITIONS:
        cell = Cell(config)
        move_cell(cell, DEVICE)
        tile_cells[pos] = [cell]

        head = create_sem_head(DEVICE)
        tile_heads[pos] = [head]
        tile_head_opts[pos] = [torch.optim.Adam(head.parameters(), lr=LR)]

    # ===== 种子训练 =====
    print(f"\n  种子训练 ({SEED_STEPS} steps)...")
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen_seed.step()
        inp_pixels, _ = split_frame(input_frame)
        tgt_pixels, tgt_semantic = split_frame(target_frame)
        inp_patches = extract_patches(inp_pixels)
        tgt_patches = extract_patches(tgt_pixels)
        tgt_sem = tgt_semantic.to(DEVICE)

        for pos in POSITIONS:
            inp = inp_patches[pos].to(DEVICE)
            tgt = tgt_patches[pos].to(DEVICE)
            cell = tile_cells[pos][0]
            head = tile_heads[pos][0]
            head_opt = tile_head_opts[pos][0]

            z = cell.encode(inp)
            data_pred = cell.decode(z)
            sem_pred = head(z)

            data_loss = ((data_pred - tgt) ** 2).mean()
            sem_loss = ((sem_pred - tgt_sem) ** 2).mean() * SEMANTIC_WEIGHT
            total_loss = data_loss + sem_loss

            cell.optimizer.zero_grad()
            head_opt.zero_grad()
            total_loss.backward()
            cell.optimizer.step()
            head_opt.step()

            cell.record(total_loss.item(), z.detach())

    t_seed = time.time() - t0
    print(f"    完成 ({t_seed:.1f}s)")

    # ===== WTA 生长 =====
    print(f"\n  WTA 生长 ({WTA_STEPS} steps)...")
    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=142,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    split_events: list[tuple] = []
    freeze_events: list[tuple] = []
    deepen_signals = 0

    t0 = time.time()
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        inp_pixels, _ = split_frame(input_frame)
        tgt_pixels, tgt_semantic = split_frame(target_frame)
        inp_patches = extract_patches(inp_pixels)
        tgt_patches = extract_patches(tgt_pixels)
        tgt_sem = tgt_semantic.to(DEVICE)

        for pos in POSITIONS:
            inp = inp_patches[pos].to(DEVICE)
            tgt = tgt_patches[pos].to(DEVICE)
            cells = tile_cells[pos]
            heads = tile_heads[pos]
            head_opts = tile_head_opts[pos]

            # WTA: 按数据感知误差选 winner
            best_idx, best_err = 0, float("inf")
            for i, cell in enumerate(cells):
                err, _ = perception_error_data(cell, inp)
                if err < best_err:
                    best_idx, best_err = i, err

            winner = cells[best_idx]
            winner_head = heads[best_idx]
            winner_opt = head_opts[best_idx]

            if winner.state == CellState.ACTIVE:
                z = winner.encode(inp)
                data_pred = winner.decode(z)
                sem_pred = winner_head(z)

                data_loss = ((data_pred - tgt) ** 2).mean()
                sem_loss = ((sem_pred - tgt_sem) ** 2).mean() * SEMANTIC_WEIGHT
                total_loss = data_loss + sem_loss

                winner.optimizer.zero_grad()
                winner_opt.zero_grad()
                total_loss.backward()
                winner.optimizer.step()
                winner_opt.step()

                loss_val = total_loss.item()
                winner.record(loss_val, z.detach())

                if winner.should_freeze():
                    winner.freeze(z.detach())
                    freeze_events.append((step, pos, best_idx))

                if len(cells) < MAX_NODES_PER_TILE:
                    signal = winner.growth_signal()
                    if signal == GrowthSignal.EXPAND:
                        child = winner.clone_mutate()
                        move_cell(child, DEVICE)
                        cells.append(child)
                        child_head = clone_sem_head(winner_head, config, DEVICE)
                        heads.append(child_head)
                        head_opts.append(
                            torch.optim.Adam(child_head.parameters(), lr=LR)
                        )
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
            print(f"    Step {step + 1}/{WTA_STEPS}: "
                  f"nodes={total_n}, frozen={total_f}, "
                  f"splits={len(split_events)}")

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

    # 推理模式
    for cs in tile_cells.values():
        for cell in cs:
            for p in cell._all_params():
                p.requires_grad = False
    for hs in tile_heads.values():
        for h in hs:
            for p in h.parameters():
                p.requires_grad = False

    # ===== 评估 =====
    print(f"\n  评估 ({EVAL_SAMPLES_PER_CLASS} 样本/类)...")
    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class_correct = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}

    with torch.no_grad():
        for cls in range(10):
            for _ in range(EVAL_SAMPLES_PER_CLASS):
                input_frame, _ = gen_eval.step()
                true_label = input_frame[784:].argmax().item()
                inp_pixels, _ = split_frame(input_frame)
                inp_patches = extract_patches(inp_pixels)

                semantic_preds = []
                for pos in POSITIONS:
                    patch = inp_patches[pos].to(DEVICE)
                    cells = tile_cells[pos]
                    heads = tile_heads[pos]

                    best_err, best_sem = float("inf"), None
                    for i, cell in enumerate(cells):
                        err, _ = perception_error_data(cell, patch)
                        if err < best_err:
                            best_err = err
                            z = cell.encode(patch)
                            best_sem = heads[i](z)
                    semantic_preds.append(best_sem)

                avg_semantic = torch.stack(semantic_preds).mean(dim=0)
                predicted = avg_semantic.argmax().item()

                if predicted == true_label:
                    correct += 1
                    per_class_correct[true_label] += 1
                per_class_total[true_label] += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    per_class_acc = {}
    for c in range(10):
        n = per_class_total[c]
        per_class_acc[c] = per_class_correct[c] / n if n > 0 else 0.0

    print(f"\n    总体准确率: {accuracy:.1%}")
    print(f"\n    各类准确率:")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"      类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {
        "accuracy": accuracy,
        "per_class_acc": per_class_acc,
        "total_nodes": total_nodes,
        "total_frozen": total_frozen,
        "split_events": len(split_events),
        "deepen_signals": deepen_signals,
        "t_seed": t_seed,
        "t_wta": t_wta,
    }


# ============================================================
# Phase B: 基线复现（Step 21 方式，共享 decoder）
# ============================================================
def phase_b_baseline() -> dict:
    print("\n" + "=" * 70)
    print("Phase B: 基线复现（206 输入，共享 decoder）")
    print("=" * 70)
    print(f"  Cell input_width={COMBINED_WIDTH}")

    torch.manual_seed(42)
    config = create_config_combined()
    train_mask = torch.ones(COMBINED_WIDTH)
    train_mask[PERCEPTION_WIDTH:] = SEMANTIC_WEIGHT
    train_mask = train_mask.to(DEVICE)

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    for pos in POSITIONS:
        cell = Cell(config)
        move_cell(cell, DEVICE)
        tile_cells[pos] = [cell]

    # ===== 种子训练 =====
    print(f"\n  种子训练 ({SEED_STEPS} steps)...")
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen_seed.step()
        input_patches = split_patches_combined(input_frame)
        target_patches = split_patches_combined(target_frame)

        for pos in POSITIONS:
            inp = apply_semantic_dropout(input_patches[pos]).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            cell = tile_cells[pos][0]

            pred = cell.predict(inp)
            err = cell.compute_error(pred, tgt, mask=train_mask)
            loss = cell.learn(err)
            z = cell.encode(inp)
            cell.record(loss, z)

    t_seed = time.time() - t0
    print(f"    完成 ({t_seed:.1f}s)")

    # ===== WTA 生长 =====
    print(f"\n  WTA 生长 ({WTA_STEPS} steps)...")
    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=142,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    split_events: list[tuple] = []
    freeze_events: list[tuple] = []
    deepen_signals = 0

    t0 = time.time()
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        input_patches = split_patches_combined(input_frame)
        target_patches = split_patches_combined(target_frame)

        for pos in POSITIONS:
            inp = apply_semantic_dropout(input_patches[pos]).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            cells = tile_cells[pos]

            best_idx, best_err = 0, float("inf")
            for i, cell in enumerate(cells):
                err, _ = perception_error_combined(cell, inp)
                if err < best_err:
                    best_idx, best_err = i, err

            winner = cells[best_idx]

            if winner.state == CellState.ACTIVE:
                pred = winner.predict(inp)
                err = winner.compute_error(pred, tgt, mask=train_mask)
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
            print(f"    Step {step + 1}/{WTA_STEPS}: "
                  f"nodes={total_n}, frozen={total_f}, "
                  f"splits={len(split_events)}")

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

    # 推理模式
    for cs in tile_cells.values():
        for cell in cs:
            for p in cell._all_params():
                p.requires_grad = False

    # ===== 评估 =====
    print(f"\n  评估 ({EVAL_SAMPLES_PER_CLASS} 样本/类)...")
    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class_correct = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}

    with torch.no_grad():
        for cls in range(10):
            for _ in range(EVAL_SAMPLES_PER_CLASS):
                input_frame, _ = gen_eval.step()
                true_label = input_frame[784:].argmax().item()
                input_patches = split_patches_combined(input_frame)

                semantic_preds = []
                for pos in POSITIONS:
                    patch = apply_semantic_dropout(input_patches[pos]).to(DEVICE)
                    cells = tile_cells[pos]

                    best_err, best_pred = float("inf"), None
                    for cell in cells:
                        err, pred = perception_error_combined(cell, patch)
                        if err < best_err:
                            best_err = err
                            best_pred = pred
                    semantic_preds.append(best_pred[PERCEPTION_WIDTH:])

                avg_semantic = torch.stack(semantic_preds).mean(dim=0)
                predicted = avg_semantic.argmax().item()

                if predicted == true_label:
                    correct += 1
                    per_class_correct[true_label] += 1
                per_class_total[true_label] += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    per_class_acc = {}
    for c in range(10):
        n = per_class_total[c]
        per_class_acc[c] = per_class_correct[c] / n if n > 0 else 0.0

    print(f"\n    总体准确率: {accuracy:.1%}")
    print(f"\n    各类准确率:")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"      类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {
        "accuracy": accuracy,
        "per_class_acc": per_class_acc,
        "total_nodes": total_nodes,
        "total_frozen": total_frozen,
        "split_events": len(split_events),
        "deepen_signals": deepen_signals,
        "t_seed": t_seed,
        "t_wta": t_wta,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 23: 语义区独立处理对照实验")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  控制变量: seed=42, lr={LR}, sw={SEMANTIC_WEIGHT}, "
          f"WTA={MAX_NODES_PER_TILE}, PI={PI_WIDTH}")

    t_total = time.time()

    result_a = phase_a_separate()
    result_b = phase_b_baseline()

    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    criteria = [
        (f"Phase A (独立头) ≥ 80%: {result_a['accuracy']:.1%}",
         result_a["accuracy"] >= 0.80),
        (f"Phase A ≥ 基线 82.9%: {result_a['accuracy']:.1%}",
         result_a["accuracy"] >= 0.829),
        (f"Phase B 复现 ≥ 80%: {result_b['accuracy']:.1%}",
         result_b["accuracy"] >= 0.80),
    ]

    all_pass = True
    for desc, passed in criteria:
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}")

    # 类均衡度对比
    import statistics
    std_a = statistics.stdev(result_a["per_class_acc"].values())
    std_b = statistics.stdev(result_b["per_class_acc"].values())

    # ===== 对比总结 =====
    print("\n" + "=" * 70)
    print("对比总结")
    print("=" * 70)
    print(f"  {'指标':<25} {'A 独立头':>10} {'B 基线':>10} {'差值':>10}")
    print(f"  {'-'*57}")
    print(f"  {'准确率':<25} {result_a['accuracy']:>9.1%} {result_b['accuracy']:>9.1%} "
          f"{(result_a['accuracy'] - result_b['accuracy'])*100:>+9.1f}%")
    print(f"  {'类间标准差':<25} {std_a:>10.3f} {std_b:>10.3f} "
          f"{std_a - std_b:>+10.3f}")
    print(f"  {'总节点':<25} {result_a['total_nodes']:>10} {result_b['total_nodes']:>10}")
    print(f"  {'冻结':<25} {result_a['total_frozen']:>10} {result_b['total_frozen']:>10}")
    print(f"  {'分裂事件':<25} {result_a['split_events']:>10} {result_b['split_events']:>10}")
    print(f"  {'Encoder input_width':<25} {PERCEPTION_WIDTH:>10} {COMBINED_WIDTH:>10}")
    print(f"  {'Decoder output_width':<25} {PERCEPTION_WIDTH:>10} {COMBINED_WIDTH:>10}")

    print(f"\n  各类准确率对比:")
    print(f"  {'类':<6} {'A 独立头':>10} {'B 基线':>10} {'差值':>10}")
    print(f"  {'-'*38}")
    for c in range(10):
        a_acc = result_a["per_class_acc"][c]
        b_acc = result_b["per_class_acc"][c]
        print(f"  {c:<6} {a_acc:>9.1%} {b_acc:>9.1%} {(a_acc - b_acc)*100:>+9.1f}%")

    print(f"\n  总耗时: {t_total:.1f}s")
    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")
    print()

    return {"phase_a": result_a, "phase_b": result_b, "all_pass": all_pass}


if __name__ == "__main__":
    results = main()
