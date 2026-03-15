"""
Step 28: AutoTiler — 自动视野扩展验证。

给定输入长度和节点视野宽度，自动计算 tile 布局。
Full 模式一次铺满 vs Grow 模式误差驱动扩展。

Phase A: MNIST Full 模式（基线复现）
Phase B: MNIST Grow 模式
Phase C: CIFAR-10 Full 模式（核心验证：PI=8 在 196 维 tile 上是否恢复）
Phase D: CIFAR-10 Grow 模式

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 -u experiments/step28_autotile.py'
"""
import sys
import time

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.tiler import AutoTiler
from src.data import MNISTGenerator, CIFAR10Generator

# ============================================================
# 常量
# ============================================================
PI_WIDTH = 8
NODE_WIDTH = 196
SEMANTIC_WIDTH = 10
MAX_WTA_NODES = 8

LR = 5e-4
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000

EVAL_SAMPLES_PER_CLASS = 100
GROW_PATIENCE = 300
GROW_THRESHOLD = 0.02
NEW_TILE_SEED_STEPS = 500

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 工具函数
# ============================================================
def create_config() -> SEIAConfig:
    return SEIAConfig(
        pi_width=PI_WIDTH,
        input_width=NODE_WIDTH,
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


def perception_error(cell: Cell, tile_data: torch.Tensor) -> float:
    with torch.no_grad():
        pred = cell.predict(tile_data)
        return ((pred - tile_data) ** 2).mean().item()


def init_tile(pos: int, tile_cells, tile_heads, tile_head_opts):
    """为新 tile 初始化 Cell 和语义头。"""
    config = create_config()
    c = Cell(config)
    move_cell(c, DEVICE)
    tile_cells[pos] = [c]
    h = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH).to(DEVICE)
    tile_heads[pos] = [h]
    tile_head_opts[pos] = [torch.optim.Adam(h.parameters(), lr=LR)]


def evaluate_supervised(tiler, tile_cells, tile_heads, gen_class, gen_kwargs,
                        extract_pixels_fn, extract_label_fn, n_classes=10):
    """通用监督评估：各 tile 语义头投票。"""
    gen_eval = gen_class(**gen_kwargs)
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class = {c: [0, 0] for c in range(n_classes)}

    with torch.no_grad():
        for _ in range(n_classes * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            pixels = extract_pixels_fn(input_frame).to(DEVICE)
            true_label = extract_label_fn(input_frame).argmax().item()

            tiles = tiler.extract(pixels)
            votes = torch.zeros(SEMANTIC_WIDTH, device=DEVICE)

            for pos in range(tiler.active_tiles):
                cells = tile_cells[pos]
                heads = tile_heads[pos]
                best_idx, best_err = 0, float("inf")
                for ci, c in enumerate(cells):
                    e = perception_error(c, tiles[pos])
                    if e < best_err:
                        best_err = e
                        best_idx = ci
                z = cells[best_idx].encode(tiles[pos])
                votes += heads[best_idx](z)

            pred_label = votes.argmax().item()
            if pred_label == true_label:
                correct += 1
                per_class[true_label][0] += 1
            per_class[true_label][1] += 1
            total += 1

    acc = correct / total if total > 0 else 0.0
    return acc, per_class


# ============================================================
# 训练函数（监督 + 独立语义头）
# ============================================================
def train_supervised(tiler: AutoTiler, gen_class, gen_kwargs,
                     extract_pixels_fn, extract_label_fn,
                     label: str, dataset_name: str):
    print(f"\n{'=' * 70}")
    print(f"{label}")
    print(f"{'=' * 70}")
    print(f"  数据集: {dataset_name}, input_dim={tiler.input_dim}, "
          f"node_width={tiler.node_width}, max_tiles={tiler.max_tiles}")
    print(f"  模式: {tiler.mode}, 初始 active={tiler.active_tiles}")
    print(f"  PI={PI_WIDTH}, 压缩比={NODE_WIDTH//PI_WIDTH}:1")

    torch.manual_seed(42)

    tile_cells: dict[int, list[Cell]] = {}
    tile_heads: dict[int, list[nn.Linear]] = {}
    tile_head_opts: dict[int, list[torch.optim.Adam]] = {}

    for pos in range(tiler.active_tiles):
        init_tile(pos, tile_cells, tile_heads, tile_head_opts)

    gen = gen_class(**{**gen_kwargs, "seed": 42, "input_semantic_dropout": 1.0})

    # --- Seed ---
    print(f"\n  Seed ({SEED_STEPS} steps, {tiler.active_tiles} tiles)...")
    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen.step()
        pixels_in = extract_pixels_fn(input_frame).to(DEVICE)
        pixels_tgt = extract_pixels_fn(target_frame).to(DEVICE)
        label_tgt = extract_label_fn(target_frame).to(DEVICE)

        tiles_in = tiler.extract(pixels_in)
        tiles_tgt = tiler.extract(pixels_tgt)

        for pos in range(tiler.active_tiles):
            cell = tile_cells[pos][0]
            head = tile_heads[pos][0]

            pred = cell.predict(tiles_in[pos])
            data_err = ((pred - tiles_tgt[pos]) ** 2).mean()
            z = cell.encode(tiles_in[pos])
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
    gen_wta = gen_class(**{**gen_kwargs, "seed": 142, "input_semantic_dropout": 1.0})
    split_events = 0
    grow_events = []
    t0 = time.time()

    print(f"\n  WTA ({WTA_STEPS} steps)...")
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        pixels_in = extract_pixels_fn(input_frame).to(DEVICE)
        pixels_tgt = extract_pixels_fn(target_frame).to(DEVICE)
        label_tgt = extract_label_fn(target_frame).to(DEVICE)

        tiles_in = tiler.extract(pixels_in)
        tiles_tgt = tiler.extract(pixels_tgt)

        step_errors = []
        for pos in range(tiler.active_tiles):
            if pos not in tile_cells:
                continue
            cells = tile_cells[pos]
            heads = tile_heads[pos]
            head_opts = tile_head_opts[pos]

            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error(c, tiles_in[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci

            step_errors.append(best_err)
            winner = cells[best_idx]
            head = heads[best_idx]
            head_opt = head_opts[best_idx]

            if winner.state == CellState.ACTIVE:
                pred = winner.predict(tiles_in[pos])
                data_err = ((pred - tiles_tgt[pos]) ** 2).mean()
                z = winner.encode(tiles_in[pos])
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
                    ch = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH).to(DEVICE)
                    ch.load_state_dict(head.state_dict())
                    heads.append(ch)
                    head_opts.append(torch.optim.Adam(ch.parameters(), lr=LR))
                    reset_growth_state(winner)
                    split_events += 1

        # Grow 模式：检查是否需要扩展 tile
        if step_errors:
            avg_err = sum(step_errors) / len(step_errors)
            grew = tiler.record_error(avg_err, step=step)
            if grew:
                new_pos = tiler.active_tiles - 1
                init_tile(new_pos, tile_cells, tile_heads, tile_head_opts)
                grow_events.append({
                    "step": step, "new_tiles": tiler.active_tiles,
                    "coverage": f"{tiler.coverage_ratio:.1%}"
                })
                print(f"    [GROW] Step {step}: tile {new_pos} 激活, "
                      f"active={tiler.active_tiles}/{tiler.max_tiles}, "
                      f"coverage={tiler.coverage_ratio:.1%}")

        if (step + 1) % 2000 == 0:
            total_nodes = sum(len(v) for v in tile_cells.values())
            print(f"    Step {step+1}/{WTA_STEPS}: tiles={tiler.active_tiles}, "
                  f"nodes={total_nodes}, splits={split_events}")

    total_nodes = sum(len(v) for v in tile_cells.values())
    print(f"  WTA 完成 ({time.time()-t0:.1f}s): tiles={tiler.active_tiles}, "
          f"nodes={total_nodes}, splits={split_events}")

    # --- 评估 ---
    acc, per_class = evaluate_supervised(
        tiler, tile_cells, tile_heads,
        gen_class, {**gen_kwargs, "seed": 7777, "input_semantic_dropout": 0.0},
        extract_pixels_fn, extract_label_fn,
    )

    per_class_acc = {c: per_class[c][0] / per_class[c][1]
                     if per_class[c][1] > 0 else 0.0 for c in range(10)}

    print(f"\n  准确率: {acc:.1%}")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"    类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {
        "accuracy": acc, "per_class_acc": per_class_acc,
        "nodes": total_nodes, "splits": split_events,
        "tiles": tiler.active_tiles, "grow_events": grow_events,
        "mode": tiler.mode,
    }


# ============================================================
# MNIST 辅助
# ============================================================
MNIST_INPUT_DIM = 784
MNIST_SEMANTIC_WIDTH = 10


def mnist_extract_pixels(frame: torch.Tensor) -> torch.Tensor:
    return frame[:MNIST_INPUT_DIM]


def mnist_extract_label(frame: torch.Tensor) -> torch.Tensor:
    return frame[MNIST_INPUT_DIM:]


def mnist_gen_kwargs(train=True):
    return {
        "block_size": BLOCK_SIZE,
        "train": train,
        "semantic_weight": 1.0,
    }


# ============================================================
# CIFAR-10 辅助
# ============================================================
CIFAR_INPUT_DIM = 32 * 32 * 3  # 3072


def cifar_extract_pixels(frame: torch.Tensor) -> torch.Tensor:
    return frame[:CIFAR_INPUT_DIM]


def cifar_extract_label(frame: torch.Tensor) -> torch.Tensor:
    return frame[CIFAR_INPUT_DIM:]


def cifar_gen_kwargs(train=True):
    return {
        "block_size": BLOCK_SIZE,
        "train": train,
        "semantic_weight": 1.0,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 28: AutoTiler — 自动视野扩展验证")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  PI={PI_WIDTH}, node_width={NODE_WIDTH}")

    t_total = time.time()
    results = {}

    # --- Phase A: MNIST Full ---
    tiler_a = AutoTiler(MNIST_INPUT_DIM, NODE_WIDTH, mode="full")
    results["A"] = train_supervised(
        tiler_a, MNISTGenerator, mnist_gen_kwargs(),
        mnist_extract_pixels, mnist_extract_label,
        "Phase A: MNIST Full 模式", "MNIST",
    )

    # --- Phase B: MNIST Grow ---
    tiler_b = AutoTiler(MNIST_INPUT_DIM, NODE_WIDTH, mode="grow",
                        grow_patience=GROW_PATIENCE, grow_threshold=GROW_THRESHOLD)
    results["B"] = train_supervised(
        tiler_b, MNISTGenerator, mnist_gen_kwargs(),
        mnist_extract_pixels, mnist_extract_label,
        "Phase B: MNIST Grow 模式", "MNIST",
    )

    # --- Phase C: CIFAR-10 Full ---
    tiler_c = AutoTiler(CIFAR_INPUT_DIM, NODE_WIDTH, mode="full")
    results["C"] = train_supervised(
        tiler_c, CIFAR10Generator, cifar_gen_kwargs(),
        cifar_extract_pixels, cifar_extract_label,
        "Phase C: CIFAR-10 Full 模式", "CIFAR-10",
    )

    # --- Phase D: CIFAR-10 Grow ---
    tiler_d = AutoTiler(CIFAR_INPUT_DIM, NODE_WIDTH, mode="grow",
                        grow_patience=GROW_PATIENCE, grow_threshold=GROW_THRESHOLD)
    results["D"] = train_supervised(
        tiler_d, CIFAR10Generator, cifar_gen_kwargs(),
        cifar_extract_pixels, cifar_extract_label,
        "Phase D: CIFAR-10 Grow 模式", "CIFAR-10",
    )

    t_total = time.time() - t_total

    # ===== 汇总 =====
    print(f"\n{'=' * 70}")
    print("汇总对比")
    print(f"{'=' * 70}")
    print(f"  {'方案':<55} {'准确率':>8} {'tiles':>6} {'nodes':>6}")
    print(f"  {'-'*80}")
    for key, lbl in [
        ("A", "Phase A: MNIST Full"),
        ("B", "Phase B: MNIST Grow"),
        ("C", "Phase C: CIFAR-10 Full"),
        ("D", "Phase D: CIFAR-10 Grow"),
    ]:
        r = results[key]
        print(f"  {lbl:<55} {r['accuracy']:>7.1%} {r['tiles']:>6} {r['nodes']:>6}")

    print(f"  {'-'*80}")

    diff_mnist = results["B"]["accuracy"] - results["A"]["accuracy"]
    print(f"  {'  → MNIST Grow vs Full':<55} {diff_mnist:>+7.1%}")

    diff_cifar = results["D"]["accuracy"] - results["C"]["accuracy"]
    print(f"  {'  → CIFAR-10 Grow vs Full':<55} {diff_cifar:>+7.1%}")

    print(f"  {'-'*80}")
    print(f"  对照基线: MNIST Step23=83.3%, CIFAR-10 Step27B(PI=8)=11.4%")
    print(f"  {'-'*80}")

    # Grow 事件汇总
    for key in ["B", "D"]:
        evts = results[key]["grow_events"]
        if evts:
            ds = "MNIST" if key == "B" else "CIFAR-10"
            print(f"\n  {ds} Grow 事件:")
            for e in evts:
                print(f"    Step {e['step']:>5}: tiles={e['new_tiles']}, coverage={e['coverage']}")

    print(f"\n  总耗时: {t_total:.1f}s\n")

    return results


if __name__ == "__main__":
    main()
