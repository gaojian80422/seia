"""
Step 29: AutoTiler + PI 宽度扫描。

在 AutoTiler Full 模式下，对比 PI=8, 16, 32, 64 对 MNIST 和 CIFAR-10 的影响。
验证 PI 容量与准确率的关系。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 -u experiments/step29_autotile_pi_sweep.py'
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
NODE_WIDTH = 196
SEMANTIC_WIDTH = 10
MAX_WTA_NODES = 8
PI_VALUES = [8, 16, 32]

LR = 5e-4
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000

EVAL_SAMPLES_PER_CLASS = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MNIST_INPUT_DIM = 784
CIFAR_INPUT_DIM = 32 * 32 * 3  # 3072


# ============================================================
# 工具函数
# ============================================================
def create_config(pi_width: int) -> SEIAConfig:
    return SEIAConfig(
        pi_width=pi_width,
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


def init_tile(pos, pi_width, tile_cells, tile_heads, tile_head_opts):
    config = create_config(pi_width)
    c = Cell(config)
    move_cell(c, DEVICE)
    tile_cells[pos] = [c]
    h = nn.Linear(pi_width, SEMANTIC_WIDTH).to(DEVICE)
    tile_heads[pos] = [h]
    tile_head_opts[pos] = [torch.optim.Adam(h.parameters(), lr=LR)]


# ============================================================
# 通用训练+评估（监督，AutoTiler Full）
# ============================================================
def train_and_eval(pi_width: int, tiler: AutoTiler,
                   gen_class, gen_kwargs,
                   extract_pixels_fn, extract_label_fn,
                   label: str):
    print(f"\n{'=' * 70}")
    print(f"{label}")
    print(f"{'=' * 70}")
    ratio = NODE_WIDTH / pi_width
    print(f"  PI={pi_width}, node_width={NODE_WIDTH}, 压缩比={ratio:.1f}:1, "
          f"tiles={tiler.max_tiles}")

    torch.manual_seed(42)

    tile_cells: dict[int, list[Cell]] = {}
    tile_heads: dict[int, list[nn.Linear]] = {}
    tile_head_opts: dict[int, list[torch.optim.Adam]] = {}

    for pos in range(tiler.active_tiles):
        init_tile(pos, pi_width, tile_cells, tile_heads, tile_head_opts)

    gen = gen_class(**{**gen_kwargs, "seed": 42, "input_semantic_dropout": 1.0})

    # --- Seed ---
    print(f"  Seed ({SEED_STEPS} steps)...", end=" ", flush=True)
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

    print(f"({time.time()-t0:.1f}s)")

    # --- WTA ---
    gen_wta = gen_class(**{**gen_kwargs, "seed": 142, "input_semantic_dropout": 1.0})
    split_events = 0
    t0 = time.time()

    print(f"  WTA ({WTA_STEPS} steps)...", end=" ", flush=True)
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        pixels_in = extract_pixels_fn(input_frame).to(DEVICE)
        pixels_tgt = extract_pixels_fn(target_frame).to(DEVICE)
        label_tgt = extract_label_fn(target_frame).to(DEVICE)

        tiles_in = tiler.extract(pixels_in)
        tiles_tgt = tiler.extract(pixels_tgt)

        for pos in range(tiler.active_tiles):
            cells = tile_cells[pos]
            heads = tile_heads[pos]
            head_opts = tile_head_opts[pos]

            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error(c, tiles_in[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci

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
                    ch = nn.Linear(pi_width, SEMANTIC_WIDTH).to(DEVICE)
                    ch.load_state_dict(head.state_dict())
                    heads.append(ch)
                    head_opts.append(torch.optim.Adam(ch.parameters(), lr=LR))
                    reset_growth_state(winner)
                    split_events += 1

    total_nodes = sum(len(v) for v in tile_cells.values())
    print(f"({time.time()-t0:.1f}s) nodes={total_nodes}, splits={split_events}")

    # --- 评估 ---
    gen_eval = gen_class(**{**gen_kwargs, "seed": 7777, "input_semantic_dropout": 0.0})
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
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
    per_class_acc = {c: per_class[c][0] / per_class[c][1]
                     if per_class[c][1] > 0 else 0.0 for c in range(10)}

    print(f"  准确率: {acc:.1%}")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"    类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {
        "accuracy": acc, "per_class_acc": per_class_acc,
        "pi_width": pi_width, "nodes": total_nodes, "splits": split_events,
        "compression": ratio,
    }


# ============================================================
# 辅助
# ============================================================
def mnist_extract_pixels(frame):
    return frame[:MNIST_INPUT_DIM]

def mnist_extract_label(frame):
    return frame[MNIST_INPUT_DIM:]

def cifar_extract_pixels(frame):
    return frame[:CIFAR_INPUT_DIM]

def cifar_extract_label(frame):
    return frame[CIFAR_INPUT_DIM:]


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 29: AutoTiler + PI 宽度扫描")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  node_width={NODE_WIDTH}, PI 值: {PI_VALUES}")
    print(f"  MNIST: {MNIST_INPUT_DIM}→{MNIST_INPUT_DIM // NODE_WIDTH + (1 if MNIST_INPUT_DIM % NODE_WIDTH else 0)} tiles")
    print(f"  CIFAR-10: {CIFAR_INPUT_DIM}→{CIFAR_INPUT_DIM // NODE_WIDTH + (1 if CIFAR_INPUT_DIM % NODE_WIDTH else 0)} tiles")

    t_total = time.time()

    cifar_results = {}

    for pi in PI_VALUES:
        tiler = AutoTiler(CIFAR_INPUT_DIM, NODE_WIDTH, mode="full")
        cifar_results[pi] = train_and_eval(
            pi, tiler, CIFAR10Generator,
            {"block_size": BLOCK_SIZE, "train": True, "semantic_weight": 1.0},
            cifar_extract_pixels, cifar_extract_label,
            f"CIFAR-10 PI={pi}",
        )

    t_total = time.time() - t_total

    # ===== 汇总 =====
    print(f"\n{'=' * 70}")
    print("汇总对比")
    print(f"{'=' * 70}")

    print(f"\n  {'CIFAR-10':>10} (input={CIFAR_INPUT_DIM}, tiles=16, node_width={NODE_WIDTH})")
    print(f"  {'PI':>6} {'压缩比':>8} {'准确率':>8} {'nodes':>6} {'splits':>7}")
    print(f"  {'-'*42}")
    for pi in PI_VALUES:
        r = cifar_results[pi]
        print(f"  {pi:>6} {r['compression']:>7.1f}:1 {r['accuracy']:>7.1%} {r['nodes']:>6} {r['splits']:>7}")

    print(f"\n  对照基线:")
    print(f"    Step 28 CIFAR-10 AutoTiler Full PI=8: 17.7%")
    print(f"    Step 27B CIFAR-10 (768 per patch) PI=8: 11.4%, PI=32: 10.0%")
    print(f"    Step 28 MNIST AutoTiler Full PI=8: 82.2%")

    # PI 增益
    print(f"\n  PI 增益（相对 PI=8）:")
    for pi in PI_VALUES:
        if pi == 8:
            continue
        dc = cifar_results[pi]["accuracy"] - cifar_results[8]["accuracy"]
        print(f"    PI={pi}: CIFAR-10 {dc:>+6.1%}")

    print(f"\n  总耗时: {t_total:.1f}s\n")

    return {"cifar": cifar_results}


if __name__ == "__main__":
    main()
