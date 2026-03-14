"""
Step 26: 序列化 + 纯自监督 PI 聚类实验。

结合 Step 22 的序列化+PI反馈 和 Step 25 的纯自监督（无标签）方法。
训练时只做数据重建，评估用线性探针测 PI 空间的分类能力。

Phase A: 单 Cell
  A1 - stride=100%, 有PI
  A2 - stride=50%,  有PI

Phase B: WTA
  B1 - stride=100%, 有PI, WTA=8

Phase C: 线性探针评估（对 A1/A2/B1 分别）

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step26_serialized_selfsupervised.py'
"""
import sys
import time
import statistics

import torch
import torch.nn as nn

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.serializer import Serializer
from src.data import MNISTGenerator

# ============================================================
# 常量
# ============================================================
CHUNK_WIDTH = 196
PI_WIDTH = 8
FRAME_WIDTH = CHUNK_WIDTH + PI_WIDTH  # 204

LR = 5e-4
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000
MAX_WTA_NODES = 8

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
        input_width=FRAME_WIDTH,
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


def build_frame(chunk: torch.Tensor, pi_prev: torch.Tensor) -> torch.Tensor:
    return torch.cat([chunk, pi_prev])


def build_data_target(chunk: torch.Tensor) -> torch.Tensor:
    return torch.cat([chunk, torch.zeros(PI_WIDTH, device=chunk.device)])


DATA_MASK: torch.Tensor | None = None


def get_data_mask() -> torch.Tensor:
    global DATA_MASK
    if DATA_MASK is None:
        mask = torch.ones(FRAME_WIDTH)
        mask[CHUNK_WIDTH:] = 0.0
        DATA_MASK = mask.to(DEVICE)
    return DATA_MASK


def extract_pixels(frame_794: torch.Tensor) -> torch.Tensor:
    return frame_794[:784]


def extract_label(frame_794: torch.Tensor) -> torch.Tensor:
    return frame_794[784:]


# ============================================================
# 单 Cell 训练
# ============================================================
def train_single_cell(
    serializer: Serializer,
    seed_steps: int,
    train_steps: int,
    label: str,
) -> Cell:
    print(f"\n  训练: {label}")
    print(f"    chunk={CHUNK_WIDTH}, stride={serializer.stride} "
          f"({serializer.stride_pct*100:.0f}%), 纯数据重建")

    torch.manual_seed(42)
    config = create_config()
    cell = Cell(config)
    move_cell(cell, DEVICE)

    mask = get_data_mask()
    total_steps = seed_steps + train_steps
    gen = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=1.0, input_semantic_dropout=1.0,
    )

    split_events = 0
    t0 = time.time()

    for step in range(total_steps):
        input_frame, target_frame = gen.step()
        inp_pixels = extract_pixels(input_frame)
        tgt_pixels = extract_pixels(target_frame)

        inp_chunks = serializer.serialize(inp_pixels.to(DEVICE))
        tgt_chunks = serializer.serialize(tgt_pixels.to(DEVICE))

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        n_chunks = len(inp_chunks)

        for t in range(n_chunks):
            inp_frame = build_frame(inp_chunks[t], pi_prev)
            tgt_frame = build_data_target(tgt_chunks[t])

            pred = cell.predict(inp_frame)
            err = cell.compute_error(pred, tgt_frame, mask=mask)
            loss = cell.learn(err)
            z = cell.encode(inp_frame)
            cell.record(loss, z)
            pi_prev = z.detach()

        if step >= seed_steps:
            signal = cell.growth_signal()
            if signal == GrowthSignal.EXPAND:
                split_events += 1
                reset_growth_state(cell)

        if (step + 1) % 2000 == 0:
            print(f"    Step {step+1}/{total_steps} ({time.time()-t0:.1f}s)")

    print(f"    完成 ({time.time()-t0:.1f}s), splits={split_events}")
    return cell


# ============================================================
# WTA 训练
# ============================================================
def train_wta(
    serializer: Serializer,
    seed_steps: int,
    wta_steps: int,
) -> list[Cell]:
    print(f"\n  WTA 训练: {MAX_WTA_NODES} 节点, "
          f"stride={serializer.stride} ({serializer.stride_pct*100:.0f}%), 纯数据重建")

    torch.manual_seed(42)
    config = create_config()
    cells: list[Cell] = [Cell(config)]
    move_cell(cells[0], DEVICE)

    mask = get_data_mask()

    # === Seed ===
    print(f"\n    Seed ({seed_steps} steps)...")
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=1.0, input_semantic_dropout=1.0,
    )
    t0 = time.time()

    for step in range(seed_steps):
        input_frame, target_frame = gen_seed.step()
        inp_chunks = serializer.serialize(extract_pixels(input_frame).to(DEVICE))
        tgt_chunks = serializer.serialize(extract_pixels(target_frame).to(DEVICE))

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t in range(len(inp_chunks)):
            inp_frame = build_frame(inp_chunks[t], pi_prev)
            tgt_frame = build_data_target(tgt_chunks[t])
            pred = cells[0].predict(inp_frame)
            err = cells[0].compute_error(pred, tgt_frame, mask=mask)
            loss = cells[0].learn(err)
            z = cells[0].encode(inp_frame)
            cells[0].record(loss, z)
            pi_prev = z.detach()

    print(f"    Seed 完成 ({time.time()-t0:.1f}s)")

    # === WTA ===
    print(f"\n    WTA ({wta_steps} steps)...")
    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=142,
        semantic_weight=1.0, input_semantic_dropout=1.0,
    )
    split_events = 0
    t0 = time.time()

    for step in range(wta_steps):
        input_frame, target_frame = gen_wta.step()
        inp_chunks = serializer.serialize(extract_pixels(input_frame).to(DEVICE))
        tgt_chunks = serializer.serialize(extract_pixels(target_frame).to(DEVICE))
        n_chunks = len(inp_chunks)

        # 竞争
        best_idx = 0
        best_avg_err = float("inf")
        for ci, cell in enumerate(cells):
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            total_err = 0.0
            for t in range(n_chunks):
                frame = build_frame(inp_chunks[t], pi_prev)
                with torch.no_grad():
                    pred = cell.predict(frame)
                    err = ((pred[:CHUNK_WIDTH] - inp_chunks[t]) ** 2).mean().item()
                total_err += err
                pi_prev = cell.encode(frame).detach()
            avg_err = total_err / n_chunks
            if avg_err < best_avg_err:
                best_avg_err = avg_err
                best_idx = ci

        winner = cells[best_idx]
        if winner.state == CellState.ACTIVE:
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t in range(n_chunks):
                inp_frame = build_frame(inp_chunks[t], pi_prev)
                tgt_frame = build_data_target(tgt_chunks[t])
                pred = winner.predict(inp_frame)
                err = winner.compute_error(pred, tgt_frame, mask=mask)
                loss = winner.learn(err)
                z = winner.encode(inp_frame)
                winner.record(loss, z)
                pi_prev = z.detach()

            signal = winner.growth_signal()
            if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                child = winner.clone_mutate()
                move_cell(child, DEVICE)
                cells.append(child)
                reset_growth_state(winner)
                split_events += 1

            if winner.should_freeze():
                z_snap = winner.encode(build_frame(inp_chunks[-1], pi_prev))
                winner.freeze(z_snap.detach())

        if (step + 1) % 2000 == 0:
            print(f"    Step {step+1}/{wta_steps}: nodes={len(cells)}, "
                  f"frozen={sum(1 for c in cells if c.state == CellState.FROZEN)}, "
                  f"splits={split_events}")

    elapsed = time.time() - t0
    n_frozen = sum(1 for c in cells if c.state == CellState.FROZEN)
    print(f"    WTA 完成 ({elapsed:.1f}s): nodes={len(cells)}, "
          f"frozen={n_frozen}, splits={split_events}")

    return cells


# ============================================================
# 编码样本（序列化版）
# ============================================================
def encode_sample_serialized(
    cells: list[Cell],
    serializer: Serializer,
    frame_794: torch.Tensor,
) -> torch.Tensor:
    """编码一个样本：跑完整序列，取末帧 PI。多 Cell 取 WTA winner。"""
    pixels = extract_pixels(frame_794)
    chunks = serializer.serialize(pixels.to(DEVICE))
    n_chunks = len(chunks)

    if len(cells) == 1:
        cell = cells[0]
        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t in range(n_chunks):
            frame = build_frame(chunks[t], pi_prev)
            pi_prev = cell.encode(frame).detach()
        return pi_prev
    else:
        best_pi = None
        best_err = float("inf")
        for cell in cells:
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            total_err = 0.0
            for t in range(n_chunks):
                frame = build_frame(chunks[t], pi_prev)
                with torch.no_grad():
                    pred = cell.predict(frame)
                    err = ((pred[:CHUNK_WIDTH] - chunks[t]) ** 2).mean().item()
                total_err += err
                pi_prev = cell.encode(frame).detach()
            if total_err < best_err:
                best_err = total_err
                best_pi = pi_prev
        return best_pi


# ============================================================
# 线性探针
# ============================================================
def linear_probe(
    cells: list[Cell],
    serializer: Serializer,
    label: str,
) -> dict:
    print(f"\n  线性探针: {label}")

    # 冻结
    for c in cells:
        for p in c._all_params():
            p.requires_grad = False

    probe = nn.Linear(PI_WIDTH, 10).to(DEVICE)
    probe_opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)

    # 训练探针
    print(f"    训练 ({PROBE_TRAIN_STEPS} steps)...")
    gen_probe = MNISTGenerator(
        block_size=1, train=True, seed=777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    t0 = time.time()

    for step in range(PROBE_TRAIN_STEPS):
        input_frame, _ = gen_probe.step()
        label_vec = extract_label(input_frame).to(DEVICE)
        pi = encode_sample_serialized(cells, serializer, input_frame)

        pred = probe(pi)
        loss = ((pred - label_vec) ** 2).mean()
        probe_opt.zero_grad()
        loss.backward()
        probe_opt.step()

    print(f"    训练完成 ({time.time()-t0:.1f}s)")

    # 评估
    for p in probe.parameters():
        p.requires_grad = False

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
                pi = encode_sample_serialized(cells, serializer, input_frame)
                pred = probe(pi)
                if pred.argmax().item() == true_label:
                    correct += 1
                    per_class_correct[true_label] += 1
                per_class_total[true_label] += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    per_class_acc = {}
    for c in range(10):
        n = per_class_total[c]
        per_class_acc[c] = per_class_correct[c] / n if n > 0 else 0.0

    print(f"    准确率: {accuracy:.1%}")
    print(f"    各类:")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"      类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {"accuracy": accuracy, "per_class_acc": per_class_acc}


# ============================================================
# PI 空间分析
# ============================================================
def pi_analysis(
    cells: list[Cell],
    serializer: Serializer,
    label: str,
) -> dict:
    print(f"\n  PI 空间分析: {label}")

    gen = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen.reset(seed=8888)

    class_pis: dict[int, list[torch.Tensor]] = {c: [] for c in range(10)}
    n_samples = 50

    with torch.no_grad():
        for cls in range(10):
            for _ in range(n_samples):
                input_frame, _ = gen.step()
                true_label = input_frame[784:].argmax().item()
                pi = encode_sample_serialized(cells, serializer, input_frame)
                class_pis[true_label].append(pi.cpu())

    class_means = {}
    class_intra_vars = {}
    for c in range(10):
        if class_pis[c]:
            stacked = torch.stack(class_pis[c])
            class_means[c] = stacked.mean(dim=0)
            class_intra_vars[c] = stacked.var(dim=0).mean().item()

    global_mean = torch.stack(list(class_means.values())).mean(dim=0)
    inter_var = sum(
        ((class_means[c] - global_mean) ** 2).mean().item() for c in range(10)
    ) / 10
    mean_intra_var = statistics.mean(class_intra_vars.values())
    fisher = inter_var / mean_intra_var if mean_intra_var > 1e-10 else float("inf")

    print(f"    类间方差: {inter_var:.6f}")
    print(f"    类内方差: {mean_intra_var:.6f}")
    print(f"    Fisher:   {fisher:.3f}")

    return {
        "inter_var": inter_var,
        "intra_var": mean_intra_var,
        "fisher_ratio": fisher,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 26: 序列化 + 纯自监督 PI 聚类实验")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  帧: [chunk={CHUNK_WIDTH} | PI={PI_WIDTH}] = {FRAME_WIDTH}")
    print(f"  训练: 纯数据重建，无标签")

    t_total = time.time()
    results = {}

    ser_100 = Serializer(CHUNK_WIDTH, stride_pct=1.0)
    ser_50 = Serializer(CHUNK_WIDTH, stride_pct=0.5)

    # ===== Phase A: 单 Cell =====
    print("\n" + "=" * 70)
    print("Phase A: 单 Cell")
    print("=" * 70)

    cell_a1 = train_single_cell(
        ser_100, SEED_STEPS, WTA_STEPS, "A1: stride=100%, PI"
    )
    cell_a2 = train_single_cell(
        ser_50, SEED_STEPS, WTA_STEPS, "A2: stride=50%, PI"
    )

    # ===== Phase B: WTA =====
    print("\n" + "=" * 70)
    print("Phase B: WTA")
    print("=" * 70)

    cells_b1 = train_wta(ser_100, SEED_STEPS, WTA_STEPS)

    # ===== Phase C: 线性探针 =====
    print("\n" + "=" * 70)
    print("Phase C: 线性探针评估")
    print("=" * 70)

    probe_a1 = linear_probe([cell_a1], ser_100, "A1 (stride=100%)")
    results["A1"] = {**probe_a1, "stride": "100%", "mode": "单Cell"}

    probe_a2 = linear_probe([cell_a2], ser_50, "A2 (stride=50%)")
    results["A2"] = {**probe_a2, "stride": "50%", "mode": "单Cell"}

    probe_b1 = linear_probe(cells_b1, ser_100, "B1 (WTA stride=100%)")
    results["B1"] = {
        **probe_b1, "stride": "100%", "mode": "WTA",
        "nodes": len(cells_b1),
        "frozen": sum(1 for c in cells_b1 if c.state == CellState.FROZEN),
    }

    # PI 空间分析（只对最佳配置）
    best_key = max(results, key=lambda k: results[k]["accuracy"])
    best_cells = {"A1": [cell_a1], "A2": [cell_a2], "B1": cells_b1}[best_key]
    best_ser = {"A1": ser_100, "A2": ser_50, "B1": ser_100}[best_key]
    pi_stats = pi_analysis(best_cells, best_ser, f"最佳: {best_key}")

    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    best_acc = results[best_key]["accuracy"]
    criteria = [
        (f"线性探针 > 随机(10%): {best_acc:.1%}",
         best_acc > 0.10),
        (f"Fisher 判别比 > 1: {pi_stats['fisher_ratio']:.3f}",
         pi_stats["fisher_ratio"] > 1.0),
    ]

    all_pass = True
    for desc, passed in criteria:
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}")

    # ===== 对比总结 =====
    print("\n" + "=" * 70)
    print("全历史对比")
    print("=" * 70)
    print(f"  {'方案':<40} {'准确率':>8} {'方式':>12}")
    print(f"  {'-'*62}")
    print(f"  {'Step25 patch concat 探针':<40} {'69.7%':>8} {'纯自监督':>12}")
    print(f"  {'Step25 patch per-tile 探针':<40} {'59.3%':>8} {'纯自监督':>12}")
    print(f"  {'Step23 patch+独立head (监督)':<40} {'83.3%':>8} {'监督':>12}")
    print(f"  {'Step22 B1 序列化+监督':<40} {'58.2%':>8} {'监督':>12}")
    print(f"  {'-'*62}")
    for key in ["A1", "A2", "B1"]:
        r = results[key]
        desc = f"Step26 {key} ({r['stride']}, {r['mode']})"
        print(f"  {desc:<40} {r['accuracy']:>7.1%} {'纯自监督':>12}")
    print(f"  {'-'*62}")
    print(f"  Fisher 判别比: {pi_stats['fisher_ratio']:.3f}")
    print(f"  总耗时: {t_total:.1f}s")
    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")
    print()

    return results, pi_stats


if __name__ == "__main__":
    results, pi_stats = main()
