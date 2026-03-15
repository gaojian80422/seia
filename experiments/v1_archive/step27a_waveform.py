"""
Step 27A: 合成波形 — 序列化 vs Patch 对比验证。

核心假设：序列化在天然序列数据上应优于或等于 patch（MNIST 上是 -24%）。

Phase A: Patch + 监督（独立语义头，Step 23 架构）
Phase B: 序列化 + 监督（独立语义头 + PI 反馈 + last_only）
Phase C: Patch + 纯自监督（线性探针，Step 25 架构）
Phase D: 序列化 + 纯自监督（线性探针，Step 26 架构）

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step27a_waveform.py'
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
from src.data import WaveformGenerator

# ============================================================
# 常量
# ============================================================
WAVE_LENGTH = 784
SEGMENT_WIDTH = 196  # 784 / 4
NUM_SEGMENTS = 4
PI_WIDTH = 8
SEMANTIC_WIDTH = 10
FRAME_WIDTH_SER = SEGMENT_WIDTH + PI_WIDTH  # 204
MAX_WTA_NODES = 8

POSITIONS = [(0, i) for i in range(NUM_SEGMENTS)]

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
def create_config(input_width: int) -> SEIAConfig:
    return SEIAConfig(
        pi_width=PI_WIDTH,
        input_width=input_width,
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


def extract_wave(frame: torch.Tensor) -> torch.Tensor:
    return frame[:WAVE_LENGTH]


def extract_label_vec(frame: torch.Tensor) -> torch.Tensor:
    return frame[WAVE_LENGTH:]


def split_segments(wave: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    segments = {}
    for i in range(NUM_SEGMENTS):
        segments[(0, i)] = wave[i * SEGMENT_WIDTH: (i + 1) * SEGMENT_WIDTH]
    return segments


def perception_error_patch(cell: Cell, segment: torch.Tensor) -> float:
    with torch.no_grad():
        pred = cell.predict(segment)
        return ((pred - segment) ** 2).mean().item()


# ============================================================
# Phase A: Patch + 监督（独立语义头）
# ============================================================
def phase_a_patch_supervised() -> dict:
    print("\n" + "=" * 70)
    print("Phase A: Patch + 监督（独立语义头）")
    print("=" * 70)

    torch.manual_seed(42)
    config = create_config(SEGMENT_WIDTH)

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    tile_heads: dict[tuple[int, int], list[nn.Linear]] = {}
    tile_head_opts: dict[tuple[int, int], list[torch.optim.Adam]] = {}

    for pos in POSITIONS:
        c = Cell(config)
        move_cell(c, DEVICE)
        tile_cells[pos] = [c]
        h = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH).to(DEVICE)
        tile_heads[pos] = [h]
        tile_head_opts[pos] = [torch.optim.Adam(h.parameters(), lr=LR)]

    # --- Seed ---
    print(f"\n  Seed ({SEED_STEPS} steps)...")
    gen = WaveformGenerator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)
    t0 = time.time()

    for step in range(SEED_STEPS):
        input_frame, target_frame = gen.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)
        segs_in = split_segments(wave_in)
        segs_tgt = split_segments(wave_tgt)

        for pos in POSITIONS:
            cell = tile_cells[pos][0]
            head = tile_heads[pos][0]
            pred = cell.predict(segs_in[pos])
            data_err = ((pred - segs_tgt[pos]) ** 2).mean()
            z = cell.encode(segs_in[pos])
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
    gen_wta = WaveformGenerator(block_size=BLOCK_SIZE, seed=142, semantic_weight=1.0, input_semantic_dropout=1.0)
    split_events = 0
    t0 = time.time()

    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)
        segs_in = split_segments(wave_in)
        segs_tgt = split_segments(wave_tgt)

        for pos in POSITIONS:
            cells = tile_cells[pos]
            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error_patch(c, segs_in[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci

            winner = cells[best_idx]
            head = tile_heads[pos][best_idx]
            head_opt = tile_head_opts[pos][best_idx]

            if winner.state == CellState.ACTIVE:
                pred = winner.predict(segs_in[pos])
                data_err = ((pred - segs_tgt[pos]) ** 2).mean()
                z = winner.encode(segs_in[pos])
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
    return _evaluate_patch_supervised(tile_cells, tile_heads)


def _evaluate_patch_supervised(
    tile_cells: dict, tile_heads: dict
) -> dict:
    gen_eval = WaveformGenerator(block_size=1, seed=7777, semantic_weight=1.0, input_semantic_dropout=0.0)
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            wave = extract_wave(input_frame).to(DEVICE)
            true_label = extract_label_vec(input_frame).argmax().item()
            segs = split_segments(wave)

            votes = torch.zeros(SEMANTIC_WIDTH, device=DEVICE)
            for pos in POSITIONS:
                cells = tile_cells[pos]
                heads = tile_heads[pos]
                best_idx, best_err = 0, float("inf")
                for ci, c in enumerate(cells):
                    e = perception_error_patch(c, segs[pos])
                    if e < best_err:
                        best_err = e
                        best_idx = ci
                z = cells[best_idx].encode(segs[pos])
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

    return {"accuracy": acc, "per_class_acc": per_class_acc}


# ============================================================
# Phase B: 序列化 + 监督（独立语义头 + PI 反馈 + last_only）
# ============================================================
def phase_b_serialized_supervised() -> dict:
    print("\n" + "=" * 70)
    print("Phase B: 序列化 + 监督（独立语义头 + last_only）")
    print("=" * 70)

    torch.manual_seed(42)
    config = create_config(FRAME_WIDTH_SER)
    cell = Cell(config)
    move_cell(cell, DEVICE)
    sem_head = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH).to(DEVICE)
    sem_opt = torch.optim.Adam(sem_head.parameters(), lr=LR)
    serializer = Serializer(SEGMENT_WIDTH, stride_pct=1.0)

    data_mask = torch.ones(FRAME_WIDTH_SER, device=DEVICE)
    data_mask[SEGMENT_WIDTH:] = 0.0

    total_steps = SEED_STEPS + WTA_STEPS
    gen = WaveformGenerator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)
    split_events = 0
    t0 = time.time()

    for step in range(total_steps):
        input_frame, target_frame = gen.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)

        chunks_in = serializer.serialize(wave_in)
        chunks_tgt = serializer.serialize(wave_tgt)
        n_chunks = len(chunks_in)

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t_idx in range(n_chunks):
            inp = torch.cat([chunks_in[t_idx], pi_prev])
            tgt = torch.cat([chunks_tgt[t_idx], torch.zeros(PI_WIDTH, device=DEVICE)])

            pred = cell.predict(inp)
            data_err = ((pred * data_mask - tgt * data_mask) ** 2).mean()
            z = cell.encode(inp)
            pi_prev = z.detach()

            is_last = (t_idx == n_chunks - 1)
            if is_last:
                sem_pred = sem_head(z)
                sem_err = ((sem_pred - label_tgt) ** 2).mean()
                loss = data_err + sem_err
            else:
                loss = data_err

            cell.optimizer.zero_grad()
            sem_opt.zero_grad()
            loss.backward()
            cell.optimizer.step()
            if is_last:
                sem_opt.step()
            cell.record(data_err.item(), z.detach())

        if step >= SEED_STEPS:
            signal = cell.growth_signal()
            if signal == GrowthSignal.EXPAND:
                split_events += 1
                reset_growth_state(cell)

        if (step + 1) % 2000 == 0:
            print(f"    Step {step+1}/{total_steps} ({time.time()-t0:.1f}s)")

    print(f"  完成 ({time.time()-t0:.1f}s), splits={split_events}")

    # --- WTA 版本 ---
    print(f"\n  WTA 序列化 ({WTA_STEPS} steps)...")
    torch.manual_seed(42)
    config_wta = create_config(FRAME_WIDTH_SER)
    cells: list[Cell] = [Cell(config_wta)]
    move_cell(cells[0], DEVICE)
    heads: list[nn.Linear] = [nn.Linear(PI_WIDTH, SEMANTIC_WIDTH).to(DEVICE)]
    head_opts: list[torch.optim.Adam] = [torch.optim.Adam(heads[0].parameters(), lr=LR)]

    gen_seed = WaveformGenerator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)
    t0 = time.time()

    # Seed
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen_seed.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)
        chunks_in = serializer.serialize(wave_in)
        chunks_tgt = serializer.serialize(wave_tgt)
        n_chunks = len(chunks_in)
        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t_idx in range(n_chunks):
            inp = torch.cat([chunks_in[t_idx], pi_prev])
            tgt = torch.cat([chunks_tgt[t_idx], torch.zeros(PI_WIDTH, device=DEVICE)])
            pred = cells[0].predict(inp)
            data_err = ((pred * data_mask - tgt * data_mask) ** 2).mean()
            z = cells[0].encode(inp)
            pi_prev = z.detach()
            is_last = (t_idx == n_chunks - 1)
            if is_last:
                sem_pred = heads[0](z)
                sem_err = ((sem_pred - label_tgt) ** 2).mean()
                loss = data_err + sem_err
            else:
                loss = data_err
            cells[0].optimizer.zero_grad()
            head_opts[0].zero_grad()
            loss.backward()
            cells[0].optimizer.step()
            if is_last:
                head_opts[0].step()
            cells[0].record(data_err.item(), z.detach())

    # WTA
    gen_wta = WaveformGenerator(block_size=BLOCK_SIZE, seed=142, semantic_weight=1.0, input_semantic_dropout=1.0)
    wta_splits = 0
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        label_tgt = extract_label_vec(target_frame).to(DEVICE)
        chunks_in = serializer.serialize(wave_in)
        chunks_tgt = serializer.serialize(wave_tgt)
        n_chunks = len(chunks_in)

        best_ci, best_avg_err = 0, float("inf")
        for ci, c in enumerate(cells):
            pi_p = torch.zeros(PI_WIDTH, device=DEVICE)
            tot = 0.0
            for t_idx in range(n_chunks):
                frame = torch.cat([chunks_in[t_idx], pi_p])
                with torch.no_grad():
                    p = c.predict(frame)
                    tot += ((p[:SEGMENT_WIDTH] - chunks_in[t_idx]) ** 2).mean().item()
                pi_p = c.encode(frame).detach()
            if tot / n_chunks < best_avg_err:
                best_avg_err = tot / n_chunks
                best_ci = ci

        winner = cells[best_ci]
        w_head = heads[best_ci]
        w_opt = head_opts[best_ci]
        if winner.state == CellState.ACTIVE:
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t_idx in range(n_chunks):
                inp = torch.cat([chunks_in[t_idx], pi_prev])
                tgt = torch.cat([chunks_tgt[t_idx], torch.zeros(PI_WIDTH, device=DEVICE)])
                pred = winner.predict(inp)
                data_err = ((pred * data_mask - tgt * data_mask) ** 2).mean()
                z = winner.encode(inp)
                pi_prev = z.detach()
                is_last = (t_idx == n_chunks - 1)
                if is_last:
                    sem_pred = w_head(z)
                    sem_err = ((sem_pred - label_tgt) ** 2).mean()
                    loss = data_err + sem_err
                else:
                    loss = data_err
                winner.optimizer.zero_grad()
                w_opt.zero_grad()
                loss.backward()
                winner.optimizer.step()
                if is_last:
                    w_opt.step()
                winner.record(data_err.item(), z.detach())

            signal = winner.growth_signal()
            if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                child = winner.clone_mutate()
                move_cell(child, DEVICE)
                cells.append(child)
                ch = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH).to(DEVICE)
                ch.load_state_dict(w_head.state_dict())
                heads.append(ch)
                head_opts.append(torch.optim.Adam(ch.parameters(), lr=LR))
                reset_growth_state(winner)
                wta_splits += 1

        if (step + 1) % 2000 == 0:
            print(f"    Step {step+1}/{WTA_STEPS}: nodes={len(cells)}, splits={wta_splits}")

    print(f"  WTA 完成 ({time.time()-t0:.1f}s): nodes={len(cells)}, splits={wta_splits}")

    # --- 评估 ---
    return _evaluate_serialized_supervised(cells, heads, serializer)


def _evaluate_serialized_supervised(
    cells: list[Cell], heads: list[nn.Linear], serializer: Serializer
) -> dict:
    gen_eval = WaveformGenerator(block_size=1, seed=7777, semantic_weight=1.0, input_semantic_dropout=0.0)
    gen_eval.reset(seed=9999)

    correct = 0
    total = 0
    per_class = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            wave = extract_wave(input_frame).to(DEVICE)
            true_label = extract_label_vec(input_frame).argmax().item()
            chunks = serializer.serialize(wave)
            n_chunks = len(chunks)

            best_ci, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                pi_p = torch.zeros(PI_WIDTH, device=DEVICE)
                tot = 0.0
                for t_idx in range(n_chunks):
                    frame = torch.cat([chunks[t_idx], pi_p])
                    p = c.predict(frame)
                    tot += ((p[:SEGMENT_WIDTH] - chunks[t_idx]) ** 2).mean().item()
                    pi_p = c.encode(frame).detach()
                if tot < best_err:
                    best_err = tot
                    best_ci = ci

            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t_idx in range(n_chunks):
                frame = torch.cat([chunks[t_idx], pi_prev])
                pi_prev = cells[best_ci].encode(frame).detach()
            sem_pred = heads[best_ci](pi_prev)
            pred_label = sem_pred.argmax().item()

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

    return {"accuracy": acc, "per_class_acc": per_class_acc}


# ============================================================
# Phase C: Patch + 纯自监督（线性探针）
# ============================================================
def phase_c_patch_selfsupervised() -> dict:
    print("\n" + "=" * 70)
    print("Phase C: Patch + 纯自监督（线性探针）")
    print("=" * 70)

    torch.manual_seed(42)
    config = create_config(SEGMENT_WIDTH)

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    for pos in POSITIONS:
        c = Cell(config)
        move_cell(c, DEVICE)
        tile_cells[pos] = [c]

    # --- Seed ---
    gen = WaveformGenerator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)
    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen.step()
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        wave_in = extract_wave(input_frame).to(DEVICE)
        segs_in = split_segments(wave_in)
        segs_tgt = split_segments(wave_tgt)
        for pos in POSITIONS:
            cell = tile_cells[pos][0]
            pred = cell.predict(segs_in[pos])
            err = ((pred - segs_tgt[pos]) ** 2).mean()
            cell.optimizer.zero_grad()
            err.backward()
            cell.optimizer.step()
            z = cell.encode(segs_in[pos])
            cell.record(err.item(), z.detach())

    # --- WTA ---
    gen_wta = WaveformGenerator(block_size=BLOCK_SIZE, seed=142, semantic_weight=1.0, input_semantic_dropout=1.0)
    split_events = 0
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        segs_in = split_segments(wave_in)
        segs_tgt = split_segments(wave_tgt)

        for pos in POSITIONS:
            cells = tile_cells[pos]
            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error_patch(c, segs_in[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci
            winner = cells[best_idx]
            if winner.state == CellState.ACTIVE:
                pred = winner.predict(segs_in[pos])
                err = ((pred - segs_tgt[pos]) ** 2).mean()
                winner.optimizer.zero_grad()
                err.backward()
                winner.optimizer.step()
                z = winner.encode(segs_in[pos])
                winner.record(err.item(), z.detach())
                signal = winner.growth_signal()
                if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                    child = winner.clone_mutate()
                    move_cell(child, DEVICE)
                    cells.append(child)
                    reset_growth_state(winner)
                    split_events += 1

    total_nodes = sum(len(v) for v in tile_cells.values())
    print(f"  训练完成 ({time.time()-t0:.1f}s): nodes={total_nodes}, splits={split_events}")

    # 冻结
    for cs in tile_cells.values():
        for c in cs:
            for p in c._all_params():
                p.requires_grad = False

    # --- 线性探针 ---
    return _probe_patch(tile_cells)


def _probe_patch(tile_cells: dict) -> dict:
    concat_dim = NUM_SEGMENTS * PI_WIDTH
    tile_probes = {pos: nn.Linear(PI_WIDTH, 10).to(DEVICE) for pos in POSITIONS}
    tile_probe_opts = {pos: torch.optim.Adam(tile_probes[pos].parameters(), lr=PROBE_LR) for pos in POSITIONS}
    concat_probe = nn.Linear(concat_dim, 10).to(DEVICE)
    concat_opt = torch.optim.Adam(concat_probe.parameters(), lr=PROBE_LR)

    gen = WaveformGenerator(block_size=1, seed=777, semantic_weight=1.0, input_semantic_dropout=0.0)
    print(f"  训练探针 ({PROBE_TRAIN_STEPS} steps)...")
    t0 = time.time()

    for step in range(PROBE_TRAIN_STEPS):
        input_frame, _ = gen.step()
        wave = extract_wave(input_frame).to(DEVICE)
        label = extract_label_vec(input_frame).to(DEVICE)
        segs = split_segments(wave)

        pi_list = []
        for pos in POSITIONS:
            cells = tile_cells[pos]
            best_idx, best_err = 0, float("inf")
            for ci, c in enumerate(cells):
                e = perception_error_patch(c, segs[pos])
                if e < best_err:
                    best_err = e
                    best_idx = ci
            z = cells[best_idx].encode(segs[pos]).detach()
            pi_list.append(z)
            tp = tile_probes[pos](z)
            loss_t = ((tp - label) ** 2).mean()
            tile_probe_opts[pos].zero_grad()
            loss_t.backward()
            tile_probe_opts[pos].step()

        concat_pi = torch.cat(pi_list)
        cp = concat_probe(concat_pi)
        loss_c = ((cp - label) ** 2).mean()
        concat_opt.zero_grad()
        loss_c.backward()
        concat_opt.step()

    print(f"  探针训练完成 ({time.time()-t0:.1f}s)")

    # 评估
    gen_eval = WaveformGenerator(block_size=1, seed=7777, semantic_weight=1.0, input_semantic_dropout=0.0)
    gen_eval.reset(seed=9999)
    correct_tile = 0
    correct_concat = 0
    total = 0
    per_class_concat = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            wave = extract_wave(input_frame).to(DEVICE)
            true_label = extract_label_vec(input_frame).argmax().item()
            segs = split_segments(wave)

            tile_votes = torch.zeros(10, device=DEVICE)
            pi_list = []
            for pos in POSITIONS:
                cells = tile_cells[pos]
                best_idx, best_err = 0, float("inf")
                for ci, c in enumerate(cells):
                    e = perception_error_patch(c, segs[pos])
                    if e < best_err:
                        best_err = e
                        best_idx = ci
                z = cells[best_idx].encode(segs[pos])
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

    return {"acc_tile": acc_tile, "acc_concat": acc_concat, "per_class_acc": per_class_acc}


# ============================================================
# Phase D: 序列化 + 纯自监督（线性探针）
# ============================================================
def phase_d_serialized_selfsupervised() -> dict:
    print("\n" + "=" * 70)
    print("Phase D: 序列化 + 纯自监督（线性探针）")
    print("=" * 70)

    torch.manual_seed(42)
    config = create_config(FRAME_WIDTH_SER)
    serializer = Serializer(SEGMENT_WIDTH, stride_pct=1.0)

    cells: list[Cell] = [Cell(config)]
    move_cell(cells[0], DEVICE)

    data_mask = torch.ones(FRAME_WIDTH_SER, device=DEVICE)
    data_mask[SEGMENT_WIDTH:] = 0.0

    # --- Seed ---
    gen = WaveformGenerator(block_size=BLOCK_SIZE, seed=42, semantic_weight=1.0, input_semantic_dropout=1.0)
    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        chunks_in = serializer.serialize(wave_in)
        chunks_tgt = serializer.serialize(wave_tgt)
        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t_idx in range(len(chunks_in)):
            inp = torch.cat([chunks_in[t_idx], pi_prev])
            tgt = torch.cat([chunks_tgt[t_idx], torch.zeros(PI_WIDTH, device=DEVICE)])
            pred = cells[0].predict(inp)
            err = ((pred * data_mask - tgt * data_mask) ** 2).mean()
            cells[0].optimizer.zero_grad()
            err.backward()
            cells[0].optimizer.step()
            z = cells[0].encode(inp)
            cells[0].record(err.item(), z.detach())
            pi_prev = z.detach()

    # --- WTA ---
    gen_wta = WaveformGenerator(block_size=BLOCK_SIZE, seed=142, semantic_weight=1.0, input_semantic_dropout=1.0)
    wta_splits = 0
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        wave_in = extract_wave(input_frame).to(DEVICE)
        wave_tgt = extract_wave(target_frame).to(DEVICE)
        chunks_in = serializer.serialize(wave_in)
        chunks_tgt = serializer.serialize(wave_tgt)
        n_chunks = len(chunks_in)

        best_ci, best_err = 0, float("inf")
        for ci, c in enumerate(cells):
            pi_p = torch.zeros(PI_WIDTH, device=DEVICE)
            tot = 0.0
            for t_idx in range(n_chunks):
                frame = torch.cat([chunks_in[t_idx], pi_p])
                with torch.no_grad():
                    p = c.predict(frame)
                    tot += ((p[:SEGMENT_WIDTH] - chunks_in[t_idx]) ** 2).mean().item()
                pi_p = c.encode(frame).detach()
            if tot / n_chunks < best_err:
                best_err = tot / n_chunks
                best_ci = ci

        winner = cells[best_ci]
        if winner.state == CellState.ACTIVE:
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t_idx in range(n_chunks):
                inp = torch.cat([chunks_in[t_idx], pi_prev])
                tgt = torch.cat([chunks_tgt[t_idx], torch.zeros(PI_WIDTH, device=DEVICE)])
                pred = winner.predict(inp)
                err = ((pred * data_mask - tgt * data_mask) ** 2).mean()
                winner.optimizer.zero_grad()
                err.backward()
                winner.optimizer.step()
                z = winner.encode(inp)
                winner.record(err.item(), z.detach())
                pi_prev = z.detach()

            signal = winner.growth_signal()
            if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                child = winner.clone_mutate()
                move_cell(child, DEVICE)
                cells.append(child)
                reset_growth_state(winner)
                wta_splits += 1

    print(f"  训练完成 ({time.time()-t0:.1f}s): nodes={len(cells)}, splits={wta_splits}")

    # 冻结
    for c in cells:
        for p in c._all_params():
            p.requires_grad = False

    # --- 线性探针 ---
    probe = nn.Linear(PI_WIDTH, 10).to(DEVICE)
    probe_opt = torch.optim.Adam(probe.parameters(), lr=PROBE_LR)

    gen_probe = WaveformGenerator(block_size=1, seed=777, semantic_weight=1.0, input_semantic_dropout=0.0)
    print(f"  训练探针 ({PROBE_TRAIN_STEPS} steps)...")

    for step in range(PROBE_TRAIN_STEPS):
        input_frame, _ = gen_probe.step()
        wave = extract_wave(input_frame).to(DEVICE)
        label = extract_label_vec(input_frame).to(DEVICE)
        chunks = serializer.serialize(wave)

        if len(cells) == 1:
            cell = cells[0]
        else:
            best_ci, best_e = 0, float("inf")
            for ci, c in enumerate(cells):
                pi_p = torch.zeros(PI_WIDTH, device=DEVICE)
                tot = 0.0
                for t_idx in range(len(chunks)):
                    frame = torch.cat([chunks[t_idx], pi_p])
                    with torch.no_grad():
                        p = c.predict(frame)
                        tot += ((p[:SEGMENT_WIDTH] - chunks[t_idx]) ** 2).mean().item()
                    pi_p = c.encode(frame).detach()
                if tot < best_e:
                    best_e = tot
                    best_ci = ci
            cell = cells[best_ci]

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t_idx in range(len(chunks)):
            frame = torch.cat([chunks[t_idx], pi_prev])
            pi_prev = cell.encode(frame).detach()

        pred = probe(pi_prev)
        loss = ((pred - label) ** 2).mean()
        probe_opt.zero_grad()
        loss.backward()
        probe_opt.step()

    # 评估
    for p in probe.parameters():
        p.requires_grad = False

    gen_eval = WaveformGenerator(block_size=1, seed=7777, semantic_weight=1.0, input_semantic_dropout=0.0)
    gen_eval.reset(seed=9999)
    correct = 0
    total = 0
    per_class = {c: [0, 0] for c in range(10)}

    with torch.no_grad():
        for _ in range(10 * EVAL_SAMPLES_PER_CLASS):
            input_frame, _ = gen_eval.step()
            wave = extract_wave(input_frame).to(DEVICE)
            true_label = extract_label_vec(input_frame).argmax().item()
            chunks = serializer.serialize(wave)

            if len(cells) == 1:
                cell = cells[0]
            else:
                best_ci, best_e = 0, float("inf")
                for ci, c in enumerate(cells):
                    pi_p = torch.zeros(PI_WIDTH, device=DEVICE)
                    tot = 0.0
                    for t_idx in range(len(chunks)):
                        frame = torch.cat([chunks[t_idx], pi_p])
                        p = c.predict(frame)
                        tot += ((p[:SEGMENT_WIDTH] - chunks[t_idx]) ** 2).mean().item()
                        pi_p = c.encode(frame).detach()
                    if tot < best_e:
                        best_e = tot
                        best_ci = ci
                cell = cells[best_ci]

            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t_idx in range(len(chunks)):
                frame = torch.cat([chunks[t_idx], pi_prev])
                pi_prev = cell.encode(frame).detach()

            if probe(pi_prev).argmax().item() == true_label:
                correct += 1
                per_class[true_label][0] += 1
            per_class[true_label][1] += 1
            total += 1

    acc = correct / total
    per_class_acc = {c: per_class[c][0] / per_class[c][1] if per_class[c][1] > 0 else 0.0 for c in range(10)}
    print(f"\n  探针准确率: {acc:.1%}")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"    类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {"accuracy": acc, "per_class_acc": per_class_acc}


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 27A: 合成波形 — 序列化 vs Patch 对比验证")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  波形长度: {WAVE_LENGTH}, 分段: {NUM_SEGMENTS}x{SEGMENT_WIDTH}")

    t_total = time.time()

    res_a = phase_a_patch_supervised()
    res_b = phase_b_serialized_supervised()
    res_c = phase_c_patch_selfsupervised()
    res_d = phase_d_serialized_selfsupervised()

    t_total = time.time() - t_total

    # ===== 汇总 =====
    print("\n" + "=" * 70)
    print("汇总对比")
    print("=" * 70)
    print(f"  {'方案':<45} {'准确率':>8}")
    print(f"  {'-'*55}")
    print(f"  {'Phase A: Patch + 监督':<45} {res_a['accuracy']:>7.1%}")
    print(f"  {'Phase B: 序列化 + 监督（WTA）':<45} {res_b['accuracy']:>7.1%}")
    diff_sup = res_b['accuracy'] - res_a['accuracy']
    print(f"  {'  → 序列化 vs Patch (监督)':<45} {diff_sup:>+7.1%}")
    print(f"  {'-'*55}")
    print(f"  {'Phase C: Patch + 自监督 (concat)':<45} {res_c['acc_concat']:>7.1%}")
    print(f"  {'Phase C: Patch + 自监督 (per-tile)':<45} {res_c['acc_tile']:>7.1%}")
    print(f"  {'Phase D: 序列化 + 自监督':<45} {res_d['accuracy']:>7.1%}")
    diff_ss = res_d['accuracy'] - res_c['acc_concat']
    print(f"  {'  → 序列化 vs Patch concat (自监督)':<45} {diff_ss:>+7.1%}")
    print(f"  {'-'*55}")
    print(f"  MNIST 对照: Patch 监督 83.3%, 序列化监督 58.2% (差距 -24.7%)")
    print(f"  MNIST 对照: Patch 自监督 69.7%, 序列化自监督 46.0% (差距 -23.7%)")
    print(f"  {'-'*55}")

    key_result = "序列化优" if diff_sup > 0 else ("持平" if abs(diff_sup) < 0.02 else "Patch 优")
    print(f"  核心假设验证: 监督场景 {key_result} ({diff_sup:+.1%})")
    key_result_ss = "序列化优" if diff_ss > 0 else ("持平" if abs(diff_ss) < 0.02 else "Patch 优")
    print(f"  核心假设验证: 自监督场景 {key_result_ss} ({diff_ss:+.1%})")
    print(f"  总耗时: {t_total:.1f}s\n")

    return {
        "A_patch_sup": res_a,
        "B_ser_sup": res_b,
        "C_patch_ss": res_c,
        "D_ser_ss": res_d,
    }


if __name__ == "__main__":
    main()
