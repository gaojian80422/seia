"""
Step 24: 序列化 + 独立语义头。

结合 Step 22（序列化+PI反馈）和 Step 23（独立语义头）的优势：
- Cell 只处理 [data_chunk | PI_feedback]，不含语义区
- 独立 SemHead(8→10) 专注分类
- 语义 loss 不干扰数据重建（解决 Step 22b 的 every_chunk 坍缩问题）

帧结构: [data_chunk=196 | PI_feedback=8] = 204 dim
语义: SemHead(PI→10), 每 chunk 都提供语义梯度（信号密度对齐 patch 方案）

Phase A: 单 Cell（验证机制）
  A1 - stride=100%, 无PI, every_chunk SemHead
  A2 - stride=100%, 有PI, every_chunk SemHead
  A3 - stride=50%,  有PI, every_chunk SemHead
  A4 - stride=100%, 有PI, last_only SemHead（对照信号密度）

Phase B: WTA 对比
  B1 - stride=100%, 有PI, every_chunk, WTA=8

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step24_serialized_semhead.py'
"""
import sys
import time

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
SEMANTIC_WIDTH = 10
PI_WIDTH = 8
FRAME_WIDTH = CHUNK_WIDTH + PI_WIDTH  # 204（不含语义！）

LR = 5e-4
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000
SEMANTIC_WEIGHT = 50.0
MAX_WTA_NODES = 8

EVAL_SAMPLES_PER_CLASS = 100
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


def create_sem_head(device: torch.device) -> nn.Linear:
    head = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH)
    head.to(device)
    return head


def clone_sem_head(
    parent_head: nn.Linear, config: SEIAConfig, device: torch.device
) -> nn.Linear:
    child_head = nn.Linear(PI_WIDTH, SEMANTIC_WIDTH)
    child_head.load_state_dict(parent_head.state_dict())
    mu, sigma = config.clone_mu, config.clone_sigma
    for p in child_head.parameters():
        noise = torch.randn_like(p.data) * sigma
        p.data = p.data * (1 - mu) + noise * mu
    child_head.to(device)
    return child_head


def build_frame(
    chunk: torch.Tensor, pi_prev: torch.Tensor
) -> torch.Tensor:
    """构造帧: [data_chunk | PI_feedback]。不含语义。"""
    return torch.cat([chunk, pi_prev])


def build_data_target(chunk: torch.Tensor) -> torch.Tensor:
    """构造数据 target: [data_chunk | PI_zero]。PI 区无 ground truth。"""
    return torch.cat([chunk, torch.zeros(PI_WIDTH, device=chunk.device)])


def build_data_mask() -> torch.Tensor:
    """数据 loss mask: data=1, PI=0。"""
    mask = torch.ones(FRAME_WIDTH)
    mask[CHUNK_WIDTH:] = 0.0
    return mask


def extract_pixels_and_label(frame_794: torch.Tensor):
    return frame_794[:784], frame_794[784:]


def perception_error_serialized(
    cell: Cell, chunk: torch.Tensor, pi_prev: torch.Tensor
) -> float:
    """序列化模式的数据感知误差。"""
    frame = build_frame(chunk, pi_prev)
    with torch.no_grad():
        pred = cell.predict(frame)
        return ((pred[:CHUNK_WIDTH] - chunk) ** 2).mean().item()


# ============================================================
# 单 Cell 训练
# ============================================================
def train_single_cell(
    serializer: Serializer,
    use_pi: bool,
    sem_mode: str,
    seed_steps: int,
    train_steps: int,
    label: str,
) -> tuple[Cell, nn.Linear, dict]:
    """训练单 Cell + 独立 SemHead。

    sem_mode: "every_chunk" 或 "last_only"
    """
    print(f"\n  训练: {label}")
    print(f"    chunk={CHUNK_WIDTH}, stride={serializer.stride} "
          f"({serializer.stride_pct*100:.0f}%), PI={'有' if use_pi else '无'}, "
          f"sem={sem_mode}")

    torch.manual_seed(42)
    config = create_config()
    cell = Cell(config)
    move_cell(cell, DEVICE)

    sem_head = create_sem_head(DEVICE)
    sem_opt = torch.optim.Adam(sem_head.parameters(), lr=LR)

    data_mask = build_data_mask().to(DEVICE)

    total_steps = seed_steps + train_steps
    gen = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    split_events = 0
    deepen_signals = 0
    t0 = time.time()

    for step in range(total_steps):
        input_frame, target_frame = gen.step()
        inp_pixels, _ = extract_pixels_and_label(input_frame)
        tgt_pixels, tgt_semantic = extract_pixels_and_label(target_frame)

        inp_chunks = serializer.serialize(inp_pixels.to(DEVICE))
        tgt_chunks = serializer.serialize(tgt_pixels.to(DEVICE))
        tgt_sem = tgt_semantic.to(DEVICE)

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        n_chunks = len(inp_chunks)

        for t in range(n_chunks):
            is_last = (t == n_chunks - 1)

            inp_frame = build_frame(inp_chunks[t], pi_prev)
            tgt_frame = build_data_target(tgt_chunks[t])

            z = cell.encode(inp_frame)
            data_pred = cell.decode(z)
            data_loss = ((data_pred - tgt_frame) ** 2 * data_mask).sum() / data_mask.sum()

            apply_sem = (sem_mode == "every_chunk") or is_last
            if apply_sem:
                sem_pred = sem_head(z)
                sem_loss = ((sem_pred - tgt_sem) ** 2).mean() * SEMANTIC_WEIGHT
                total_loss = data_loss + sem_loss
            else:
                total_loss = data_loss

            cell.optimizer.zero_grad()
            sem_opt.zero_grad()
            total_loss.backward()
            cell.optimizer.step()
            if apply_sem:
                sem_opt.step()

            cell.record(total_loss.item(), z.detach())

            if use_pi:
                pi_prev = z.detach()

        if step >= seed_steps:
            signal = cell.growth_signal()
            if signal == GrowthSignal.EXPAND:
                split_events += 1
                reset_growth_state(cell)
            elif signal == GrowthSignal.DEEPEN:
                deepen_signals += 1

        if (step + 1) % 2000 == 0:
            elapsed = time.time() - t0
            print(f"    Step {step + 1}/{total_steps} ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"    完成 ({elapsed:.1f}s), splits={split_events}, deepen={deepen_signals}")

    return cell, sem_head, {
        "split_events": split_events,
        "deepen_signals": deepen_signals,
        "elapsed": elapsed,
    }


# ============================================================
# 评估
# ============================================================
def evaluate(
    cells: list[Cell],
    sem_heads: list[nn.Linear],
    serializer: Serializer,
    use_pi: bool,
    sem_mode: str,
    label: str,
) -> dict:
    """评估序列化+独立语义头的分类准确率。"""
    print(f"\n  评估: {label} ({EVAL_SAMPLES_PER_CLASS} 样本/类, sem={sem_mode})")

    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen_eval.reset(seed=9999)

    for c in cells:
        for p in c._all_params():
            p.requires_grad = False
    for h in sem_heads:
        for p in h.parameters():
            p.requires_grad = False

    correct = 0
    total = 0
    per_class_correct = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}

    with torch.no_grad():
        for cls in range(10):
            for _ in range(EVAL_SAMPLES_PER_CLASS):
                input_frame, _ = gen_eval.step()
                true_label = input_frame[784:].argmax().item()
                pixels, _ = extract_pixels_and_label(input_frame)
                chunks = serializer.serialize(pixels.to(DEVICE))
                n_chunks = len(chunks)

                if len(cells) == 1:
                    cell, head = cells[0], sem_heads[0]
                    pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
                    sem_preds: list[torch.Tensor] = []
                    for t in range(n_chunks):
                        frame = build_frame(chunks[t], pi_prev)
                        sem_preds.append(head(cell.encode(frame)))
                        if use_pi:
                            pi_prev = cell.encode(frame).detach()
                    if sem_mode == "every_chunk":
                        semantic_pred = torch.stack(sem_preds).mean(dim=0)
                    else:
                        semantic_pred = sem_preds[-1]
                else:
                    best_semantic = None
                    best_total_err = float("inf")
                    for ci, (cell, head) in enumerate(zip(cells, sem_heads)):
                        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
                        total_err = 0.0
                        cell_sem_preds: list[torch.Tensor] = []
                        for t in range(n_chunks):
                            frame = build_frame(chunks[t], pi_prev)
                            pred = cell.predict(frame)
                            err = ((pred[:CHUNK_WIDTH] - chunks[t]) ** 2).mean().item()
                            total_err += err
                            cell_sem_preds.append(head(cell.encode(frame)))
                            if use_pi:
                                pi_prev = cell.encode(frame).detach()
                        if total_err < best_total_err:
                            best_total_err = total_err
                            if sem_mode == "every_chunk":
                                best_semantic = torch.stack(
                                    cell_sem_preds
                                ).mean(dim=0)
                            else:
                                best_semantic = cell_sem_preds[-1]
                    semantic_pred = best_semantic

                predicted = semantic_pred.argmax().item()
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

    print(f"    总体准确率: {accuracy:.1%}")
    print(f"    各类准确率:")
    for c in range(10):
        bar = "█" * int(per_class_acc[c] * 20)
        print(f"      类 {c}: {per_class_acc[c]:>5.1%} {bar}")

    return {"accuracy": accuracy, "per_class_acc": per_class_acc}


# ============================================================
# WTA 训练
# ============================================================
def train_wta(
    serializer: Serializer,
    sem_mode: str,
    seed_steps: int,
    wta_steps: int,
) -> tuple[list[Cell], list[nn.Linear]]:
    """WTA + 独立 SemHead。"""
    print(f"\n  WTA 训练: {MAX_WTA_NODES} 节点, "
          f"stride={serializer.stride} ({serializer.stride_pct*100:.0f}%), "
          f"sem={sem_mode}")

    torch.manual_seed(42)
    config = create_config()
    cells: list[Cell] = [Cell(config)]
    move_cell(cells[0], DEVICE)
    heads: list[nn.Linear] = [create_sem_head(DEVICE)]
    head_opts: list[torch.optim.Adam] = [
        torch.optim.Adam(heads[0].parameters(), lr=LR)
    ]

    data_mask = build_data_mask().to(DEVICE)

    # === Seed ===
    print(f"\n    Seed ({seed_steps} steps)...")
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )
    t0 = time.time()

    for step in range(seed_steps):
        input_frame, target_frame = gen_seed.step()
        inp_pixels, _ = extract_pixels_and_label(input_frame)
        tgt_pixels, tgt_semantic = extract_pixels_and_label(target_frame)
        inp_chunks = serializer.serialize(inp_pixels.to(DEVICE))
        tgt_chunks = serializer.serialize(tgt_pixels.to(DEVICE))
        tgt_sem = tgt_semantic.to(DEVICE)

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t in range(len(inp_chunks)):
            is_last = (t == len(inp_chunks) - 1)
            inp_frame = build_frame(inp_chunks[t], pi_prev)
            tgt_frame = build_data_target(tgt_chunks[t])

            z = cells[0].encode(inp_frame)
            data_pred = cells[0].decode(z)
            data_loss = ((data_pred - tgt_frame) ** 2 * data_mask).sum() / data_mask.sum()

            apply_sem = (sem_mode == "every_chunk") or is_last
            if apply_sem:
                sem_pred = heads[0](z)
                sem_loss = ((sem_pred - tgt_sem) ** 2).mean() * SEMANTIC_WEIGHT
                total_loss = data_loss + sem_loss
            else:
                total_loss = data_loss

            cells[0].optimizer.zero_grad()
            head_opts[0].zero_grad()
            total_loss.backward()
            cells[0].optimizer.step()
            if apply_sem:
                head_opts[0].step()

            cells[0].record(total_loss.item(), z.detach())
            pi_prev = z.detach()

    print(f"    Seed 完成 ({time.time()-t0:.1f}s)")

    # === WTA ===
    print(f"\n    WTA ({wta_steps} steps)...")
    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=142,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )
    split_events = 0
    freeze_events = 0
    deepen_signals = 0
    t0 = time.time()

    for step in range(wta_steps):
        input_frame, target_frame = gen_wta.step()
        inp_pixels, _ = extract_pixels_and_label(input_frame)
        tgt_pixels, tgt_semantic = extract_pixels_and_label(target_frame)
        inp_chunks = serializer.serialize(inp_pixels.to(DEVICE))
        tgt_chunks = serializer.serialize(tgt_pixels.to(DEVICE))
        tgt_sem = tgt_semantic.to(DEVICE)
        n_chunks = len(inp_chunks)

        # 竞争：每个 cell 跑完整序列，取平均感知误差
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

        # winner 训练
        winner = cells[best_idx]
        winner_head = heads[best_idx]
        winner_opt = head_opts[best_idx]

        if winner.state == CellState.ACTIVE:
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t in range(n_chunks):
                is_last = (t == n_chunks - 1)
                inp_frame = build_frame(inp_chunks[t], pi_prev)
                tgt_frame = build_data_target(tgt_chunks[t])

                z = winner.encode(inp_frame)
                data_pred = winner.decode(z)
                data_loss = (
                    (data_pred - tgt_frame) ** 2 * data_mask
                ).sum() / data_mask.sum()

                apply_sem = (sem_mode == "every_chunk") or is_last
                if apply_sem:
                    sem_pred = winner_head(z)
                    sem_loss = (
                        (sem_pred - tgt_sem) ** 2
                    ).mean() * SEMANTIC_WEIGHT
                    total_loss = data_loss + sem_loss
                else:
                    total_loss = data_loss

                winner.optimizer.zero_grad()
                winner_opt.zero_grad()
                total_loss.backward()
                winner.optimizer.step()
                if apply_sem:
                    winner_opt.step()

                winner.record(total_loss.item(), z.detach())
                pi_prev = z.detach()

            # 生长检测
            signal = winner.growth_signal()
            if len(cells) < MAX_WTA_NODES and signal == GrowthSignal.EXPAND:
                child = winner.clone_mutate()
                move_cell(child, DEVICE)
                cells.append(child)
                child_head = clone_sem_head(winner_head, config, DEVICE)
                heads.append(child_head)
                head_opts.append(torch.optim.Adam(child_head.parameters(), lr=LR))
                reset_growth_state(winner)
                split_events += 1
            elif signal == GrowthSignal.DEEPEN:
                deepen_signals += 1

            if winner.should_freeze():
                z_snap = winner.encode(
                    build_frame(inp_chunks[-1], pi_prev)
                )
                winner.freeze(z_snap.detach())
                freeze_events += 1

        if (step + 1) % 2000 == 0:
            print(f"    Step {step + 1}/{wta_steps}: "
                  f"nodes={len(cells)}, frozen="
                  f"{sum(1 for c in cells if c.state == CellState.FROZEN)}, "
                  f"splits={split_events}")

    elapsed = time.time() - t0
    n_frozen = sum(1 for c in cells if c.state == CellState.FROZEN)
    print(f"    WTA 完成 ({elapsed:.1f}s): nodes={len(cells)}, "
          f"frozen={n_frozen}, splits={split_events}, deepen={deepen_signals}")

    return cells, heads


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 24: 序列化 + 独立语义头")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  帧结构: [chunk={CHUNK_WIDTH} | PI={PI_WIDTH}] = {FRAME_WIDTH}")
    print(f"  语义: 独立 SemHead({PI_WIDTH}→{SEMANTIC_WIDTH})")

    t_total = time.time()
    results = {}
    ser_100 = Serializer(CHUNK_WIDTH, stride_pct=1.0)
    ser_50 = Serializer(CHUNK_WIDTH, stride_pct=0.5)

    # ===== Phase A: 单 Cell =====
    print("\n" + "=" * 70)
    print("Phase A: 单 Cell 验证")
    print("=" * 70)

    # A1: stride=100%, 无PI, every_chunk
    cell_a1, head_a1, stats_a1 = train_single_cell(
        ser_100, use_pi=False, sem_mode="every_chunk",
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A1: stride=100%, 无PI, every_chunk",
    )
    eval_a1 = evaluate(
        [cell_a1], [head_a1], ser_100, use_pi=False,
        sem_mode="every_chunk", label="A1",
    )
    results["A1"] = {**eval_a1, **stats_a1, "stride": "100%", "pi": False, "sem": "every"}

    # A2: stride=100%, 有PI, every_chunk
    cell_a2, head_a2, stats_a2 = train_single_cell(
        ser_100, use_pi=True, sem_mode="every_chunk",
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A2: stride=100%, 有PI, every_chunk",
    )
    eval_a2 = evaluate(
        [cell_a2], [head_a2], ser_100, use_pi=True,
        sem_mode="every_chunk", label="A2",
    )
    results["A2"] = {**eval_a2, **stats_a2, "stride": "100%", "pi": True, "sem": "every"}

    # A3: stride=50%, 有PI, every_chunk
    cell_a3, head_a3, stats_a3 = train_single_cell(
        ser_50, use_pi=True, sem_mode="every_chunk",
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A3: stride=50%, 有PI, every_chunk",
    )
    eval_a3 = evaluate(
        [cell_a3], [head_a3], ser_50, use_pi=True,
        sem_mode="every_chunk", label="A3",
    )
    results["A3"] = {**eval_a3, **stats_a3, "stride": "50%", "pi": True, "sem": "every"}

    # A4: stride=100%, 有PI, last_only（对照信号密度）
    cell_a4, head_a4, stats_a4 = train_single_cell(
        ser_100, use_pi=True, sem_mode="last_only",
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A4: stride=100%, 有PI, last_only",
    )
    eval_a4 = evaluate(
        [cell_a4], [head_a4], ser_100, use_pi=True,
        sem_mode="last_only", label="A4",
    )
    results["A4"] = {**eval_a4, **stats_a4, "stride": "100%", "pi": True, "sem": "last"}

    # ===== Phase B: WTA =====
    print("\n" + "=" * 70)
    print("Phase B: WTA 对比")
    print("=" * 70)

    cells_b1, heads_b1 = train_wta(
        ser_100, sem_mode="every_chunk",
        seed_steps=SEED_STEPS, wta_steps=WTA_STEPS,
    )
    eval_b1 = evaluate(
        cells_b1, heads_b1, ser_100, use_pi=True,
        sem_mode="every_chunk", label="B1 (WTA stride=100%)",
    )
    results["B1"] = {
        **eval_b1,
        "stride": "100%", "sem": "every",
        "total_nodes": len(cells_b1),
        "frozen": sum(1 for c in cells_b1 if c.state == CellState.FROZEN),
    }

    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    b1_acc = results["B1"]["accuracy"]
    criteria = [
        (f"A2 > A1（PI 反馈有正面效果）: {results['A2']['accuracy']:.1%} vs {results['A1']['accuracy']:.1%}",
         results["A2"]["accuracy"] > results["A1"]["accuracy"]),
        (f"A2 > A4（every_chunk > last_only）: {results['A2']['accuracy']:.1%} vs {results['A4']['accuracy']:.1%}",
         results["A2"]["accuracy"] > results["A4"]["accuracy"]),
        (f"B1 ≥ 80%: {b1_acc:.1%}",
         b1_acc >= 0.80),
        (f"B1 接近基线 82.9%: {b1_acc:.1%} (差距 {(b1_acc - 0.829)*100:+.1f}%)",
         b1_acc >= 0.82),
    ]

    all_pass = True
    for desc, passed in criteria:
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    # ===== 历史对比 =====
    print("\n" + "=" * 70)
    print("全历史对比")
    print("=" * 70)
    print(f"  {'配置':<35} {'准确率':>8} {'架构':>15}")
    print(f"  {'-'*60}")
    print(f"  {'Step21 基线 (patch+共享dec)':<35} {'82.9%':>8} {'206→8→206':>15}")
    print(f"  {'Step22 B1 (序列化+共享dec)':<35} {'58.2%':>8} {'214→8→214':>15}")
    print(f"  {'Step22b (every_chunk+共享dec)':<35} {'36.9%':>8} {'214→8→214':>15}")
    print(f"  {'Step23 (patch+独立head)':<35} {'83.3%':>8} {'196→8→196+10':>15}")
    print(f"  {'-'*60}")
    for key in ["A1", "A2", "A3", "A4", "B1"]:
        r = results[key]
        pi_str = "PI" if r.get("pi", True) else "noPi"
        sem_str = r.get("sem", "every")
        desc = f"Step24 {key} ({r['stride']},{pi_str},{sem_str})"
        print(f"  {desc:<35} {r['accuracy']:>7.1%} {'204→8→204+10':>15}")

    print(f"\n  总耗时: {t_total:.1f}s")
    print()

    return results


if __name__ == "__main__":
    results = main()
