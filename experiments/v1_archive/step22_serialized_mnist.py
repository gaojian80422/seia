"""
Step 22: 时间序列化 + PI 反馈实验。

用 Serializer（滑动窗口）替代 2D patch 切分，验证：
  - 序列化能否替代空间切分
  - PI 反馈是否提供有效时间记忆
  - 重叠窗口是否提升准确率

Phase A: 单 Cell 概念验证
  A1 - stride=100%, 无PI反馈（消融基线）
  A2 - stride=100%, 有PI反馈
  A3 - stride=50%,  有PI反馈（重叠效果）

Phase B: WTA 公平对比
  B1 - 最佳stride + PI + WTA=8，对比 Step 21 基线 82.9%

帧结构: [data_chunk | semantic_zone | PI_feedback]
语义策略: last_only — 只有末帧 target 含语义标签

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step22_serialized_mnist.py'
"""
import sys
import time

import torch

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
FRAME_WIDTH = CHUNK_WIDTH + SEMANTIC_WIDTH + PI_WIDTH  # 214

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


def build_frame(
    chunk: torch.Tensor,
    semantic: torch.Tensor,
    pi_prev: torch.Tensor,
) -> torch.Tensor:
    """构造统一帧: [data_chunk | semantic_zone | PI_feedback]。"""
    return torch.cat([chunk, semantic, pi_prev])


def build_target(
    chunk: torch.Tensor,
    semantic: torch.Tensor,
    is_last: bool,
    semantic_mode: str = "last_only",
) -> torch.Tensor:
    """构造 target 帧。

    semantic_mode:
      "last_only" — 仅末帧含语义（Step 22 原始设计）
      "every_chunk" — 每帧都含语义（信号密度对齐 patch 方案）
    """
    if semantic_mode == "every_chunk":
        sem = semantic
    else:
        sem = semantic if is_last else torch.zeros(SEMANTIC_WIDTH)
    pi_zone = torch.zeros(PI_WIDTH)
    return torch.cat([chunk, sem, pi_zone])


def build_mask(is_last: bool, semantic_mode: str = "last_only") -> torch.Tensor:
    """构造 loss mask。数据区=1, PI区=0, 语义区按模式决定。"""
    mask = torch.ones(FRAME_WIDTH)
    mask[CHUNK_WIDTH + SEMANTIC_WIDTH :] = 0.0  # PI 区不计 loss
    if semantic_mode == "every_chunk":
        mask[CHUNK_WIDTH : CHUNK_WIDTH + SEMANTIC_WIDTH] = SEMANTIC_WEIGHT
    elif is_last:
        mask[CHUNK_WIDTH : CHUNK_WIDTH + SEMANTIC_WIDTH] = SEMANTIC_WEIGHT
    else:
        mask[CHUNK_WIDTH : CHUNK_WIDTH + SEMANTIC_WIDTH] = 0.0
    return mask


def extract_pixels_and_label(frame_794: torch.Tensor):
    """从 MNISTGenerator 的 794 维帧中分离像素和标签。"""
    pixels = frame_794[:784]
    semantic = frame_794[784:]
    return pixels, semantic


def perception_error_serialized(
    cell: Cell, chunk: torch.Tensor, pi_prev: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """序列化模式的感知误差（只比较数据区）。"""
    frame = build_frame(chunk, torch.zeros(SEMANTIC_WIDTH).to(chunk.device), pi_prev)
    with torch.no_grad():
        pred = cell.predict(frame)
        err = ((pred[:CHUNK_WIDTH] - chunk) ** 2).mean().item()
    return err, pred


# ============================================================
# 单 Cell 训练（Phase A 用）
# ============================================================
def train_single_cell(
    serializer: Serializer,
    use_pi: bool,
    seed_steps: int,
    train_steps: int,
    label: str,
    semantic_mode: str = "last_only",
) -> tuple[Cell, dict]:
    """训练单个 Cell（无 WTA）。"""
    print(f"\n  训练: {label}")
    print(f"    chunk_width={CHUNK_WIDTH}, stride={serializer.stride} "
          f"({serializer.stride_pct*100:.0f}%), PI={'有' if use_pi else '无'}, "
          f"语义={semantic_mode}")

    torch.manual_seed(42)
    config = create_config()
    cell = Cell(config)
    move_cell(cell, DEVICE)

    mask_nolast = build_mask(False, semantic_mode).to(DEVICE)
    mask_last = build_mask(True, semantic_mode).to(DEVICE)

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
        tgt_sem_dev = tgt_semantic.to(DEVICE)

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        n_chunks = len(inp_chunks)

        for t in range(n_chunks):
            is_last = (t == n_chunks - 1)
            inp_frame = build_frame(
                inp_chunks[t],
                torch.zeros(SEMANTIC_WIDTH, device=DEVICE),
                pi_prev,
            )
            tgt_frame = build_target(
                tgt_chunks[t], tgt_sem_dev, is_last, semantic_mode
            ).to(DEVICE)
            mask = mask_last if is_last else mask_nolast

            pred = cell.predict(inp_frame)
            err = cell.compute_error(pred, tgt_frame, mask=mask)
            loss = cell.learn(err)
            z = cell.encode(inp_frame)
            cell.record(loss, z)

            if use_pi:
                pi_prev = z.detach()

        # 生长检测（只在训练阶段）
        if step >= seed_steps:
            signal = cell.growth_signal()
            if signal == GrowthSignal.EXPAND:
                split_events += 1
                reset_growth_state(cell)
            elif signal == GrowthSignal.DEEPEN:
                deepen_signals += 1

        if (step + 1) % 2000 == 0:
            elapsed = time.time() - t0
            print(f"    Step {step+1}/{total_steps} ({elapsed:.1f}s)")

    elapsed = time.time() - t0
    print(f"    完成 ({elapsed:.1f}s), "
          f"splits={split_events}, deepen={deepen_signals}")

    return cell, {
        "elapsed": elapsed,
        "split_events": split_events,
        "deepen_signals": deepen_signals,
    }


# ============================================================
# 评估
# ============================================================
def evaluate(
    cells: list[Cell],
    serializer: Serializer,
    use_pi: bool,
    label: str,
    semantic_mode: str = "last_only",
) -> dict:
    """评估序列化分类准确率。多 Cell 时用 WTA 选 winner。

    every_chunk 模式：取所有 chunk 语义预测的平均值。
    last_only 模式：仅取末帧语义预测。
    """
    print(f"\n  评估: {label} ({EVAL_SAMPLES_PER_CLASS} 样本/类, "
          f"语义={semantic_mode})")

    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    gen_eval.reset(seed=9999)

    for c in cells:
        for p in c._all_params():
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
                    cell = cells[0]
                    pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
                    sem_preds: list[torch.Tensor] = []
                    for t in range(n_chunks):
                        frame = build_frame(
                            chunks[t],
                            torch.zeros(SEMANTIC_WIDTH, device=DEVICE),
                            pi_prev,
                        )
                        pred = cell.predict(frame)
                        sem_preds.append(
                            pred[CHUNK_WIDTH : CHUNK_WIDTH + SEMANTIC_WIDTH]
                        )
                        if use_pi:
                            pi_prev = cell.encode(frame).detach()
                    if semantic_mode == "every_chunk":
                        semantic_pred = torch.stack(sem_preds).mean(dim=0)
                    else:
                        semantic_pred = sem_preds[-1]
                else:
                    best_semantic = None
                    best_total_err = float("inf")
                    for cell in cells:
                        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
                        total_err = 0.0
                        cell_sem_preds: list[torch.Tensor] = []
                        for t in range(n_chunks):
                            frame = build_frame(
                                chunks[t],
                                torch.zeros(SEMANTIC_WIDTH, device=DEVICE),
                                pi_prev,
                            )
                            pred = cell.predict(frame)
                            err = (
                                (pred[:CHUNK_WIDTH] - chunks[t]) ** 2
                            ).mean().item()
                            total_err += err
                            cell_sem_preds.append(
                                pred[CHUNK_WIDTH : CHUNK_WIDTH + SEMANTIC_WIDTH]
                            )
                            if use_pi:
                                pi_prev = cell.encode(frame).detach()
                        if total_err < best_total_err:
                            best_total_err = total_err
                            if semantic_mode == "every_chunk":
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
# WTA 训练（Phase B 用）
# ============================================================
def train_wta(
    serializer: Serializer,
    seed_steps: int,
    wta_steps: int,
    semantic_mode: str = "last_only",
) -> list[Cell]:
    """WTA 训练：多 Cell 竞争，winner 独占学习。"""
    print(f"\n  WTA 训练: {MAX_WTA_NODES} 节点, "
          f"stride={serializer.stride} ({serializer.stride_pct*100:.0f}%), "
          f"语义={semantic_mode}")

    torch.manual_seed(42)
    config = create_config()
    cells: list[Cell] = [Cell(config)]
    move_cell(cells[0], DEVICE)

    mask_nolast = build_mask(False, semantic_mode).to(DEVICE)
    mask_last = build_mask(True, semantic_mode).to(DEVICE)

    # === Seed 阶段 ===
    print(f"\n    Seed 阶段 ({seed_steps} steps)...")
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
        tgt_sem_dev = tgt_semantic.to(DEVICE)

        pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
        for t in range(len(inp_chunks)):
            is_last = (t == len(inp_chunks) - 1)
            inp_frame = build_frame(
                inp_chunks[t],
                torch.zeros(SEMANTIC_WIDTH, device=DEVICE),
                pi_prev,
            )
            tgt_frame = build_target(
                tgt_chunks[t], tgt_sem_dev, is_last, semantic_mode
            ).to(DEVICE)
            mask = mask_last if is_last else mask_nolast

            pred = cells[0].predict(inp_frame)
            err = cells[0].compute_error(pred, tgt_frame, mask=mask)
            loss = cells[0].learn(err)
            z = cells[0].encode(inp_frame)
            cells[0].record(loss, z)
            pi_prev = z.detach()

    print(f"    Seed 完成 ({time.time()-t0:.1f}s)")

    # === WTA 阶段 ===
    print(f"\n    WTA 阶段 ({wta_steps} steps)...")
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
        tgt_sem_dev = tgt_semantic.to(DEVICE)
        n_chunks = len(inp_chunks)

        # WTA 选 winner：各 Cell 跑完整序列，选平均感知误差最低者
        best_idx = 0
        best_avg_err = float("inf")
        cell_pi_states: list[list[torch.Tensor]] = []

        with torch.no_grad():
            for ci, cell in enumerate(cells):
                pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
                total_err = 0.0
                pi_list: list[torch.Tensor] = []
                for t in range(n_chunks):
                    frame = build_frame(
                        inp_chunks[t],
                        torch.zeros(SEMANTIC_WIDTH, device=DEVICE),
                        pi_prev,
                    )
                    pred = cell.predict(frame)
                    err = ((pred[:CHUNK_WIDTH] - inp_chunks[t]) ** 2).mean().item()
                    total_err += err
                    pi_prev = cell.encode(frame).detach()
                    pi_list.append(pi_prev)
                cell_pi_states.append(pi_list)
                avg_err = total_err / n_chunks
                if avg_err < best_avg_err:
                    best_avg_err = avg_err
                    best_idx = ci

        # winner 训练
        winner = cells[best_idx]
        if winner.state == CellState.ACTIVE:
            pi_prev = torch.zeros(PI_WIDTH, device=DEVICE)
            for t in range(n_chunks):
                is_last = (t == n_chunks - 1)
                inp_frame = build_frame(
                    inp_chunks[t],
                    torch.zeros(SEMANTIC_WIDTH, device=DEVICE),
                    pi_prev,
                )
                tgt_frame = build_target(
                    tgt_chunks[t], tgt_sem_dev, is_last, semantic_mode
                ).to(DEVICE)
                mask = mask_last if is_last else mask_nolast

                pred = winner.predict(inp_frame)
                err = winner.compute_error(pred, tgt_frame, mask=mask)
                loss = winner.learn(err)
                z = winner.encode(inp_frame)
                winner.record(loss, z)
                pi_prev = z.detach()

            if winner.should_freeze():
                winner.freeze(z.detach())
                freeze_events += 1

            if len(cells) < MAX_WTA_NODES:
                signal = winner.growth_signal()
                if signal == GrowthSignal.EXPAND:
                    child = winner.clone_mutate()
                    move_cell(child, DEVICE)
                    cells.append(child)
                    reset_growth_state(winner)
                    split_events += 1
                elif signal == GrowthSignal.DEEPEN:
                    deepen_signals += 1

        if (step + 1) % 2000 == 0:
            n_frozen = sum(1 for c in cells if c.state == CellState.FROZEN)
            print(f"    Step {step+1}/{wta_steps}: "
                  f"nodes={len(cells)}, frozen={n_frozen}, "
                  f"splits={split_events}")

    elapsed = time.time() - t0
    n_frozen = sum(1 for c in cells if c.state == CellState.FROZEN)
    print(f"    WTA 完成 ({elapsed:.1f}s): nodes={len(cells)}, "
          f"frozen={n_frozen}, splits={split_events}, "
          f"deepen={deepen_signals}")

    return cells


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 22: 时间序列化 + PI 反馈实验")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  帧结构: [chunk={CHUNK_WIDTH} | semantic={SEMANTIC_WIDTH} | PI={PI_WIDTH}] = {FRAME_WIDTH}")
    print(f"  语义策略: last_only")

    t_total = time.time()
    results = {}

    # ===== Phase A: 单 Cell 概念验证 =====
    print("\n" + "=" * 70)
    print("Phase A: 单 Cell 概念验证")
    print("=" * 70)

    # A1: stride=100%, 无PI
    ser_100 = Serializer(CHUNK_WIDTH, stride_pct=1.0)
    n_chunks_100 = ser_100.count_chunks(784)
    print(f"\n  A1 配置: stride=100% ({ser_100.stride}px), "
          f"chunks={n_chunks_100}, 无PI")
    cell_a1, stats_a1 = train_single_cell(
        ser_100, use_pi=False,
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A1: stride=100%, 无PI",
    )
    eval_a1 = evaluate([cell_a1], ser_100, use_pi=False, label="A1")
    results["A1"] = {**eval_a1, **stats_a1, "stride": "100%", "pi": False}

    # A2: stride=100%, 有PI
    print(f"\n  A2 配置: stride=100% ({ser_100.stride}px), "
          f"chunks={n_chunks_100}, 有PI")
    cell_a2, stats_a2 = train_single_cell(
        ser_100, use_pi=True,
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A2: stride=100%, 有PI",
    )
    eval_a2 = evaluate([cell_a2], ser_100, use_pi=True, label="A2")
    results["A2"] = {**eval_a2, **stats_a2, "stride": "100%", "pi": True}

    # A3: stride=50%, 有PI
    ser_50 = Serializer(CHUNK_WIDTH, stride_pct=0.5)
    n_chunks_50 = ser_50.count_chunks(784)
    print(f"\n  A3 配置: stride=50% ({ser_50.stride}px), "
          f"chunks={n_chunks_50}, 有PI")
    cell_a3, stats_a3 = train_single_cell(
        ser_50, use_pi=True,
        seed_steps=SEED_STEPS, train_steps=WTA_STEPS,
        label="A3: stride=50%, 有PI",
    )
    eval_a3 = evaluate([cell_a3], ser_50, use_pi=True, label="A3")
    results["A3"] = {**eval_a3, **stats_a3, "stride": "50%", "pi": True}

    # ===== Phase B: WTA 对比 =====
    print("\n" + "=" * 70)
    print("Phase B: WTA 公平对比")
    print("=" * 70)

    # 选 Phase A 最佳 stride
    best_a = max(["A1", "A2", "A3"], key=lambda k: results[k]["accuracy"])
    best_ser = ser_50 if results["A3"]["accuracy"] >= results["A2"]["accuracy"] else ser_100
    best_pi = results[best_a]["pi"]
    print(f"\n  Phase A 最佳: {best_a} ({results[best_a]['accuracy']:.1%})")
    print(f"  B1 使用: stride={best_ser.stride_pct*100:.0f}%, PI=有, WTA={MAX_WTA_NODES}")

    cells_b1 = train_wta(best_ser, seed_steps=SEED_STEPS, wta_steps=WTA_STEPS)
    eval_b1 = evaluate(cells_b1, best_ser, use_pi=True, label="B1 (WTA)")
    results["B1"] = {
        **eval_b1,
        "total_nodes": len(cells_b1),
        "frozen": sum(1 for c in cells_b1 if c.state == CellState.FROZEN),
    }

    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    criteria = [
        (f"A2 > A1（PI反馈有正面效果）: {results['A2']['accuracy']:.1%} vs {results['A1']['accuracy']:.1%}",
         results["A2"]["accuracy"] > results["A1"]["accuracy"]),
        (f"B1 ≥ 80%: {results['B1']['accuracy']:.1%}",
         results["B1"]["accuracy"] >= 0.80),
        (f"B1 接近基线 82.9%: {results['B1']['accuracy']:.1%} (差距 {(results['B1']['accuracy'] - 0.829)*100:+.1f}%)",
         results["B1"]["accuracy"] >= 0.82),
    ]

    all_pass = True
    for desc, passed in criteria:
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    # ===== 总结 =====
    print("\n" + "=" * 70)
    print("实验总结")
    print("=" * 70)
    print(f"  {'配置':<20} {'准确率':>8} {'PI':>4} {'stride':>8}")
    print(f"  {'-'*44}")
    for key in ["A1", "A2", "A3", "B1"]:
        r = results[key]
        pi_str = "有" if r.get("pi", True) else "无"
        stride_str = r.get("stride", "最佳")
        print(f"  {key:<20} {r['accuracy']:>7.1%} {pi_str:>4} {stride_str:>8}")
    print(f"  {'Step21 基线':<20} {'82.9%':>8} {'N/A':>4} {'patch':>8}")
    print(f"\n  总耗时: {t_total:.1f}s")
    print()

    return results


if __name__ == "__main__":
    results = main()
