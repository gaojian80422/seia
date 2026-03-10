"""
Step 21: 分形架构端到端实验验证。

Step 20 完成分形重设计（14→6 文件，源码 -78%，108 测试通过）。
本实验验证新架构（cell.py/tissue.py/link.py/library.py）的端到端功能。

Phase A: ShiftSequence 基础验证
  A1 - 单 Cell 学习
  A2 - 纵向链学习
  A3 - 冻结→入库→恢复

Phase B: MNIST 2×2 网格 WTA 分类
  2×2 网格，每 Tile 14×14=196 像素，PI=8
  Per-Tile WTA（最多 8 节点/Tile）
  配置复用 Step 18 最佳：sw=50, WTA=8000, lr=5e-4

成功标准：
  1. Phase A 全部通过
  2. MNIST ≥ 80%
  3. MNIST ≥ 82%（匹配 Step 18 基线 82.2%）

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step21_fractal_validation.py'
"""
import sys
import time

import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.cell import Cell, CellState, GrowthSignal
from src.link import Link
from src.library import Library
from src.data import ShiftSequenceGenerator, MNISTGenerator

# ============================================================
# MNIST 常量
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 206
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
def create_mnist_config() -> SEIAConfig:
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


def split_patches(frame: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    """794 维帧 → 4 个 206 维 patch 帧（14×14 像素 + 10 语义）。"""
    pixels = frame[:784].reshape(28, 28)
    semantic = frame[784:]
    patches = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = pixels[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = torch.cat([patch, semantic.clone()])
    return patches


def apply_semantic_dropout(frame: torch.Tensor) -> torch.Tensor:
    out = frame.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def create_train_mask() -> torch.Tensor:
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = SEMANTIC_WEIGHT
    return mask


def perception_error(cell: Cell, frame: torch.Tensor) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        pred = cell.predict(frame)
        err = (
            (pred[:PERCEPTION_WIDTH] - frame[:PERCEPTION_WIDTH]) ** 2
        ).mean().item()
    return err, pred


def select_winner(cells: list[Cell], frame: torch.Tensor) -> tuple[int, float]:
    best_idx, best_err = 0, float("inf")
    for i, cell in enumerate(cells):
        err, _ = perception_error(cell, frame)
        if err < best_err:
            best_idx, best_err = i, err
    return best_idx, best_err


def reset_growth_state(cell: Cell) -> None:
    """分裂后重置生长检测状态（等价于旧 BifurcationTrigger 重建）。"""
    cell._plateau_count = 0
    cell._pi_buffer.clear()
    cell._warmup_pi_vars = []
    cell._adaptive_entropy_th = None


# ============================================================
# Phase A: ShiftSequence 基础验证
# ============================================================
def phase_a_shift_sequence() -> dict:
    print("\n" + "=" * 70)
    print("Phase A: ShiftSequence 基础验证")
    print("=" * 70)

    config = SEIAConfig(
        pi_width=4, input_width=8, lr=1e-2,
        history_window=20, plateau_patience=10,
        freeze_patience=20, warmup_steps=10,
        freeze_ratio=0.3,
    )

    # A1: 单 Cell 学习
    print("\n  A1: 单 Cell 学习...")
    cell = Cell(config)
    gen = ShiftSequenceGenerator(width=8)

    errors: list[float] = []
    for t in range(200):
        frame_t = gen.get_frame(t)
        frame_next = gen.get_frame(t + 1)
        pred = cell.predict(frame_t)
        err = cell.compute_error(pred, frame_next)
        loss = cell.learn(err)
        z = cell.encode(frame_t)
        cell.record(loss, z)
        errors.append(loss)

    early = sum(errors[:20]) / 20
    late = sum(errors[-20:]) / 20
    a1_pass = late < early
    print(f"    误差: {early:.4f} → {late:.4f} ({'✓' if a1_pass else '✗'})")
    print(f"    FM 余额: {cell.fm_balance:.6f}")

    # A2: 纵向链学习
    print("\n  A2: 纵向链学习...")
    cell2 = Cell(config)
    child = cell2.spawn_child()
    gen2 = ShiftSequenceGenerator(width=8)

    link_params = cell2.child_links[0].parameters()
    link_opt = torch.optim.Adam(link_params, lr=config.lr)

    errors2: list[float] = []
    for t in range(200):
        frame_t = gen2.get_frame(t)
        frame_next = gen2.get_frame(t + 1)
        pred, z, v_errors = cell2.forward_chain(frame_t)
        err = cell2.compute_error(pred, frame_next)
        total_loss = err
        for ve in v_errors:
            total_loss = total_loss + ve * 0.1

        cell2.optimizer.zero_grad()
        child.optimizer.zero_grad()
        link_opt.zero_grad()
        total_loss.backward()
        cell2.optimizer.step()
        child.optimizer.step()
        link_opt.step()
        errors2.append(err.item())

    early2 = sum(errors2[:20]) / 20
    late2 = sum(errors2[-20:]) / 20
    a2_pass = late2 < early2
    print(f"    误差: {early2:.4f} → {late2:.4f} ({'✓' if a2_pass else '✗'})")

    # A3: 冻结→入库→恢复
    print("\n  A3: 冻结→入库→恢复...")
    config3 = SEIAConfig(
        pi_width=4, input_width=8, lr=1e-2,
        freeze_patience=5, warmup_steps=3,
        freeze_ratio=1.0, history_window=10,
    )
    cell3 = Cell(config3)
    gen3 = ShiftSequenceGenerator(width=8)
    library = Library()

    frozen = False
    freeze_step = -1
    for t in range(300):
        frame_t = gen3.get_frame(t)
        frame_next = gen3.get_frame(t + 1)
        pred = cell3.predict(frame_t)
        err = cell3.compute_error(pred, frame_next)
        cell3.learn(err)
        z = cell3.encode(frame_t)
        cell3.record(err.item(), z)

        if cell3.should_freeze():
            cell3.freeze(z.detach())
            frozen = True
            freeze_step = t
            break

    a3_frozen = frozen and cell3.state == CellState.FROZEN
    a3_match = False

    if a3_frozen:
        op_id = library.register(
            cell3, cell3.identity_code,
            fm_value=cell3.latest_fm,
            frozen_error=cell3.latest_error,
        )
        results = library.retrieve(cell3.identity_code, top_k=1)
        restored = library.instantiate(op_id, config3)

        x = torch.randn(8)
        pred_orig = cell3.predict(x)
        pred_rest = restored.predict(x)
        a3_match = torch.allclose(pred_orig, pred_rest, atol=1e-5)

    print(f"    冻结: {'✓' if a3_frozen else '✗'} (step {freeze_step})")
    print(f"    恢复匹配: {'✓' if a3_match else '✗'}")
    print(f"    库大小: {len(library)}")

    return {
        "a1_pass": a1_pass,
        "a2_pass": a2_pass,
        "a3_frozen": a3_frozen,
        "a3_match": a3_match,
    }


# ============================================================
# Phase B: MNIST 2×2 WTA
# ============================================================
def phase_b_mnist() -> dict:
    print("\n" + "=" * 70)
    print("Phase B: MNIST 2×2 WTA 分类验证")
    print("=" * 70)
    print(f"  设备: {DEVICE}")
    print(f"  网格: {GRID_ROWS}×{GRID_COLS}, patch {PATCH_H}×{PATCH_W}={PERCEPTION_WIDTH}px")
    print(f"  观察帧: {FRAME_WIDTH}d (感知={PERCEPTION_WIDTH} + 语义={SEMANTIC_WIDTH})")
    print(f"  PI={PI_WIDTH}, 压缩比 {FRAME_WIDTH}:{PI_WIDTH}={FRAME_WIDTH // PI_WIDTH}:1")
    print(f"  最大节点/Tile: {MAX_NODES_PER_TILE}")
    print(f"  sw={SEMANTIC_WEIGHT}, seed={SEED_STEPS}, WTA={WTA_STEPS}, lr={LR}")

    torch.manual_seed(42)
    config = create_mnist_config()
    train_mask = create_train_mask().to(DEVICE)

    tile_cells: dict[tuple[int, int], list[Cell]] = {}
    for pos in POSITIONS:
        cell = Cell(config)
        move_cell(cell, DEVICE)
        tile_cells[pos] = [cell]

    # ===== B1: 种子训练 =====
    print(f"\n  B1: 种子训练 ({SEED_STEPS} steps)...")
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=42,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen_seed.step()
        input_patches = split_patches(input_frame)
        target_patches = split_patches(target_frame)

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

    # ===== B2: WTA 生长 =====
    print(f"\n  B2: WTA 生长 ({WTA_STEPS} steps)...")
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
        input_patches = split_patches(input_frame)
        target_patches = split_patches(target_frame)

        for pos in POSITIONS:
            inp = apply_semantic_dropout(input_patches[pos]).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            cells = tile_cells[pos]

            winner_idx, _ = select_winner(cells, inp)
            winner = cells[winner_idx]

            if winner.state == CellState.ACTIVE:
                pred = winner.predict(inp)
                err = winner.compute_error(pred, tgt, mask=train_mask)
                loss = winner.learn(err)
                z = winner.encode(inp)
                winner.record(loss, z)

                if winner.should_freeze():
                    winner.freeze(z.detach())
                    freeze_events.append((step, pos, winner_idx))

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
          f"deepen_signals={deepen_signals}")

    # Tile 分布
    print(f"\n    Tile 节点分布:")
    for pos in POSITIONS:
        cs = tile_cells[pos]
        n_f = sum(1 for c in cs if c.state == CellState.FROZEN)
        print(f"      {pos}: {len(cs)} nodes ({n_f} frozen)")

    # 推理模式：冻结所有活跃参数
    for cs in tile_cells.values():
        for cell in cs:
            if cell.state == CellState.ACTIVE:
                for p in cell._all_params():
                    p.requires_grad = False

    # ===== B3: 评估 =====
    print(f"\n  B3: 评估 ({EVAL_SAMPLES_PER_CLASS} 样本/类)...")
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
                input_patches = split_patches(input_frame)

                semantic_preds = []
                for pos in POSITIONS:
                    patch = apply_semantic_dropout(
                        input_patches[pos]
                    ).to(DEVICE)

                    best_err, best_pred = float("inf"), None
                    for cell in tile_cells[pos]:
                        err, pred = perception_error(cell, patch)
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
        "freeze_events": len(freeze_events),
        "deepen_signals": deepen_signals,
        "t_seed": t_seed,
        "t_wta": t_wta,
    }


# ============================================================
# 主函数
# ============================================================
def main():
    print("=" * 70)
    print("Step 21: 分形架构端到端实验验证")
    print("=" * 70)

    t_total = time.time()
    phase_a = phase_a_shift_sequence()
    phase_b = phase_b_mnist()
    t_total = time.time() - t_total

    # ===== 成功标准 =====
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    criteria = [
        ("A1: ShiftSequence 单 Cell 误差下降", phase_a["a1_pass"]),
        ("A2: 纵向链误差下降", phase_a["a2_pass"]),
        ("A3: 冻结→入库→恢复完整",
         phase_a["a3_frozen"] and phase_a["a3_match"]),
        (f"B: MNIST ≥ 80%: {phase_b['accuracy']:.1%}",
         phase_b["accuracy"] >= 0.80),
        (f"B: MNIST ≥ 82% (匹配基线): {phase_b['accuracy']:.1%}",
         phase_b["accuracy"] >= 0.82),
    ]

    all_pass = True
    for desc, passed in criteria:
        status = "通过" if passed else "未达"
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}: {status}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    # 总结
    print("\n" + "=" * 70)
    print("实验总结")
    print("=" * 70)
    a_all = all(v for v in phase_a.values())
    print(f"  Phase A (ShiftSequence): {'全部通过' if a_all else '部分失败'}")
    print(f"  Phase B (MNIST): {phase_b['accuracy']:.1%} "
          f"(基线 82.2%, 差距 {(phase_b['accuracy'] - 0.822) * 100:+.1f}%)")
    print(f"  总节点: {phase_b['total_nodes']} "
          f"(冻结 {phase_b['total_frozen']})")
    print(f"  分裂事件: {phase_b['split_events']}, "
          f"DEEPEN 信号: {phase_b['deepen_signals']}")
    print(f"  总耗时: {t_total:.1f}s")
    print()

    return {"phase_a": phase_a, "phase_b": phase_b, "all_pass": all_pass}


if __name__ == "__main__":
    results = main()
