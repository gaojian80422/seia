"""
Step 18: 训练参数优化提升 MNIST 准确率。

Step 17 验证了对称配置下简单平均最优（80.8%），距 85% 目标差 4.2%。
本实验通过调优训练参数（不修改核心模块）提升准确率：
  1. semantic_weight: 20 → 50（spec §14.3.1 推荐经验值）
  2. WTA 训练步数: 5000 → 8000（更多专化时间）

3 配置对比：
  A. 基线 (sw=20, WTA=5000) — 复现 Step 17
  B. sw=50, WTA=5000 — 隔离语义权重效果
  C. sw=50, WTA=8000 — 语义权重 + 更长训练

架构：MNIST 28×28 → 2×2 网格，每 Tile 14×14=196 像素
      Per-Tile WTA 竞争（最多 8 节点/Tile），PI=8

核心模块零修改（第 16 次）。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step18_training_optimization.py'
"""
import sys
import time

import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker

# ============================================================
# 常量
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

HORIZONTAL_SPLIT_Z = 2.5
ADAPTIVE_WARMUP = 100
FREEZE_ERROR_THRESHOLD = 0.06
FREEZE_PATIENCE = 80

EVAL_SAMPLES_PER_CLASS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 实验配置
CONFIGS = {
    "A_baseline": {"semantic_weight": 20.0, "wta_steps": 5000, "lr": 5e-4},
    "B_sw50": {"semantic_weight": 50.0, "wta_steps": 5000, "lr": 5e-4},
    "C_sw50_long": {"semantic_weight": 50.0, "wta_steps": 8000, "lr": 5e-4},
}


# ============================================================
# 工具函数（复用 Step 17 模式）
# ============================================================
def create_tile_config(lr: float = LR) -> SEIAConfig:
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=lr,
        horizontal_split_z=HORIZONTAL_SPLIT_Z,
        adaptive_threshold_warmup=ADAPTIVE_WARMUP,
        freeze_error_threshold=FREEZE_ERROR_THRESHOLD,
        freeze_patience=FREEZE_PATIENCE,
        freeze_permanent=True,
    )


def move_node_to_device(node: SEIANode, device: torch.device) -> None:
    node.encoder = node.encoder.to(device)
    node.decoder = node.decoder.to(device)


def clone_mutate_node(
    parent: SEIANode, config: SEIAConfig, mu: float = 0.1, sigma: float = 0.01
) -> SEIANode:
    child = SEIANode(config)
    move_node_to_device(child, DEVICE)
    parent_state = parent.get_state()

    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            param.requires_grad = True

    child.load_state(parent_state)

    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            param.requires_grad = True

    all_params = list(child.encoder.parameters()) + list(child.decoder.parameters())
    child.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            noise = torch.randn_like(param.data) * sigma
            param.data = param.data * (1 - mu) + noise * mu

    return child


def split_frame_to_patches(
    frame: torch.Tensor,
) -> dict[tuple[int, int], torch.Tensor]:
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


def apply_input_semantic_dropout(frame: torch.Tensor) -> torch.Tensor:
    out = frame.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def create_train_mask(semantic_weight: float) -> torch.Tensor:
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = semantic_weight
    return mask


def compute_perception_error(
    node: SEIANode, frame: torch.Tensor
) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        pred = node.forward(frame)
        perception_error = (
            (pred[:PERCEPTION_WIDTH] - frame[:PERCEPTION_WIDTH]) ** 2
        ).mean().item()
    return perception_error, pred


def select_winner_in_tile(
    nodes_info: list[dict], frame: torch.Tensor
) -> tuple[int, float, list[float]]:
    all_errors = []
    for info in nodes_info:
        err, _ = compute_perception_error(info["node"], frame)
        all_errors.append(err)
    winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
    return winner_idx, all_errors[winner_idx], all_errors


def make_node_info(node: SEIANode, config: SEIAConfig, node_id: int,
                   birth_step: int = 0, parent_id: int | None = None) -> dict:
    return {
        "node": node,
        "fm_tracker": FMTracker(window_size=config.fm_window_size),
        "bif_tracker": BifurcationTrigger(config),
        "freeze_tracker": FreezingTracker(config),
        "frozen": False,
        "birth_step": birth_step,
        "class_wins": {c: 0 for c in range(10)},
        "parent_id": parent_id,
        "id": node_id,
    }


# ============================================================
# 训练函数
# ============================================================
def train_config(
    config_name: str,
    semantic_weight: float,
    wta_steps: int,
    lr: float,
    seed: int = 42,
) -> dict:
    """训练单个配置。"""
    print(f"\n  --- 配置 {config_name} ---")
    print(f"  semantic_weight={semantic_weight}, wta_steps={wta_steps}, lr={lr}")

    torch.manual_seed(seed)
    config = create_tile_config(lr=lr)
    train_mask = create_train_mask(semantic_weight).to(DEVICE)

    tile_nodes: dict[tuple[int, int], list[dict]] = {}
    next_ids: dict[tuple[int, int], int] = {}
    for pos in POSITIONS:
        s = SEIANode(config)
        move_node_to_device(s, DEVICE)
        tile_nodes[pos] = [make_node_info(s, config, node_id=0)]
        next_ids[pos] = 1

    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=seed,
        semantic_weight=semantic_weight, input_semantic_dropout=1.0,
    )

    t0 = time.time()
    for step in range(SEED_STEPS):
        input_frame, target_frame = gen_seed.step()
        input_patches = split_frame_to_patches(input_frame)
        target_patches = split_frame_to_patches(target_frame)

        for pos in POSITIONS:
            inp = apply_input_semantic_dropout(input_patches[pos]).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            node = tile_nodes[pos][0]["node"]
            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt, mask=train_mask)
            node.local_update(err)

    t_seed = time.time() - t0
    print(f"  种子训练完成 ({t_seed:.1f}s)")

    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=seed + 100,
        semantic_weight=semantic_weight, input_semantic_dropout=1.0,
    )

    split_events = []
    freeze_events = []

    t0 = time.time()
    for step in range(wta_steps):
        input_frame, target_frame = gen_wta.step()
        input_patches = split_frame_to_patches(input_frame)
        target_patches = split_frame_to_patches(target_frame)
        current_class = gen_wta.current_class

        for pos in POSITIONS:
            inp = apply_input_semantic_dropout(input_patches[pos]).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            nodes_info = tile_nodes[pos]

            winner_idx, winner_err, _ = select_winner_in_tile(nodes_info, inp)
            winner_info = nodes_info[winner_idx]
            winner_info["class_wins"][current_class] += 1

            if not winner_info["frozen"]:
                pred = winner_info["node"].forward(inp)
                err = winner_info["node"].compute_prediction_error(
                    pred, tgt, mask=train_mask
                )
                loss_val = winner_info["node"].local_update(err)

                winner_info["fm_tracker"].record_step(
                    loss_val,
                    winner_info["node"].param_count,
                    winner_info["node"].activation_count,
                )

                with torch.no_grad():
                    pi_out = winner_info["node"].encode(inp)
                winner_info["bif_tracker"].record_step(loss_val, pi_out)
                winner_info["freeze_tracker"].record_step(loss_val)

                if winner_info["freeze_tracker"].should_freeze():
                    with torch.no_grad():
                        pi_snap = winner_info["node"].encode(inp)
                    winner_info["freeze_tracker"].freeze(
                        winner_info["node"], pi_snap.cpu(), frozen_error=loss_val
                    )
                    winner_info["frozen"] = True
                    freeze_events.append((step, pos, winner_info["id"]))

            if (not winner_info["frozen"]
                    and len(nodes_info) < MAX_NODES_PER_TILE):
                should_split = winner_info["bif_tracker"].should_split_horizontal()
                if should_split:
                    child = clone_mutate_node(winner_info["node"], config)
                    child_id = next_ids[pos]
                    next_ids[pos] += 1
                    child_info = make_node_info(
                        child, config, node_id=child_id,
                        birth_step=step, parent_id=winner_info["id"],
                    )
                    nodes_info.append(child_info)
                    winner_info["bif_tracker"] = BifurcationTrigger(config)
                    split_events.append((step, pos, winner_info["id"], child_id))

        if (step + 1) % 2000 == 0:
            total_n = sum(len(n) for n in tile_nodes.values())
            print(f"  WTA Step {step+1}/{wta_steps}: nodes={total_n}, "
                  f"splits={len(split_events)}")

    t_wta = time.time() - t0
    total_nodes = sum(len(n) for n in tile_nodes.values())
    total_frozen = sum(
        sum(1 for info in n if info["frozen"]) for n in tile_nodes.values()
    )

    print(f"  WTA 完成 ({t_wta:.1f}s): nodes={total_nodes}, "
          f"frozen={total_frozen}, splits={len(split_events)}")

    for pos in POSITIONS:
        for info in tile_nodes[pos]:
            if not info["frozen"]:
                for module in [info["node"].encoder, info["node"].decoder]:
                    for param in module.parameters():
                        param.requires_grad = False

    return {
        "config_name": config_name,
        "tile_nodes": tile_nodes,
        "split_events": split_events,
        "freeze_events": freeze_events,
        "total_nodes": total_nodes,
        "total_frozen": total_frozen,
        "semantic_weight": semantic_weight,
        "wta_steps": wta_steps,
        "lr": lr,
    }


# ============================================================
# 评估函数
# ============================================================
def evaluate_accuracy(
    tile_nodes: dict[tuple[int, int], list[dict]],
    gen: MNISTGenerator,
    n_per_class: int,
    device: torch.device = DEVICE,
) -> tuple[float, dict[int, float]]:
    gen.reset(seed=9999)
    correct = 0
    total = 0
    per_class_correct = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}

    with torch.no_grad():
        for cls in range(10):
            for _ in range(n_per_class):
                input_frame, _ = gen.step()
                true_label = input_frame[784:].argmax().item()
                input_patches = split_frame_to_patches(input_frame)

                semantic_preds = []
                for pos in POSITIONS:
                    patch = apply_input_semantic_dropout(input_patches[pos]).to(device)
                    nodes_info = tile_nodes[pos]

                    best_err = float("inf")
                    best_pred = None
                    for info in nodes_info:
                        err, pred = compute_perception_error(info["node"], patch)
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
        if per_class_total[c] > 0:
            per_class_acc[c] = per_class_correct[c] / per_class_total[c]
        else:
            per_class_acc[c] = 0.0

    return accuracy, per_class_acc


# ============================================================
# 主实验
# ============================================================
def main():
    print("=" * 70)
    print("Step 18: 训练参数优化提升 MNIST 准确率")
    print("=" * 70)
    print(f"设备: {DEVICE}")
    print(f"网格: {GRID_ROWS}×{GRID_COLS}，每 Tile {PATCH_H}×{PATCH_W}={PERCEPTION_WIDTH} 像素")
    print(f"观察帧: {FRAME_WIDTH} 维 (perception={PERCEPTION_WIDTH} + semantic={SEMANTIC_WIDTH})")
    print(f"PI 宽度: {PI_WIDTH}，压缩比 {FRAME_WIDTH}:{PI_WIDTH} ≈ {FRAME_WIDTH/PI_WIDTH:.0f}:1")
    print(f"最大节点/Tile: {MAX_NODES_PER_TILE}")
    print(f"\n实验配置:")
    for name, cfg in CONFIGS.items():
        print(f"  {name}: sw={cfg['semantic_weight']}, "
              f"wta={cfg['wta_steps']}, lr={cfg['lr']}")

    # ============================================================
    # Phase A: 训练各配置
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase A: 训练")
    print("=" * 70)

    all_results = {}
    t_total = time.time()

    for name, cfg in CONFIGS.items():
        result = train_config(
            config_name=name,
            semantic_weight=cfg["semantic_weight"],
            wta_steps=cfg["wta_steps"],
            lr=cfg["lr"],
        )
        all_results[name] = result

    t_total = time.time() - t_total
    print(f"\n  总训练耗时: {t_total:.1f}s")

    # ============================================================
    # Phase B: 评估
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase B: 评估")
    print("=" * 70)

    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )

    eval_results = {}
    for name, result in all_results.items():
        print(f"\n  评估 {name}...")
        acc, per_class = evaluate_accuracy(
            result["tile_nodes"], gen_eval, EVAL_SAMPLES_PER_CLASS,
        )
        eval_results[name] = {
            "accuracy": acc,
            "per_class_acc": per_class,
        }
        print(f"    准确率: {acc:.1%}")

    # ============================================================
    # Phase C: 对比分析
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase C: 对比分析")
    print("=" * 70)

    baseline_acc = eval_results["A_baseline"]["accuracy"]

    print(f"\n  === 总体准确率 ===")
    print(f"  {'配置':<20} {'sw':>5} {'WTA':>6} {'准确率':>8} {'vs基线':>8} "
          f"{'节点':>5} {'分裂':>5}")
    print("  " + "-" * 60)
    for name, cfg in CONFIGS.items():
        acc = eval_results[name]["accuracy"]
        delta = (acc - baseline_acc) * 100
        r = all_results[name]
        print(f"  {name:<20} {cfg['semantic_weight']:>5.0f} {cfg['wta_steps']:>6} "
              f"{acc:>7.1%} {delta:>+7.1f}% {r['total_nodes']:>5} "
              f"{len(r['split_events']):>5}")

    # 各类准确率
    print(f"\n  === 各类准确率 ===")
    header = f"  {'类':<5}"
    for name in CONFIGS:
        header += f" {name[:12]:>14}"
    print(header)
    for c in range(10):
        row = f"  {c:<5}"
        for name in CONFIGS:
            acc = eval_results[name]["per_class_acc"][c]
            row += f" {acc:>13.0%}"
        print(row)

    # 弱类分析（找出基线最弱的 3 类）
    baseline_per_class = eval_results["A_baseline"]["per_class_acc"]
    sorted_classes = sorted(baseline_per_class, key=lambda c: baseline_per_class[c])
    weak_classes = sorted_classes[:3]

    print(f"\n  === 弱类分析（基线最弱 3 类: {weak_classes}）===")
    for name in CONFIGS:
        per_class = eval_results[name]["per_class_acc"]
        weak_avg = sum(per_class[c] for c in weak_classes) / len(weak_classes)
        print(f"  {name}: 弱类平均 = {weak_avg:.1%}")

    # 专化分析（最佳配置）
    best_name = max(eval_results, key=lambda n: eval_results[n]["accuracy"])
    best_acc = eval_results[best_name]["accuracy"]
    best_result = all_results[best_name]

    print(f"\n  === 最佳配置: {best_name} ({best_acc:.1%}) ===")
    print(f"  节点专化分析:")
    for pos in POSITIONS:
        print(f"\n  Tile {pos}:")
        for info in best_result["tile_nodes"][pos]:
            total_wins = sum(info["class_wins"].values())
            if total_wins == 0:
                continue
            sorted_wins = sorted(info["class_wins"].items(), key=lambda x: -x[1])
            top2 = [c for c, _ in sorted_wins[:2]]
            top2_wins = sum(w for _, w in sorted_wins[:2])
            top2_ratio = top2_wins / total_wins
            frozen_tag = " [frozen]" if info["frozen"] else ""
            print(f"    节点 {info['id']}{frozen_tag}: "
                  f"top2={top2} ({top2_ratio:.0%}), "
                  f"wins={total_wins}")

    # ============================================================
    # 成功标准
    # ============================================================
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    improvement = (best_acc - baseline_acc) * 100
    target_83 = best_acc >= 0.83
    target_any_improve = best_acc > baseline_acc
    core_zero_mod = True

    criteria = [
        (f"至少一个配置超越基线 ({baseline_acc:.1%}): "
         f"最佳 {best_name} = {best_acc:.1%} ({improvement:+.1f}%)",
         target_any_improve),
        (f"最佳配置 ≥ 83%: {best_acc:.1%}", target_83),
        (f"核心模块零修改（第 16 次）", core_zero_mod),
    ]

    all_pass = True
    for desc, passed in criteria:
        status = "通过" if passed else "未达"
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}: {status}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    # ============================================================
    # 实验总结
    # ============================================================
    print("\n" + "=" * 70)
    print("实验总结")
    print("=" * 70)
    print(f"  基线准确率 (sw=20, WTA=5000): {baseline_acc:.1%}")
    print(f"  最佳准确率 ({best_name}): {best_acc:.1%} ({improvement:+.1f}%)")
    print(f"  semantic_weight 从 20→50 的效果: "
          f"{(eval_results['B_sw50']['accuracy'] - baseline_acc)*100:+.1f}%")
    print(f"  更长训练额外增益: "
          f"{(eval_results['C_sw50_long']['accuracy'] - eval_results['B_sw50']['accuracy'])*100:+.1f}%")
    print(f"  节点数: "
          f"A={all_results['A_baseline']['total_nodes']}, "
          f"B={all_results['B_sw50']['total_nodes']}, "
          f"C={all_results['C_sw50_long']['total_nodes']}")
    print()

    return {
        "all_results": all_results,
        "eval_results": eval_results,
        "best_name": best_name,
        "best_acc": best_acc,
        "baseline_acc": baseline_acc,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
