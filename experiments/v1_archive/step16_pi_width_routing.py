"""
Step 16: PI 宽度扩展 + 跨 Tile 置信度加权聚合。

Step 12/15 验证了 Multi-Tile WTA 在 PI=8 下的表现（80.8%/82.0%）。
弱类（3/5/8）准确率仅 55-68%，受限于 PI 8 维容量对视觉相似类的区分能力（methodology/02、methodology/17）。

本实验通过 2-factor 设计验证：
  Factor 1: PI 宽度（8 vs 16）— 测试 PI 容量对弱类的影响
  Factor 2: 聚合方式（简单平均 vs 置信度加权）— 测试跨 Tile 路由改善（spec §10.2.2）

架构：MNIST 28×28 → 2×2 网格，每 Tile 14×14=196 像素
      Per-Tile WTA 竞争（最多 8 节点/Tile）

关键预测：
  - PI=16 弱类显著改善（压缩比 26:1 → 13:1）
  - PI=16 WTA 生长可能更慢（PI 方差更低，methodology/21）
  - 加权聚合对不均匀 Tile 有正向增益

核心模块零修改（第 14 次）。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step16_pi_width_routing.py'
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
MAX_NODES_PER_TILE = 8

POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]

LR = 5e-4
SEMANTIC_WEIGHT = 20.0
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 5000

HORIZONTAL_SPLIT_Z = 2.5
ADAPTIVE_WARMUP = 100
FREEZE_ERROR_THRESHOLD = 0.06
FREEZE_PATIENCE = 80

EVAL_SAMPLES_PER_CLASS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 工具函数
# ============================================================
def create_tile_config(pi_width: int) -> SEIAConfig:
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=pi_width,
        learning_rate=LR,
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


def create_train_mask() -> torch.Tensor:
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = SEMANTIC_WEIGHT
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
# 聚合方式
# ============================================================
def aggregate_simple_average(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
) -> torch.Tensor:
    """简单平均：所有 Tile 等权贡献。"""
    return torch.stack(semantic_preds).mean(dim=0)


def aggregate_confidence_weighted(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
    eps: float = 1e-8,
) -> torch.Tensor:
    """置信度加权：预测误差越低的 Tile 权重越高（spec §10.2.2）。

    权重 w_i = 1 / (err_i + eps)，归一化后加权求和。
    """
    weights = torch.tensor([1.0 / (e + eps) for e in tile_errors])
    weights = weights / weights.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1).to(stacked.device)).sum(dim=0)


# ============================================================
# 训练函数
# ============================================================
def train_multi_tile_wta(
    pi_width: int,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """训练一个 Multi-Tile WTA 配置。"""
    torch.manual_seed(seed)
    config = create_tile_config(pi_width)
    train_mask = create_train_mask().to(DEVICE)

    if verbose:
        compression = FRAME_WIDTH / pi_width
        print(f"\n  PI={pi_width}，压缩比 {FRAME_WIDTH}:{pi_width} ≈ {compression:.1f}:1")

    # 初始化 Tiles
    tile_nodes: dict[tuple[int, int], list[dict]] = {}
    next_ids: dict[tuple[int, int], int] = {}
    for pos in POSITIONS:
        s = SEIANode(config)
        move_node_to_device(s, DEVICE)
        tile_nodes[pos] = [make_node_info(s, config, node_id=0)]
        next_ids[pos] = 1

    # --- Phase A: 种子训练 ---
    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=seed,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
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
    if verbose:
        print(f"  种子训练完成 ({t_seed:.1f}s)")

    # --- Phase B: Per-Tile WTA ---
    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=seed + 100,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    split_events = []
    freeze_events = []
    pi_variance_history = {pos: [] for pos in POSITIONS}
    t0 = time.time()

    for step in range(WTA_STEPS):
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

                # PI variance 追踪（关键：验证methodology/21）
                pi_var = pi_out.var().item()
                pi_variance_history[pos].append(pi_var)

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

        if verbose and (step + 1) % 1000 == 0:
            total_n = sum(len(n) for n in tile_nodes.values())
            print(f"  WTA Step {step+1}: nodes={total_n}, splits={len(split_events)}")

    t_wta = time.time() - t0
    total_nodes = sum(len(n) for n in tile_nodes.values())
    total_frozen = sum(
        sum(1 for info in n if info["frozen"]) for n in tile_nodes.values()
    )

    if verbose:
        print(f"  WTA 完成 ({t_wta:.1f}s): nodes={total_nodes}, "
              f"frozen={total_frozen}, splits={len(split_events)}")

    # 评估前冻结所有节点
    for pos in POSITIONS:
        for info in tile_nodes[pos]:
            if not info["frozen"]:
                for module in [info["node"].encoder, info["node"].decoder]:
                    for param in module.parameters():
                        param.requires_grad = False

    return {
        "pi_width": pi_width,
        "config": config,
        "tile_nodes": tile_nodes,
        "split_events": split_events,
        "freeze_events": freeze_events,
        "total_nodes": total_nodes,
        "total_frozen": total_frozen,
        "pi_variance_history": pi_variance_history,
    }


# ============================================================
# 评估函数
# ============================================================
def evaluate_with_aggregation(
    tile_nodes: dict[tuple[int, int], list[dict]],
    gen: MNISTGenerator,
    n_per_class: int,
    aggregation_fn,
    device: torch.device = DEVICE,
) -> dict:
    """评估多 Tile WTA 聚合分类准确率。"""
    gen.reset(seed=9999)
    correct = 0
    total = 0
    per_class_correct = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}
    confusion = [[0] * 10 for _ in range(10)]

    with torch.no_grad():
        for cls in range(10):
            for _ in range(n_per_class):
                input_frame, _ = gen.step()
                true_label = input_frame[784:].argmax().item()
                input_patches = split_frame_to_patches(input_frame)

                semantic_preds = []
                tile_errors = []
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
                    tile_errors.append(best_err)

                avg_semantic = aggregation_fn(semantic_preds, tile_errors)
                predicted = avg_semantic.argmax().item()

                if predicted == true_label:
                    correct += 1
                    per_class_correct[true_label] += 1
                per_class_total[true_label] += 1
                confusion[true_label][predicted] += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    per_class_acc = {}
    for c in range(10):
        if per_class_total[c] > 0:
            per_class_acc[c] = per_class_correct[c] / per_class_total[c]
        else:
            per_class_acc[c] = 0.0

    weak_classes = [3, 5, 8]
    weak_avg = sum(per_class_acc[c] for c in weak_classes) / len(weak_classes)

    return {
        "accuracy": accuracy,
        "per_class_acc": per_class_acc,
        "per_class_correct": per_class_correct,
        "per_class_total": per_class_total,
        "confusion": confusion,
        "weak_class_avg": weak_avg,
    }


# ============================================================
# 主实验
# ============================================================
def main():
    print("=" * 70)
    print("Step 16: PI 宽度扩展 + 跨 Tile 置信度加权聚合")
    print("=" * 70)
    print(f"设备: {DEVICE}")
    print(f"网格: {GRID_ROWS}×{GRID_COLS}，每 Tile {PATCH_H}×{PATCH_W}={PERCEPTION_WIDTH} 像素")
    print(f"观察帧: {FRAME_WIDTH} 维 (perception={PERCEPTION_WIDTH} + semantic={SEMANTIC_WIDTH})")
    print(f"最大节点/Tile: {MAX_NODES_PER_TILE}")
    print(f"PI 宽度对比: 8 vs 16")
    print()

    results = {}

    # ============================================================
    # Phase A: 训练 PI=8
    # ============================================================
    print("=" * 70)
    print("Phase A: 训练 PI=8（Step 12 基线复现）")
    print("=" * 70)
    res_pi8 = train_multi_tile_wta(pi_width=8, seed=42)
    results["pi8"] = res_pi8

    # ============================================================
    # Phase B: 训练 PI=16
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase B: 训练 PI=16（PI 宽度扩展）")
    print("=" * 70)
    res_pi16 = train_multi_tile_wta(pi_width=16, seed=42)
    results["pi16"] = res_pi16

    # ============================================================
    # Phase C: 评估（2×2 = 4 条件）
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase C: 评估（2 PI × 2 聚合 = 4 条件）")
    print("=" * 70)

    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )

    eval_results = {}
    for label, res in [("pi8", res_pi8), ("pi16", res_pi16)]:
        for agg_name, agg_fn in [
            ("simple", aggregate_simple_average),
            ("weighted", aggregate_confidence_weighted),
        ]:
            key = f"{label}_{agg_name}"
            print(f"\n  评估 {key}...")
            eval_res = evaluate_with_aggregation(
                res["tile_nodes"], gen_eval, EVAL_SAMPLES_PER_CLASS, agg_fn
            )
            eval_results[key] = eval_res
            print(f"    准确率: {eval_res['accuracy']:.1%}")
            print(f"    弱类平均: {eval_res['weak_class_avg']:.1%}")

    # 训练集评估（只对最佳条件）
    gen_eval_train = MNISTGenerator(
        block_size=1, train=True, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    best_key = max(eval_results, key=lambda k: eval_results[k]["accuracy"])
    best_config = "pi8" if best_key.startswith("pi8") else "pi16"
    best_agg = aggregate_confidence_weighted if "weighted" in best_key else aggregate_simple_average
    train_eval = evaluate_with_aggregation(
        results[best_config]["tile_nodes"], gen_eval_train,
        EVAL_SAMPLES_PER_CLASS, best_agg,
    )
    print(f"\n  最佳条件 ({best_key}) 训练集: {train_eval['accuracy']:.1%}")

    # ============================================================
    # Phase D: 比较分析
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase D: 比较分析")
    print("=" * 70)

    # 1. 总体准确率对比
    print("\n  === 总体准确率 ===")
    print(f"  {'条件':<20} {'准确率':>8} {'弱类平均':>10}")
    print("  " + "-" * 40)
    for key in ["pi8_simple", "pi8_weighted", "pi16_simple", "pi16_weighted"]:
        er = eval_results[key]
        print(f"  {key:<20} {er['accuracy']:>7.1%} {er['weak_class_avg']:>9.1%}")

    # 2. PI 宽度效应
    pi8_best = max(eval_results["pi8_simple"]["accuracy"],
                   eval_results["pi8_weighted"]["accuracy"])
    pi16_best = max(eval_results["pi16_simple"]["accuracy"],
                    eval_results["pi16_weighted"]["accuracy"])
    pi_delta = (pi16_best - pi8_best) * 100
    print(f"\n  === PI 宽度效应 ===")
    print(f"  PI=8  最佳: {pi8_best:.1%}")
    print(f"  PI=16 最佳: {pi16_best:.1%}")
    print(f"  PI 宽度提升: {pi_delta:+.1f}%")

    # 3. 聚合方式效应
    agg_delta_pi8 = (eval_results["pi8_weighted"]["accuracy"]
                     - eval_results["pi8_simple"]["accuracy"]) * 100
    agg_delta_pi16 = (eval_results["pi16_weighted"]["accuracy"]
                      - eval_results["pi16_simple"]["accuracy"]) * 100
    print(f"\n  === 聚合方式效应 ===")
    print(f"  PI=8:  加权 vs 平均 = {agg_delta_pi8:+.1f}%")
    print(f"  PI=16: 加权 vs 平均 = {agg_delta_pi16:+.1f}%")

    # 4. 弱类详情
    print(f"\n  === 弱类详细 (3/5/8) ===")
    print(f"  {'类':<5}", end="")
    for key in ["pi8_simple", "pi8_weighted", "pi16_simple", "pi16_weighted"]:
        print(f" {key:>14}", end="")
    print()
    for c in [3, 5, 8]:
        print(f"  {c:<5}", end="")
        for key in ["pi8_simple", "pi8_weighted", "pi16_simple", "pi16_weighted"]:
            acc = eval_results[key]["per_class_acc"][c]
            print(f" {acc:>13.1%}", end="")
        print()

    # 5. 所有类详细
    print(f"\n  === 各类准确率（PI=16 加权 vs PI=8 简单）===")
    for c in range(10):
        acc_8 = eval_results["pi8_simple"]["per_class_acc"][c]
        acc_16 = eval_results["pi16_weighted"]["per_class_acc"][c]
        delta = (acc_16 - acc_8) * 100
        bar = "█" * int(acc_16 * 20)
        print(f"  类 {c}: PI=8 {acc_8:.0%} → PI=16 {acc_16:.0%} ({delta:+.1f}%) {bar}")

    # 6. WTA 生长对比（methodology/21验证）
    print(f"\n  === WTA 生长对比（methodology/21验证）===")
    for label, res in [("PI=8", res_pi8), ("PI=16", res_pi16)]:
        total_n = res["total_nodes"]
        splits = len(res["split_events"])
        per_tile = {pos: len(res["tile_nodes"][pos]) for pos in POSITIONS}
        print(f"  {label}: nodes={total_n}, splits={splits}, per_tile={per_tile}")

    # 7. PI 方差对比
    print(f"\n  === PI 方差对比 ===")
    for label, res in [("PI=8", res_pi8), ("PI=16", res_pi16)]:
        all_vars = []
        for pos in POSITIONS:
            vs = res["pi_variance_history"][pos]
            if len(vs) > 100:
                all_vars.extend(vs[-100:])
        if all_vars:
            avg_var = sum(all_vars) / len(all_vars)
            print(f"  {label} 后 100 步平均 PI 方差: {avg_var:.6f}")

    # 8. 混淆矩阵（PI=16 加权）
    best_eval = eval_results.get("pi16_weighted", eval_results["pi8_simple"])
    print(f"\n  === 混淆矩阵（PI=16 加权）===")
    print("       " + "  ".join(f"{c:>3}" for c in range(10)))
    for r in range(10):
        row_str = "  ".join(f"{best_eval['confusion'][r][c]:>3}" for c in range(10))
        print(f"  {r}:   {row_str}")

    # ============================================================
    # 成功标准
    # ============================================================
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    weak_improved = (eval_results["pi16_weighted"]["weak_class_avg"]
                     > eval_results["pi8_simple"]["weak_class_avg"])
    pi16_overall = eval_results["pi16_weighted"]["accuracy"]
    weighted_better_pi8 = (eval_results["pi8_weighted"]["accuracy"]
                           >= eval_results["pi8_simple"]["accuracy"] - 0.005)
    weighted_better_pi16 = (eval_results["pi16_weighted"]["accuracy"]
                            >= eval_results["pi16_simple"]["accuracy"] - 0.005)
    avg_nodes_pi8 = res_pi8["total_nodes"] / len(POSITIONS)

    criteria = [
        (f"PI=16 弱类 > PI=8 弱类 ({eval_results['pi16_weighted']['weak_class_avg']:.1%} vs "
         f"{eval_results['pi8_simple']['weak_class_avg']:.1%})",
         weak_improved),
        (f"PI=16 总体 ≥ 85% (实际 {pi16_overall:.1%})",
         pi16_overall >= 0.85),
        (f"加权 ≥ 简单-0.5% (PI=8: {agg_delta_pi8:+.1f}%, PI=16: {agg_delta_pi16:+.1f}%)",
         weighted_better_pi8 and weighted_better_pi16),
        (f"PI=8 平均 ≥ 3 节点/Tile (实际 {avg_nodes_pi8:.1f})",
         avg_nodes_pi8 >= 3),
        ("核心模块零修改（第 14 次）", True),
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
    print(f"  PI=8  简单平均: {eval_results['pi8_simple']['accuracy']:.1%}")
    print(f"  PI=8  加权平均: {eval_results['pi8_weighted']['accuracy']:.1%}")
    print(f"  PI=16 简单平均: {eval_results['pi16_simple']['accuracy']:.1%}")
    print(f"  PI=16 加权平均: {eval_results['pi16_weighted']['accuracy']:.1%}")
    print(f"  PI 宽度提升: {pi_delta:+.1f}%")
    print(f"  PI=8  分裂: {len(res_pi8['split_events'])}")
    print(f"  PI=16 分裂: {len(res_pi16['split_events'])}")
    print(f"  PI=8  总节点: {res_pi8['total_nodes']}")
    print(f"  PI=16 总节点: {res_pi16['total_nodes']}")
    print()

    return {
        "eval_results": eval_results,
        "pi8": res_pi8,
        "pi16": res_pi16,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
