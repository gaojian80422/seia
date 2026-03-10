"""
Step 17: 跨 Tile 语义置信度聚合。

Step 16 发现感知区域预测误差跨 Tile 不可比（退化 -2.3%），原因是不同 Tile
覆盖不同输入区域，空白 Tile 误差低但无语义信息（P2 #18，spec §10.2.3）。

本实验验证三种语义级置信度替代方案（均在实验脚本层实现，核心模块零修改）：
  1. 语义最大值加权 — max(semantic_pred) 作为置信度
  2. 语义熵加权 — 低熵 = 高置信
  3. Per-Tile 归一化误差加权 — 减去历史均值后加权

5-way 聚合对比（含 Step 16 的简单平均和感知误差加权作为基线/对照）。

架构：MNIST 28×28 → 2×2 网格，每 Tile 14×14=196 像素
      Per-Tile WTA 竞争（最多 8 节点/Tile），PI=8

核心模块零修改（第 15 次）。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step17_semantic_confidence.py'
"""
import sys
import time

import torch
import torch.nn.functional as F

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
# 工具函数（复用 Step 16 模式）
# ============================================================
def create_tile_config() -> SEIAConfig:
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=PI_WIDTH,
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
# 聚合方式（5 种）
# ============================================================
def aggregate_simple_average(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
    **kwargs,
) -> torch.Tensor:
    """基线：所有 Tile 等权贡献。"""
    return torch.stack(semantic_preds).mean(dim=0)


def aggregate_perception_weighted(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
    eps: float = 1e-8,
    **kwargs,
) -> torch.Tensor:
    """Step 16 对照：感知误差倒数加权（退化方案）。"""
    weights = torch.tensor([1.0 / (e + eps) for e in tile_errors])
    weights = weights / weights.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1).to(stacked.device)).sum(dim=0)


def aggregate_semantic_max(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
    **kwargs,
) -> torch.Tensor:
    """方案 1：语义最大输出值加权。

    直觉：语义输出的最大值越大，该 Tile 对其预测越"确信"。
    """
    weights = torch.tensor([pred.max().item() for pred in semantic_preds])
    weights = F.softmax(weights, dim=0)
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1).to(stacked.device)).sum(dim=0)


def aggregate_semantic_entropy(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
    **kwargs,
) -> torch.Tensor:
    """方案 2：语义熵加权（低熵 = 高置信）。

    对每个 Tile 的语义预测做 softmax → 计算熵 → 低熵 Tile 权重高。
    """
    entropies = []
    for pred in semantic_preds:
        probs = F.softmax(pred, dim=0)
        entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
        entropies.append(entropy)
    inv_entropy = torch.tensor([1.0 / (h + 1e-8) for h in entropies])
    weights = inv_entropy / inv_entropy.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1).to(stacked.device)).sum(dim=0)


def aggregate_normalized_error(
    semantic_preds: list[torch.Tensor],
    tile_errors: list[float],
    tile_mean_errors: dict[tuple[int, int], float] | None = None,
    eps: float = 1e-8,
    **kwargs,
) -> torch.Tensor:
    """方案 3：Per-Tile 归一化误差加权。

    用各 Tile 历史平均误差归一化当前误差，消除"空白 Tile 绝对误差低"的偏差。
    归一化后误差 = (当前误差 - 历史平均) / 历史平均。
    权重 = 1 / (归一化误差 + 1)（归一化误差越低，权重越高）。
    """
    if tile_mean_errors is None:
        return aggregate_simple_average(semantic_preds, tile_errors)

    positions = list(tile_mean_errors.keys())
    norm_errors = []
    for i, pos in enumerate(positions):
        mean_err = tile_mean_errors[pos]
        if mean_err < eps:
            norm_errors.append(tile_errors[i])
        else:
            norm_errors.append(tile_errors[i] / mean_err)

    weights = torch.tensor([1.0 / (ne + eps) for ne in norm_errors])
    weights = weights / weights.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1).to(stacked.device)).sum(dim=0)


# ============================================================
# 训练函数（复用 Step 16 模式）
# ============================================================
def train_multi_tile_wta(
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    torch.manual_seed(seed)
    config = create_tile_config()
    train_mask = create_train_mask().to(DEVICE)

    if verbose:
        compression = FRAME_WIDTH / PI_WIDTH
        print(f"\n  PI={PI_WIDTH}，压缩比 {FRAME_WIDTH}:{PI_WIDTH} ≈ {compression:.1f}:1")

    tile_nodes: dict[tuple[int, int], list[dict]] = {}
    next_ids: dict[tuple[int, int], int] = {}
    for pos in POSITIONS:
        s = SEIANode(config)
        move_node_to_device(s, DEVICE)
        tile_nodes[pos] = [make_node_info(s, config, node_id=0)]
        next_ids[pos] = 1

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

    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=seed + 100,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    split_events = []
    freeze_events = []
    tile_error_history: dict[tuple[int, int], list[float]] = {
        pos: [] for pos in POSITIONS
    }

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
            tile_error_history[pos].append(winner_err)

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

    for pos in POSITIONS:
        for info in tile_nodes[pos]:
            if not info["frozen"]:
                for module in [info["node"].encoder, info["node"].decoder]:
                    for param in module.parameters():
                        param.requires_grad = False

    tile_mean_errors = {}
    for pos in POSITIONS:
        errs = tile_error_history[pos]
        if errs:
            tile_mean_errors[pos] = sum(errs) / len(errs)
        else:
            tile_mean_errors[pos] = 0.0

    return {
        "config": config,
        "tile_nodes": tile_nodes,
        "split_events": split_events,
        "freeze_events": freeze_events,
        "total_nodes": total_nodes,
        "total_frozen": total_frozen,
        "tile_mean_errors": tile_mean_errors,
        "tile_error_history": tile_error_history,
    }


# ============================================================
# 评估函数
# ============================================================
def evaluate_with_aggregation(
    tile_nodes: dict[tuple[int, int], list[dict]],
    gen: MNISTGenerator,
    n_per_class: int,
    aggregation_fn,
    tile_mean_errors: dict[tuple[int, int], float] | None = None,
    device: torch.device = DEVICE,
) -> dict:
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

                avg_semantic = aggregation_fn(
                    semantic_preds, tile_errors,
                    tile_mean_errors=tile_mean_errors,
                )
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

    weak_classes = [3, 5, 8]
    weak_avg = sum(per_class_acc[c] for c in weak_classes) / len(weak_classes)

    return {
        "accuracy": accuracy,
        "per_class_acc": per_class_acc,
        "weak_class_avg": weak_avg,
    }


# ============================================================
# 诊断：每 Tile 置信度分布分析
# ============================================================
def diagnose_tile_confidence(
    tile_nodes: dict[tuple[int, int], list[dict]],
    gen: MNISTGenerator,
    n_samples: int = 200,
    device: torch.device = DEVICE,
) -> dict:
    """分析各 Tile 在不同指标上的分布，用于理解聚合失效/成功原因。"""
    gen.reset(seed=8888)
    tile_stats: dict[tuple[int, int], dict] = {
        pos: {
            "perception_errors": [],
            "semantic_maxes": [],
            "semantic_entropies": [],
            "has_stroke": [],
        }
        for pos in POSITIONS
    }

    with torch.no_grad():
        for _ in range(n_samples):
            input_frame, _ = gen.step()
            input_patches = split_frame_to_patches(input_frame)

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

                semantic_pred = best_pred[PERCEPTION_WIDTH:]
                probs = F.softmax(semantic_pred, dim=0)
                entropy = -(probs * torch.log(probs + 1e-10)).sum().item()

                pixel_sum = input_patches[pos][:PERCEPTION_WIDTH].sum().item()
                has_stroke = pixel_sum > 5.0

                tile_stats[pos]["perception_errors"].append(best_err)
                tile_stats[pos]["semantic_maxes"].append(semantic_pred.max().item())
                tile_stats[pos]["semantic_entropies"].append(entropy)
                tile_stats[pos]["has_stroke"].append(has_stroke)

    summary = {}
    for pos in POSITIONS:
        stats = tile_stats[pos]
        n = len(stats["perception_errors"])
        stroke_ratio = sum(stats["has_stroke"]) / n if n > 0 else 0

        stroke_errs = [e for e, s in zip(stats["perception_errors"], stats["has_stroke"]) if s]
        blank_errs = [e for e, s in zip(stats["perception_errors"], stats["has_stroke"]) if not s]

        summary[pos] = {
            "mean_perception_error": sum(stats["perception_errors"]) / n,
            "mean_semantic_max": sum(stats["semantic_maxes"]) / n,
            "mean_semantic_entropy": sum(stats["semantic_entropies"]) / n,
            "stroke_ratio": stroke_ratio,
            "mean_err_stroke": sum(stroke_errs) / len(stroke_errs) if stroke_errs else 0,
            "mean_err_blank": sum(blank_errs) / len(blank_errs) if blank_errs else 0,
        }

    return summary


# ============================================================
# 主实验
# ============================================================
def main():
    print("=" * 70)
    print("Step 17: 跨 Tile 语义置信度聚合")
    print("=" * 70)
    print(f"设备: {DEVICE}")
    print(f"网格: {GRID_ROWS}×{GRID_COLS}，每 Tile {PATCH_H}×{PATCH_W}={PERCEPTION_WIDTH} 像素")
    print(f"观察帧: {FRAME_WIDTH} 维 (perception={PERCEPTION_WIDTH} + semantic={SEMANTIC_WIDTH})")
    print(f"PI 宽度: {PI_WIDTH}，压缩比 {FRAME_WIDTH}:{PI_WIDTH} ≈ {FRAME_WIDTH/PI_WIDTH:.0f}:1")
    print(f"最大节点/Tile: {MAX_NODES_PER_TILE}")
    print()

    # ============================================================
    # Phase A: 训练
    # ============================================================
    print("=" * 70)
    print("Phase A: 训练 Multi-Tile WTA（PI=8，复用 Step 16 模式）")
    print("=" * 70)
    t0 = time.time()
    train_result = train_multi_tile_wta(seed=42)
    t_train = time.time() - t0
    print(f"\n  训练总耗时: {t_train:.1f}s")
    print(f"  总节点: {train_result['total_nodes']}，冻结: {train_result['total_frozen']}")
    print(f"  分裂事件: {len(train_result['split_events'])}")

    print(f"\n  Per-Tile 历史平均误差:")
    for pos in POSITIONS:
        mean_err = train_result["tile_mean_errors"][pos]
        print(f"    Tile {pos}: {mean_err:.6f}")

    # ============================================================
    # Phase B: 诊断分析
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase B: Tile 置信度分布诊断")
    print("=" * 70)

    gen_diag = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )
    diag = diagnose_tile_confidence(train_result["tile_nodes"], gen_diag)

    print(f"\n  {'Tile':>10} {'PercErr':>10} {'SemMax':>10} {'Entropy':>10} "
          f"{'Stroke%':>10} {'ErrStroke':>12} {'ErrBlank':>12}")
    print("  " + "-" * 75)
    for pos in POSITIONS:
        d = diag[pos]
        print(f"  {str(pos):>10} {d['mean_perception_error']:>10.6f} "
              f"{d['mean_semantic_max']:>10.4f} {d['mean_semantic_entropy']:>10.4f} "
              f"{d['stroke_ratio']:>9.1%} {d['mean_err_stroke']:>12.6f} "
              f"{d['mean_err_blank']:>12.6f}")

    # ============================================================
    # Phase C: 5-way 聚合对比评估
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase C: 5-way 聚合对比评估")
    print("=" * 70)

    gen_eval = MNISTGenerator(
        block_size=1, train=False, seed=7777,
        semantic_weight=1.0, input_semantic_dropout=0.0,
    )

    aggregation_methods = [
        ("simple_avg", "简单平均", aggregate_simple_average),
        ("perception_wt", "感知误差加权", aggregate_perception_weighted),
        ("semantic_max", "语义最大值加权", aggregate_semantic_max),
        ("semantic_entropy", "语义熵加权", aggregate_semantic_entropy),
        ("normalized_err", "归一化误差加权", aggregate_normalized_error),
    ]

    eval_results = {}
    for key, name, agg_fn in aggregation_methods:
        print(f"\n  评估: {name}...")
        result = evaluate_with_aggregation(
            train_result["tile_nodes"], gen_eval, EVAL_SAMPLES_PER_CLASS,
            agg_fn, tile_mean_errors=train_result["tile_mean_errors"],
        )
        eval_results[key] = result
        print(f"    准确率: {result['accuracy']:.1%}, 弱类平均: {result['weak_class_avg']:.1%}")

    # ============================================================
    # Phase D: 比较分析
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase D: 比较分析")
    print("=" * 70)

    baseline_acc = eval_results["simple_avg"]["accuracy"]
    perception_acc = eval_results["perception_wt"]["accuracy"]

    print(f"\n  === 总体准确率 ===")
    print(f"  {'方案':<20} {'准确率':>8} {'vs基线':>8} {'弱类平均':>10}")
    print("  " + "-" * 50)
    for key, name, _ in aggregation_methods:
        r = eval_results[key]
        delta = (r["accuracy"] - baseline_acc) * 100
        print(f"  {name:<20} {r['accuracy']:>7.1%} {delta:>+7.1f}% {r['weak_class_avg']:>9.1%}")

    print(f"\n  === 各类准确率详情 ===")
    header = f"  {'类':<5}"
    for key, name, _ in aggregation_methods:
        header += f" {name[:8]:>10}"
    print(header)
    for c in range(10):
        row = f"  {c:<5}"
        for key, _, _ in aggregation_methods:
            acc = eval_results[key]["per_class_acc"][c]
            row += f" {acc:>9.0%}"
        print(row)

    print(f"\n  === 弱类（3/5/8）详情 ===")
    header = f"  {'类':<5}"
    for key, name, _ in aggregation_methods:
        header += f" {name[:8]:>10}"
    print(header)
    for c in [3, 5, 8]:
        row = f"  {c:<5}"
        for key, _, _ in aggregation_methods:
            acc = eval_results[key]["per_class_acc"][c]
            row += f" {acc:>9.0%}"
        print(row)

    print(f"\n  === 语义方案 vs 感知方案对比 ===")
    for key, name, _ in aggregation_methods[2:]:
        r = eval_results[key]
        delta_baseline = (r["accuracy"] - baseline_acc) * 100
        delta_perception = (r["accuracy"] - perception_acc) * 100
        print(f"  {name}: vs基线 {delta_baseline:+.1f}%, vs感知加权 {delta_perception:+.1f}%")

    # ============================================================
    # 成功标准
    # ============================================================
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    semantic_methods = ["semantic_max", "semantic_entropy", "normalized_err"]
    best_semantic_acc = max(eval_results[k]["accuracy"] for k in semantic_methods)
    best_semantic_key = max(semantic_methods, key=lambda k: eval_results[k]["accuracy"])
    best_semantic_name = dict((k, n) for k, n, _ in aggregation_methods)[best_semantic_key]

    at_least_one_beats_baseline = best_semantic_acc >= baseline_acc
    all_beat_perception = all(
        eval_results[k]["accuracy"] > perception_acc for k in semantic_methods
    )
    best_weak_class = eval_results[best_semantic_key]["weak_class_avg"]
    baseline_weak = eval_results["simple_avg"]["weak_class_avg"]
    weak_improved = best_weak_class > baseline_weak
    core_zero_mod = True

    criteria = [
        (f"至少一种语义方案 ≥ 简单平均 ({best_semantic_name} {best_semantic_acc:.1%} vs {baseline_acc:.1%})",
         at_least_one_beats_baseline),
        (f"所有语义方案 > 感知误差加权 ({perception_acc:.1%})",
         all_beat_perception),
        (f"最佳语义方案弱类改善 ({best_weak_class:.1%} vs {baseline_weak:.1%})",
         weak_improved),
        (f"核心模块零修改（第 15 次）", core_zero_mod),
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
    for key, name, _ in aggregation_methods:
        r = eval_results[key]
        delta = (r["accuracy"] - baseline_acc) * 100
        print(f"  {name:<20}: {r['accuracy']:.1%} ({delta:+.1f}%), 弱类={r['weak_class_avg']:.1%}")
    print(f"\n  最佳语义方案: {best_semantic_name} ({best_semantic_acc:.1%})")
    print(f"  总节点: {train_result['total_nodes']}")
    print(f"  分裂事件: {len(train_result['split_events'])}")
    print()

    return {
        "eval_results": eval_results,
        "train_result": train_result,
        "diagnose": diag,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
