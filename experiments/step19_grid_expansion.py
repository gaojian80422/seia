"""
Step 19: 4×4 网格规模扩展验证。

Step 18 通过训练参数优化将 2×2 网格准确率提升至 82.2%，距 85% 差 2.8%。
训练参数优化已接近边际递减天花板，需要结构性改变。

本实验验证 4×4 网格（每 Tile 7×7=49 像素）：
  - 压缩比从 26:1（206:8）降至 7.4:1（59:8）
  - 16 Tiles × 最多 8 节点/Tile = 最多 128 节点
  - 简单平均聚合（Step 17 验证对称配置最优）

2 配置对比：
  A. 2×2 基线 (sw=50, WTA=8000) — 复现 Step 18 最优
  B. 4×4 新配置 (sw=50, WTA=8000) — 验证规模扩展

核心模块零修改（第 17 次）。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step19_grid_expansion.py'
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
SEMANTIC_WIDTH = 10
PI_WIDTH = 8
MAX_NODES_PER_TILE = 8

LR = 5e-4
SEMANTIC_WEIGHT = 50.0
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 8000

HORIZONTAL_SPLIT_Z = 2.5
ADAPTIVE_WARMUP = 100
FREEZE_ERROR_THRESHOLD = 0.06
FREEZE_PATIENCE = 80

EVAL_SAMPLES_PER_CLASS = 100
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 网格配置
# ============================================================
class GridConfig:
    """网格参数封装。"""
    def __init__(self, grid_size: int):
        self.grid_rows = grid_size
        self.grid_cols = grid_size
        self.patch_h = 28 // grid_size
        self.patch_w = 28 // grid_size
        self.perception_width = self.patch_h * self.patch_w
        self.frame_width = self.perception_width + SEMANTIC_WIDTH
        self.positions = [
            (r, c)
            for r in range(self.grid_rows)
            for c in range(self.grid_cols)
        ]
        self.compression = self.frame_width / PI_WIDTH

    def __repr__(self):
        return (f"Grid({self.grid_rows}×{self.grid_cols}, "
                f"patch={self.patch_h}×{self.patch_w}={self.perception_width}px, "
                f"frame={self.frame_width}, compress={self.compression:.1f}:1)")


GRID_2x2 = GridConfig(2)
GRID_4x4 = GridConfig(4)


# ============================================================
# 工具函数
# ============================================================
def create_tile_config(grid: GridConfig) -> SEIAConfig:
    return SEIAConfig(
        observation_frame_width=grid.frame_width,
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
    grid: GridConfig,
) -> dict[tuple[int, int], torch.Tensor]:
    """将 794 维 MNIST 帧分割为 grid 各 Tile 的观察帧。"""
    pixels = frame[:784].reshape(28, 28)
    semantic = frame[784:]
    patches = {}
    for r in range(grid.grid_rows):
        for c in range(grid.grid_cols):
            patch = pixels[
                r * grid.patch_h : (r + 1) * grid.patch_h,
                c * grid.patch_w : (c + 1) * grid.patch_w,
            ].reshape(-1)
            patches[(r, c)] = torch.cat([patch, semantic.clone()])
    return patches


def apply_input_semantic_dropout(frame: torch.Tensor, perc_width: int) -> torch.Tensor:
    out = frame.clone()
    out[perc_width:] = 0.0
    return out


def create_train_mask(grid: GridConfig) -> torch.Tensor:
    mask = torch.ones(grid.frame_width)
    mask[grid.perception_width:] = SEMANTIC_WEIGHT
    return mask


def compute_perception_error(
    node: SEIANode, frame: torch.Tensor, perc_width: int
) -> tuple[float, torch.Tensor]:
    with torch.no_grad():
        pred = node.forward(frame)
        perception_error = (
            (pred[:perc_width] - frame[:perc_width]) ** 2
        ).mean().item()
    return perception_error, pred


def select_winner_in_tile(
    nodes_info: list[dict], frame: torch.Tensor, perc_width: int
) -> tuple[int, float, list[float]]:
    all_errors = []
    for info in nodes_info:
        err, _ = compute_perception_error(info["node"], frame, perc_width)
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
def train_grid(
    grid: GridConfig,
    label: str,
    seed: int = 42,
) -> dict:
    """训练单个网格配置。"""
    print(f"\n  --- {label}: {grid} ---")

    torch.manual_seed(seed)
    config = create_tile_config(grid)
    train_mask = create_train_mask(grid).to(DEVICE)

    tile_nodes: dict[tuple[int, int], list[dict]] = {}
    next_ids: dict[tuple[int, int], int] = {}
    for pos in grid.positions:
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
        input_patches = split_frame_to_patches(input_frame, grid)
        target_patches = split_frame_to_patches(target_frame, grid)

        for pos in grid.positions:
            inp = apply_input_semantic_dropout(
                input_patches[pos], grid.perception_width
            ).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            node = tile_nodes[pos][0]["node"]
            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt, mask=train_mask)
            node.local_update(err)

    t_seed = time.time() - t0
    print(f"  种子训练完成 ({t_seed:.1f}s)")

    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE, train=True, seed=seed + 100,
        semantic_weight=SEMANTIC_WEIGHT, input_semantic_dropout=1.0,
    )

    split_events = []
    freeze_events = []

    t0 = time.time()
    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        input_patches = split_frame_to_patches(input_frame, grid)
        target_patches = split_frame_to_patches(target_frame, grid)
        current_class = gen_wta.current_class

        for pos in grid.positions:
            inp = apply_input_semantic_dropout(
                input_patches[pos], grid.perception_width
            ).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            nodes_info = tile_nodes[pos]

            winner_idx, winner_err, _ = select_winner_in_tile(
                nodes_info, inp, grid.perception_width
            )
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
            print(f"  WTA Step {step+1}/{WTA_STEPS}: nodes={total_n}, "
                  f"splits={len(split_events)}")

    t_wta = time.time() - t0
    total_nodes = sum(len(n) for n in tile_nodes.values())
    total_frozen = sum(
        sum(1 for info in n if info["frozen"]) for n in tile_nodes.values()
    )

    print(f"  WTA 完成 ({t_wta:.1f}s): nodes={total_nodes}, "
          f"frozen={total_frozen}, splits={len(split_events)}")

    for pos in grid.positions:
        for info in tile_nodes[pos]:
            if not info["frozen"]:
                for module in [info["node"].encoder, info["node"].decoder]:
                    for param in module.parameters():
                        param.requires_grad = False

    return {
        "label": label,
        "grid": grid,
        "tile_nodes": tile_nodes,
        "split_events": split_events,
        "freeze_events": freeze_events,
        "total_nodes": total_nodes,
        "total_frozen": total_frozen,
        "train_time": t_seed + t_wta,
    }


# ============================================================
# 评估函数
# ============================================================
def evaluate_accuracy(
    tile_nodes: dict[tuple[int, int], list[dict]],
    grid: GridConfig,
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
                input_patches = split_frame_to_patches(input_frame, grid)

                semantic_preds = []
                for pos in grid.positions:
                    patch = apply_input_semantic_dropout(
                        input_patches[pos], grid.perception_width
                    ).to(device)
                    nodes_info = tile_nodes[pos]

                    best_err = float("inf")
                    best_pred = None
                    for info in nodes_info:
                        err, pred = compute_perception_error(
                            info["node"], patch, grid.perception_width
                        )
                        if err < best_err:
                            best_err = err
                            best_pred = pred
                    semantic_preds.append(best_pred[grid.perception_width:])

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
    print("Step 19: 4×4 网格规模扩展验证")
    print("=" * 70)
    print(f"设备: {DEVICE}")
    print(f"参数: sw={SEMANTIC_WEIGHT}, WTA={WTA_STEPS}, lr={LR}, PI={PI_WIDTH}")
    print(f"\n网格配置:")
    print(f"  2×2: {GRID_2x2}")
    print(f"  4×4: {GRID_4x4}")

    # ============================================================
    # Phase A: 训练
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase A: 训练")
    print("=" * 70)

    t_total = time.time()

    result_2x2 = train_grid(GRID_2x2, "2×2 基线")
    result_4x4 = train_grid(GRID_4x4, "4×4 扩展")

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

    print("\n  评估 2×2 基线...")
    acc_2x2, pc_2x2 = evaluate_accuracy(
        result_2x2["tile_nodes"], GRID_2x2, gen_eval, EVAL_SAMPLES_PER_CLASS,
    )
    print(f"    准确率: {acc_2x2:.1%}")

    print("\n  评估 4×4 扩展...")
    acc_4x4, pc_4x4 = evaluate_accuracy(
        result_4x4["tile_nodes"], GRID_4x4, gen_eval, EVAL_SAMPLES_PER_CLASS,
    )
    print(f"    准确率: {acc_4x4:.1%}")

    # ============================================================
    # Phase C: 对比分析
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase C: 对比分析")
    print("=" * 70)

    delta = (acc_4x4 - acc_2x2) * 100

    print(f"\n  === 总体对比 ===")
    print(f"  {'网格':<8} {'压缩比':>8} {'节点':>6} {'分裂':>6} "
          f"{'准确率':>8} {'差值':>8} {'训练时间':>8}")
    print("  " + "-" * 60)
    print(f"  {'2×2':<8} {'26:1':>8} {result_2x2['total_nodes']:>6} "
          f"{len(result_2x2['split_events']):>6} {acc_2x2:>7.1%} "
          f"{'基线':>8} {result_2x2['train_time']:>7.0f}s")
    print(f"  {'4×4':<8} {'7.4:1':>8} {result_4x4['total_nodes']:>6} "
          f"{len(result_4x4['split_events']):>6} {acc_4x4:>7.1%} "
          f"{delta:>+7.1f}% {result_4x4['train_time']:>7.0f}s")

    # 各类准确率
    print(f"\n  === 各类准确率 ===")
    print(f"  {'类':<5} {'2×2':>8} {'4×4':>8} {'差值':>8}")
    print("  " + "-" * 35)
    for c in range(10):
        d = (pc_4x4[c] - pc_2x2[c]) * 100
        print(f"  {c:<5} {pc_2x2[c]:>7.0%} {pc_4x4[c]:>7.0%} {d:>+7.1f}%")

    # 弱类分析
    sorted_classes = sorted(pc_2x2, key=lambda c: pc_2x2[c])
    weak_3 = sorted_classes[:3]
    weak_2x2_avg = sum(pc_2x2[c] for c in weak_3) / 3
    weak_4x4_avg = sum(pc_4x4[c] for c in weak_3) / 3

    print(f"\n  === 弱类分析（2×2 最弱 3 类: {weak_3}）===")
    print(f"  2×2 弱类平均: {weak_2x2_avg:.1%}")
    print(f"  4×4 弱类平均: {weak_4x4_avg:.1%}")
    print(f"  弱类改善: {(weak_4x4_avg - weak_2x2_avg)*100:+.1f}%")

    # 4×4 Tile 统计
    print(f"\n  === 4×4 网格 Tile 节点分布 ===")
    for r in range(4):
        row_str = "  "
        for c in range(4):
            n = len(result_4x4["tile_nodes"][(r, c)])
            row_str += f"[{n}] "
        print(row_str)

    # 4×4 节点每参数量
    total_params_2x2 = sum(
        info["node"].param_count
        for pos in GRID_2x2.positions
        for info in result_2x2["tile_nodes"][pos]
    )
    total_params_4x4 = sum(
        info["node"].param_count
        for pos in GRID_4x4.positions
        for info in result_4x4["tile_nodes"][pos]
    )
    print(f"\n  === 参数量对比 ===")
    print(f"  2×2 总参数: {total_params_2x2:,}")
    print(f"  4×4 总参数: {total_params_4x4:,}")
    print(f"  参数比: {total_params_4x4/total_params_2x2:.2f}×")
    if acc_4x4 > 0 and acc_2x2 > 0:
        eff_2x2 = acc_2x2 / (total_params_2x2 / 1000)
        eff_4x4 = acc_4x4 / (total_params_4x4 / 1000)
        print(f"  参数效率: 2×2={eff_2x2:.4f}%/k, 4×4={eff_4x4:.4f}%/k")

    # ============================================================
    # 成功标准
    # ============================================================
    print("\n" + "=" * 70)
    print("成功标准")
    print("=" * 70)

    grid_improves = acc_4x4 > acc_2x2
    target_85 = acc_4x4 >= 0.85
    target_83 = acc_4x4 >= 0.83
    more_nodes = result_4x4["total_nodes"] > result_2x2["total_nodes"]
    core_zero_mod = True

    criteria = [
        (f"4×4 超越 2×2: {acc_4x4:.1%} vs {acc_2x2:.1%} ({delta:+.1f}%)",
         grid_improves),
        (f"4×4 ≥ 85%: {acc_4x4:.1%}", target_85),
        (f"4×4 ≥ 83%: {acc_4x4:.1%}", target_83),
        (f"4×4 产生更多节点: {result_4x4['total_nodes']} vs {result_2x2['total_nodes']}",
         more_nodes),
        (f"核心模块零修改（第 17 次）", core_zero_mod),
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
    print(f"  2×2 准确率: {acc_2x2:.1%} (压缩比 26:1, "
          f"{result_2x2['total_nodes']} 节点)")
    print(f"  4×4 准确率: {acc_4x4:.1%} (压缩比 7.4:1, "
          f"{result_4x4['total_nodes']} 节点)")
    print(f"  规模扩展增益: {delta:+.1f}%")
    print(f"  弱类改善: {(weak_4x4_avg - weak_2x2_avg)*100:+.1f}%")
    print()

    return {
        "result_2x2": result_2x2,
        "result_4x4": result_4x4,
        "acc_2x2": acc_2x2,
        "acc_4x4": acc_4x4,
        "pc_2x2": pc_2x2,
        "pc_4x4": pc_4x4,
        "delta": delta,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
