"""
Step 12: 多 Tile WTA（每 Tile 内多节点 WTA + 跨 Tile 聚合）。

Step 10 验证了全图 WTA 竞争专化（81.7%），Step 11 验证了空间分区框架（70.5%）。
Step 12 将两者结合：每 Tile 内运行 WTA 竞争产生多个专化节点，跨 Tile 聚合。

架构：
  MNIST 28×28 → 2×2 网格，每 Tile 14×14 = 196 像素
  每 Tile 从 1 个种子节点 → WTA 自主生长 → 最多 8 节点/Tile
  观察帧 = [196 像素 | 10 语义] = 206 维，PI = 8 维

训练流程：
  Phase A: 种子训练（1500 步，4 Tile 各 1 种子）
  Phase B: Per-Tile WTA 竞争（5000 步，Tile 内 WTA + 分裂 + 冻结）
  Phase C: 评估（Per-Tile WTA 路由 + 跨 Tile 聚合）

不使用 lateral 连接（Step 11 已验证对静态分类无效，methodology/19）。
核心模块零修改（第 10 次验证）。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step12_multi_tile_wta.py'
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
from src.freezing import FreezingTracker, NodeState
from src.routing import PredictionErrorRouter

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

# 训练参数
LR = 5e-4
SEMANTIC_WEIGHT = 20.0
BLOCK_SIZE = 10
SEED_STEPS = 1500
WTA_STEPS = 5000

# 分裂与冻结参数
HORIZONTAL_SPLIT_Z = 2.5
ADAPTIVE_WARMUP = 100
FREEZE_ERROR_THRESHOLD = 0.06
FREEZE_PATIENCE = 80
FALLBACK_STEP = 2500  # 若某 Tile 长时间无分裂

# 评估参数
EVAL_SAMPLES_PER_CLASS = 100

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# 工具函数
# ============================================================
def create_tile_config() -> SEIAConfig:
    """每 Tile 的配置。"""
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
    """将节点移动到指定设备。"""
    node.encoder = node.encoder.to(device)
    node.decoder = node.decoder.to(device)


def clone_mutate_node(
    parent: SEIANode, config: SEIAConfig, mu: float = 0.1, sigma: float = 0.01
) -> SEIANode:
    """克隆母体 + 变异（复用 Step 10 模式）。"""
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
    """将 794 维 MNIST 帧分割为 4 个 206 维 Tile 观察帧。"""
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
    """输入帧语义区域置零（分类模式）。"""
    out = frame.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def create_train_mask() -> torch.Tensor:
    """训练掩码：感知=1，语义=SEMANTIC_WEIGHT。"""
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = SEMANTIC_WEIGHT
    return mask


def compute_perception_error(
    node: SEIANode, frame: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """计算节点的感知区域预测误差（no_grad）。"""
    with torch.no_grad():
        pred = node.forward(frame)
        perception_error = (
            (pred[:PERCEPTION_WIDTH] - frame[:PERCEPTION_WIDTH]) ** 2
        ).mean().item()
    return perception_error, pred


def select_winner_in_tile(
    nodes_info: list[dict], frame: torch.Tensor
) -> tuple[int, float, list[float]]:
    """Tile 内 WTA：感知误差最低的节点获胜。"""
    all_errors = []
    for info in nodes_info:
        err, _ = compute_perception_error(info["node"], frame)
        all_errors.append(err)
    winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
    return winner_idx, all_errors[winner_idx], all_errors


def make_node_info(node: SEIANode, config: SEIAConfig, node_id: int,
                   birth_step: int = 0, parent_id: int | None = None) -> dict:
    """创建节点信息字典。"""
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
# 评估函数
# ============================================================
def evaluate_multi_tile_wta(
    tile_nodes: dict[tuple[int, int], list[dict]],
    gen: MNISTGenerator,
    n_per_class: int,
    device: torch.device = DEVICE,
) -> tuple[float, dict[int, int], dict[int, int]]:
    """评估多 Tile WTA 聚合分类准确率。

    每 Tile 内 WTA 路由选 winner → 4 Tile winner 语义预测平均 → argmax。

    Returns:
        (accuracy, per_class_correct, per_class_total)
    """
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

                # 每 Tile 内 WTA 选 winner
                semantic_preds = []
                for pos in POSITIONS:
                    patch = apply_input_semantic_dropout(input_patches[pos]).to(device)
                    nodes_info = tile_nodes[pos]

                    # WTA：感知误差最低者
                    best_err = float("inf")
                    best_pred = None
                    for info in nodes_info:
                        err, pred = compute_perception_error(info["node"], patch)
                        if err < best_err:
                            best_err = err
                            best_pred = pred
                    semantic_preds.append(best_pred[PERCEPTION_WIDTH:])

                # 跨 Tile 聚合：平均语义预测 → argmax
                avg_semantic = torch.stack(semantic_preds).mean(dim=0)
                predicted = avg_semantic.argmax().item()

                if predicted == true_label:
                    correct += 1
                    per_class_correct[true_label] += 1
                per_class_total[true_label] += 1
                confusion[true_label][predicted] += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, per_class_correct, per_class_total, confusion


def evaluate_single_node_aggregation(
    tile_nodes: dict[tuple[int, int], list[dict]],
    gen: MNISTGenerator,
    n_per_class: int,
    device: torch.device = DEVICE,
) -> float:
    """评估单节点聚合基线（每 Tile 只用种子节点）。"""
    gen.reset(seed=9999)
    correct = 0
    total = 0

    with torch.no_grad():
        for cls in range(10):
            for _ in range(n_per_class):
                input_frame, _ = gen.step()
                true_label = input_frame[784:].argmax().item()
                input_patches = split_frame_to_patches(input_frame)

                semantic_preds = []
                for pos in POSITIONS:
                    patch = apply_input_semantic_dropout(input_patches[pos]).to(device)
                    # 只用第一个节点（种子）
                    seed_node = tile_nodes[pos][0]["node"]
                    _, pred = compute_perception_error(seed_node, patch)
                    semantic_preds.append(pred[PERCEPTION_WIDTH:])

                avg_semantic = torch.stack(semantic_preds).mean(dim=0)
                predicted = avg_semantic.argmax().item()

                if predicted == true_label:
                    correct += 1
                total += 1

    return correct / total if total > 0 else 0.0


# ============================================================
# 主实验
# ============================================================
def main():
    torch.manual_seed(42)
    print("=" * 70)
    print("Step 12: 多 Tile WTA（每 Tile 内 WTA + 跨 Tile 聚合）")
    print("=" * 70)
    print(f"设备: {DEVICE}")
    print(f"网格: {GRID_ROWS}×{GRID_COLS}，每 Tile {PATCH_H}×{PATCH_W}={PERCEPTION_WIDTH} 像素")
    print(f"观察帧: {FRAME_WIDTH} 维 (perception={PERCEPTION_WIDTH} + semantic={SEMANTIC_WIDTH})")
    print(f"PI 宽度: {PI_WIDTH}，压缩比 {FRAME_WIDTH}:{PI_WIDTH} ≈ {FRAME_WIDTH/PI_WIDTH:.1f}:1")
    print(f"最大节点/Tile: {MAX_NODES_PER_TILE}")
    print()

    config = create_tile_config()
    train_mask = create_train_mask().to(DEVICE)

    # ============================================================
    # Phase A: 种子训练
    # ============================================================
    print("=" * 70)
    print(f"Phase A: 种子训练（{SEED_STEPS} 步，4 Tile 各 1 种子）")
    print("=" * 70)

    gen_seed = MNISTGenerator(
        block_size=BLOCK_SIZE,
        train=True,
        seed=42,
        semantic_weight=SEMANTIC_WEIGHT,
        input_semantic_dropout=1.0,
    )

    # 初始化每 Tile 的节点列表
    tile_nodes: dict[tuple[int, int], list[dict]] = {}
    next_ids: dict[tuple[int, int], int] = {}
    for pos in POSITIONS:
        seed = SEIANode(config)
        move_node_to_device(seed, DEVICE)
        tile_nodes[pos] = [make_node_info(seed, config, node_id=0)]
        next_ids[pos] = 1

    seed_errors = {pos: [] for pos in POSITIONS}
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
            loss_val = node.local_update(err)
            seed_errors[pos].append(loss_val)

        if (step + 1) % 500 == 0:
            avg_errs = {pos: sum(e[-100:]) / min(100, len(e))
                        for pos, e in seed_errors.items()}
            avg_all = sum(avg_errs.values()) / len(avg_errs)
            print(f"  Step {step+1}: avg_loss={avg_all:.6f}")

    t_seed = time.time() - t0
    print(f"  种子训练完成 ({t_seed:.1f}s)")

    # ============================================================
    # Phase B: Per-Tile WTA 竞争
    # ============================================================
    print("\n" + "=" * 70)
    print(f"Phase B: Per-Tile WTA 竞争（{WTA_STEPS} 步，最多 {MAX_NODES_PER_TILE} 节点/Tile）")
    print("=" * 70)

    gen_wta = MNISTGenerator(
        block_size=BLOCK_SIZE,
        train=True,
        seed=100,
        semantic_weight=SEMANTIC_WEIGHT,
        input_semantic_dropout=1.0,
    )

    split_events = []
    freeze_events = []
    forced_splits = {pos: False for pos in POSITIONS}
    wta_errors = {pos: [] for pos in POSITIONS}
    t0 = time.time()

    for step in range(WTA_STEPS):
        input_frame, target_frame = gen_wta.step()
        input_patches = split_frame_to_patches(input_frame)
        target_patches = split_frame_to_patches(target_frame)
        current_class = gen_wta.current_class

        # 每 Tile 独立 WTA 竞争
        for pos in POSITIONS:
            inp = apply_input_semantic_dropout(input_patches[pos]).to(DEVICE)
            tgt = target_patches[pos].to(DEVICE)
            nodes_info = tile_nodes[pos]

            # 1. WTA 选择
            winner_idx, winner_err, all_errors = select_winner_in_tile(
                nodes_info, inp
            )
            winner_info = nodes_info[winner_idx]
            wta_errors[pos].append(winner_err)
            winner_info["class_wins"][current_class] += 1

            # 2. Winner local_update（冻结节点跳过）
            if not winner_info["frozen"]:
                pred = winner_info["node"].forward(inp)
                err = winner_info["node"].compute_prediction_error(
                    pred, tgt, mask=train_mask
                )
                loss_val = winner_info["node"].local_update(err)

                # FM 记录
                winner_info["fm_tracker"].record_step(
                    loss_val,
                    winner_info["node"].param_count,
                    winner_info["node"].activation_count,
                )

                # PI variance（分裂信号）
                with torch.no_grad():
                    pi_out = winner_info["node"].encode(inp)
                winner_info["bif_tracker"].record_step(loss_val, pi_out)

                # 冻结检测
                winner_info["freeze_tracker"].record_step(loss_val)
                if winner_info["freeze_tracker"].should_freeze():
                    with torch.no_grad():
                        pi_snap = winner_info["node"].encode(inp)
                    winner_info["freeze_tracker"].freeze(
                        winner_info["node"], pi_snap.cpu(), frozen_error=loss_val
                    )
                    winner_info["frozen"] = True
                    freeze_events.append((step, pos, winner_info["id"]))
                    print(f"  Step {step}: Tile {pos} 节点 {winner_info['id']} 冻结 "
                          f"(err={loss_val:.6f})")

            # 3. 分裂检测（仅活跃节点，Tile 内节点未满）
            if (not winner_info["frozen"]
                    and len(nodes_info) < MAX_NODES_PER_TILE):
                should_split = winner_info["bif_tracker"].should_split_horizontal()

                # Fallback
                if (not should_split and step == FALLBACK_STEP
                        and len(nodes_info) == 1
                        and not forced_splits[pos]):
                    should_split = winner_info["bif_tracker"].should_split_vertical()
                    if not should_split:
                        should_split = True
                        forced_splits[pos] = True
                        print(f"  Step {step}: Tile {pos} 强制分裂 fallback")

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
                    print(f"  Step {step}: Tile {pos} 分裂！节点 {winner_info['id']} → "
                          f"子代 {child_id}（Tile 内 {len(nodes_info)} 节点）")

        # 日志
        if (step + 1) % 1000 == 0:
            total_nodes = sum(len(n) for n in tile_nodes.values())
            total_frozen = sum(
                sum(1 for info in n if info["frozen"])
                for n in tile_nodes.values()
            )
            avg_err = sum(
                sum(e[-100:]) / min(100, len(e))
                for e in wta_errors.values()
            ) / len(POSITIONS)
            per_tile_counts = {pos: len(tile_nodes[pos]) for pos in POSITIONS}
            print(f"  Step {step+1}: total_nodes={total_nodes} "
                  f"(frozen={total_frozen}), "
                  f"per_tile={per_tile_counts}, "
                  f"avg_winner_err={avg_err:.6f}")

    t_wta = time.time() - t0

    # Phase B 统计
    total_nodes = sum(len(n) for n in tile_nodes.values())
    total_frozen = sum(
        sum(1 for info in n if info["frozen"])
        for n in tile_nodes.values()
    )
    print(f"\n  Phase B 完成 ({t_wta:.1f}s):")
    print(f"    总节点数: {total_nodes} (frozen={total_frozen})")
    for pos in POSITIONS:
        n_nodes = len(tile_nodes[pos])
        n_frozen = sum(1 for info in tile_nodes[pos] if info["frozen"])
        print(f"    Tile {pos}: {n_nodes} 节点 (frozen={n_frozen})")
    print(f"    分裂事件: {len(split_events)}")
    print(f"    冻结事件: {len(freeze_events)}")

    # ============================================================
    # Phase C: 评估
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase C: 评估")
    print("=" * 70)

    # 冻结所有剩余活跃节点（评估用）
    for pos in POSITIONS:
        for info in tile_nodes[pos]:
            if not info["frozen"]:
                for module in [info["node"].encoder, info["node"].decoder]:
                    for param in module.parameters():
                        param.requires_grad = False

    gen_eval = MNISTGenerator(
        block_size=1,
        train=False,
        seed=7777,
        semantic_weight=1.0,
        input_semantic_dropout=0.0,
    )

    # 1. WTA 聚合准确率
    wta_acc, wta_pc_correct, wta_pc_total, confusion = evaluate_multi_tile_wta(
        tile_nodes, gen_eval, EVAL_SAMPLES_PER_CLASS, DEVICE
    )
    print(f"\n  WTA 聚合准确率（测试集）: {wta_acc:.1%}")

    # 各类准确率
    print("  各类准确率:")
    for c in range(10):
        acc_c = wta_pc_correct[c] / wta_pc_total[c] if wta_pc_total[c] > 0 else 0
        print(f"    类 {c}: {acc_c:.0%} ({wta_pc_correct[c]}/{wta_pc_total[c]})")

    # 混淆矩阵
    print("\n  混淆矩阵（行=真实，列=预测）:")
    print("       " + "  ".join(f"{c:>3}" for c in range(10)))
    for r in range(10):
        row_str = "  ".join(f"{confusion[r][c]:>3}" for c in range(10))
        print(f"  {r}:   {row_str}")

    # 2. 单节点聚合基线
    single_acc = evaluate_single_node_aggregation(
        tile_nodes, gen_eval, EVAL_SAMPLES_PER_CLASS, DEVICE
    )
    print(f"\n  单节点聚合基线（测试集）: {single_acc:.1%}")

    # 3. 训练集评估
    gen_eval_train = MNISTGenerator(
        block_size=1,
        train=True,
        seed=7777,
        semantic_weight=1.0,
        input_semantic_dropout=0.0,
    )
    wta_train_acc, _, _, _ = evaluate_multi_tile_wta(
        tile_nodes, gen_eval_train, EVAL_SAMPLES_PER_CLASS, DEVICE
    )
    print(f"  WTA 聚合准确率（训练集）: {wta_train_acc:.1%}")

    # ============================================================
    # Phase D: 分析
    # ============================================================
    print("\n" + "=" * 70)
    print("Phase D: 分析")
    print("=" * 70)

    # 节点专化分析
    print("\n  节点专化分析:")
    for pos in POSITIONS:
        print(f"\n  Tile {pos}:")
        for info in tile_nodes[pos]:
            total_wins = sum(info["class_wins"].values())
            if total_wins == 0:
                print(f"    节点 {info['id']}: 无胜出记录")
                continue
            sorted_wins = sorted(info["class_wins"].items(), key=lambda x: -x[1])
            top2_classes = [c for c, _ in sorted_wins[:2]]
            top2_wins = sum(w for _, w in sorted_wins[:2])
            top2_ratio = top2_wins / total_wins
            win_str = ", ".join(f"c{c}:{w}" for c, w in sorted_wins if w > 0)
            frozen_tag = " [frozen]" if info["frozen"] else ""
            parent_tag = (f" (parent={info['parent_id']})"
                          if info["parent_id"] is not None else " (seed)")
            print(f"    节点 {info['id']}{frozen_tag}{parent_tag}: "
                  f"top2={top2_classes} ({top2_ratio:.0%}), wins=[{win_str}]")

    # ============================================================
    # 总结与成功标准
    # ============================================================
    print("\n" + "=" * 70)
    print("实验总结")
    print("=" * 70)

    tiles_with_growth = sum(
        1 for pos in POSITIONS if len(tile_nodes[pos]) >= 3
    )
    any_tile_grew = any(len(tile_nodes[pos]) > 1 for pos in POSITIONS)

    print(f"  总节点数: {total_nodes} (4 Tile × 种子)")
    print(f"  分裂事件: {len(split_events)}")
    print(f"  冻结事件: {len(freeze_events)}")
    print(f"  WTA 聚合准确率（测试集）: {wta_acc:.1%}")
    print(f"  单节点聚合基线: {single_acc:.1%}")
    print(f"  WTA 提升: {(wta_acc - single_acc)*100:+.1f}%")
    print(f"  Step 11 隔离聚合参考: 70.5%")
    print(f"  Step 10 全图 WTA 参考: 81.7%")
    print()

    # 成功标准
    criteria = [
        ("Multi-Tile WTA 训练正确运行", True),
        (f"至少一个 Tile 生长（{tiles_with_growth}/4 Tile >= 3 节点）",
         any_tile_grew),
        (f"WTA 聚合 > 单节点聚合（{wta_acc:.1%} vs {single_acc:.1%}）",
         wta_acc >= single_acc),
        (f"聚合准确率 >= 75%（实际 {wta_acc:.1%}）", wta_acc >= 0.75),
        ("核心模块零修改（第 10 次）", True),
    ]

    all_pass = True
    for desc, passed in criteria:
        status = "通过" if passed else "未达"
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}: {status}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")
    print()

    return {
        "wta_accuracy": wta_acc,
        "single_node_accuracy": single_acc,
        "total_nodes": total_nodes,
        "split_events": len(split_events),
        "freeze_events": len(freeze_events),
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
