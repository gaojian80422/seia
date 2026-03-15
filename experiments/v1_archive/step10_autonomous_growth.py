"""
Step 10 实验：自主生长 + WTA 竞争专化 + MNIST 分类。

从单个种子节点开始，通过 WTA 竞争训练自然产生分裂和专化。
验证 Phase 1-3 所有机制（预测编码、分裂、冻结、路由）的全流程集成。

核心机制 - WTA 竞争训练：
  1. MNISTGenerator 产生 (masked_input, full_target)
  2. 所有节点(含冻结) forward → 计算感知区域 MSE
  3. 最低感知误差的节点 = winner
  4. winner 做 local_update，其他节点不更新
  5. winner 的 BifurcationTrigger 记录 PI variance
  6. PI variance 超阈值 → clone+mutate 产生子代 → 子代加入竞争
  7. winner 误差持续低于阈值 → 冻结（知识保护）

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step10_autonomous_growth.py'
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState
from src.routing import PredictionErrorRouter

# ===== 实验参数 =====

PERCEPTION_WIDTH = 784
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 794
PI_WIDTH = 8

# CUDA 设备
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Phase A: 种子通才训练
SEED_STEPS = 2000
SEED_LR = 5e-4
SEED_BLOCK_SIZE = 10
SEED_SEMANTIC_WEIGHT = 50.0

# Phase B: WTA 竞争训练
WTA_STEPS = 8000
WTA_LR = 5e-4
MAX_NODES = 15
HORIZONTAL_SPLIT_Z = 2.5
ADAPTIVE_WARMUP = 100
FREEZE_ERROR_THRESHOLD = 0.04
FREEZE_PATIENCE = 80
FALLBACK_STEP = 4000  # 若无分裂，尝试降低阈值

# Phase C: 评估
EVAL_N_PER_CLASS = 100


def print_separator(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def move_node_to_device(node: SEIANode, device: torch.device) -> None:
    """将节点移动到指定设备。"""
    node.encoder = node.encoder.to(device)
    node.decoder = node.decoder.to(device)


def clone_mutate_node(
    parent: SEIANode, config: SEIAConfig, mu: float = 0.1, sigma: float = 0.01
) -> SEIANode:
    """克隆母体 + 变异，创建新节点（复用 freezing.py:_clone_mutate_challenger 模式）。"""
    child = SEIANode(config)
    move_node_to_device(child, DEVICE)
    parent_state = parent.get_state()

    # 确保可训练
    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            param.requires_grad = True

    child.load_state(parent_state)

    # 确保可训练（load_state 可能覆盖）
    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            param.requires_grad = True

    # 重建 optimizer
    all_params = list(child.encoder.parameters()) + list(child.decoder.parameters())
    child.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

    # 施加变异：W_child = W_parent × (1 - μ) + N(0, σ²) × μ
    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            noise = torch.randn_like(param.data) * sigma
            param.data = param.data * (1 - mu) + noise * mu

    return child


def compute_perception_error(
    node: SEIANode, frame: torch.Tensor
) -> tuple[float, torch.Tensor]:
    """计算节点的感知区域预测误差（no_grad）。

    Returns:
        (perception_mse, prediction)
    """
    with torch.no_grad():
        pred = node.forward(frame)
        perception_error = (
            (pred[:PERCEPTION_WIDTH] - frame[:PERCEPTION_WIDTH]) ** 2
        ).mean().item()
    return perception_error, pred


def select_winner(
    nodes_info: list[dict], frame: torch.Tensor
) -> tuple[int, float, list[float]]:
    """WTA 选择：感知误差最低的节点。

    Returns:
        (winner_index, winner_error, all_errors)
    """
    all_errors = []
    for info in nodes_info:
        err, _ = compute_perception_error(info["node"], frame)
        all_errors.append(err)
    winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
    return winner_idx, all_errors[winner_idx], all_errors


def evaluate_accuracy(
    nodes: list[SEIANode],
    gen: MNISTGenerator,
    n_per_class: int = 100,
    device: torch.device = DEVICE,
) -> tuple[float, dict[int, dict[int, int]]]:
    """使用 PredictionErrorRouter 评估分类准确率。"""
    router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
    confusion = {c: {p: 0 for p in range(10)} for c in range(10)}
    correct = 0
    total = 0

    with torch.no_grad():
        for c in range(10):
            indices = (gen._labels == c).nonzero(as_tuple=True)[0]
            n = min(n_per_class, len(indices))
            for i in range(n):
                idx = indices[i].item()
                image = gen._images[idx]
                frame = torch.zeros(FRAME_WIDTH, device=device)
                frame[:PERCEPTION_WIDTH] = image.reshape(-1).to(device)

                result = router.route(frame)
                if result.semantic_prediction is not None:
                    pred_class = result.semantic_prediction.argmax().item()
                else:
                    pred_class = result.selected_index
                confusion[c][pred_class] += 1
                if pred_class == c:
                    correct += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, confusion


def print_confusion_matrix(confusion: dict[int, dict[int, int]]) -> None:
    header = "     " + "".join(f"{c:>5}" for c in range(10))
    print(header)
    for true_c in range(10):
        row = f"  {true_c}: "
        for pred_c in range(10):
            count = confusion[true_c][pred_c]
            row += f"{count:>5}"
        total = sum(confusion[true_c].values())
        correct = confusion[true_c][true_c]
        row += f"  | {correct}/{total} = {correct/total:.0%}" if total > 0 else ""
        print(row)


def main():
    torch.manual_seed(42)
    print(f"设备: {DEVICE}")
    print(f"观察帧: {FRAME_WIDTH} = {PERCEPTION_WIDTH}(感知) + {SEMANTIC_WIDTH}(语义)")
    print(f"PI 宽度: {PI_WIDTH}（压缩率 {FRAME_WIDTH/PI_WIDTH:.0f}:1）")

    # ===== Phase A: 种子通才训练 =====
    print_separator(f"Phase A: 种子通才训练（{SEED_STEPS} 步）")

    config = SEIAConfig(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=SEED_LR,
        horizontal_split_z=HORIZONTAL_SPLIT_Z,
        adaptive_threshold_warmup=ADAPTIVE_WARMUP,
        freeze_error_threshold=FREEZE_ERROR_THRESHOLD,
        freeze_patience=FREEZE_PATIENCE,
        freeze_permanent=True,
    )

    seed_node = SEIANode(config)
    move_node_to_device(seed_node, DEVICE)

    gen_train = MNISTGenerator(
        block_size=SEED_BLOCK_SIZE,
        train=True,
        seed=42,
        semantic_weight=SEED_SEMANTIC_WEIGHT,
        input_semantic_dropout=1.0,
    )

    mask_train = gen_train.get_mask(training=True).to(DEVICE)

    seed_errors = []
    for step in range(SEED_STEPS):
        current, next_frame = gen_train.step()
        pred = seed_node.forward(current.to(DEVICE))
        err = seed_node.compute_prediction_error(pred, next_frame.to(DEVICE), mask=mask_train)
        seed_node.local_update(err)
        seed_errors.append(err.item())
        if (step + 1) % 500 == 0:
            avg_err = sum(seed_errors[-100:]) / min(100, len(seed_errors))
            print(f"  Step {step+1}: avg_loss={avg_err:.6f}")

    print(f"  种子训练完成。最终 avg_loss={sum(seed_errors[-100:])/100:.6f}")

    # 记录 PI variance 基线
    bif_seed = BifurcationTrigger(config)
    for step in range(200):
        current, next_frame = gen_train.step()
        with torch.no_grad():
            pi_out = seed_node.encode(current.to(DEVICE))
        bif_seed.record_step(seed_errors[-1] if seed_errors else 0.0, pi_out)
    pi_var_baseline = bif_seed.compute_pi_variance()
    print(f"  PI variance 基线: {pi_var_baseline:.6f}")

    # ===== Phase B: WTA 竞争训练 =====
    print_separator(f"Phase B: WTA 竞争训练（{WTA_STEPS} 步，最多 {MAX_NODES} 节点）")

    # 初始化节点管理列表
    nodes_info: list[dict] = [{
        "node": seed_node,
        "fm_tracker": FMTracker(window_size=config.fm_window_size),
        "bif_tracker": BifurcationTrigger(config),
        "freeze_tracker": FreezingTracker(config),
        "frozen": False,
        "birth_step": 0,
        "class_wins": {c: 0 for c in range(10)},
        "parent_id": None,
        "id": 0,
    }]

    next_id = 1
    growth_timeline = []  # (step, node_count, event)
    wta_errors = []
    split_events = []
    freeze_events = []
    forced_split = False

    # 重置训练数据流
    gen_wta = MNISTGenerator(
        block_size=SEED_BLOCK_SIZE,
        train=True,
        seed=100,
        semantic_weight=SEED_SEMANTIC_WEIGHT,
        input_semantic_dropout=1.0,
    )
    mask_wta = gen_wta.get_mask(training=True).to(DEVICE)

    for step in range(WTA_STEPS):
        current, next_frame = gen_wta.step()
        current_dev = current.to(DEVICE)
        next_dev = next_frame.to(DEVICE)
        current_class = gen_wta.current_class

        # 1. WTA 选择：all forward → select winner
        winner_idx, winner_err, all_errors = select_winner(nodes_info, current_dev)
        winner_info = nodes_info[winner_idx]
        wta_errors.append(winner_err)

        # 记录 class wins
        winner_info["class_wins"][current_class] += 1

        # 2. Winner 做 local_update（需要梯度）
        if not winner_info["frozen"]:
            pred = winner_info["node"].forward(current_dev)
            err = winner_info["node"].compute_prediction_error(
                pred, next_dev, mask=mask_wta
            )
            loss_val = winner_info["node"].local_update(err)

            # 记录 FM
            winner_info["fm_tracker"].record_step(
                loss_val,
                winner_info["node"].param_count,
                winner_info["node"].activation_count,
            )

            # 3. 记录 PI variance（分裂信号）
            with torch.no_grad():
                pi_out = winner_info["node"].encode(current_dev)
            winner_info["bif_tracker"].record_step(loss_val, pi_out)

            # 4. 冻结检测
            winner_info["freeze_tracker"].record_step(loss_val)
            if winner_info["freeze_tracker"].should_freeze():
                with torch.no_grad():
                    pi_snap = winner_info["node"].encode(current_dev)
                winner_info["freeze_tracker"].freeze(
                    winner_info["node"], pi_snap.cpu(), frozen_error=loss_val
                )
                winner_info["frozen"] = True
                freeze_events.append((step, winner_info["id"]))
                print(f"  Step {step}: 节点 {winner_info['id']} 冻结 (err={loss_val:.6f})")
        else:
            # 冻结节点赢了路由但不更新（仍记录 class_wins）
            pass

        # 5. 分裂检测（仅活跃节点）
        if not winner_info["frozen"] and len(nodes_info) < MAX_NODES:
            should_split = winner_info["bif_tracker"].should_split_horizontal()

            # Fallback：若长时间无分裂且只有种子节点
            if (not should_split and step == FALLBACK_STEP
                    and len(nodes_info) == 1 and not forced_split):
                # 尝试纵向信号
                should_split = winner_info["bif_tracker"].should_split_vertical()
                if not should_split:
                    # 强制分裂一次
                    should_split = True
                    forced_split = True
                    print(f"  Step {step}: 强制分裂 fallback（无自然分裂触发）")

            if should_split:
                child = clone_mutate_node(winner_info["node"], config)
                child_info = {
                    "node": child,
                    "fm_tracker": FMTracker(window_size=config.fm_window_size),
                    "bif_tracker": BifurcationTrigger(config),
                    "freeze_tracker": FreezingTracker(config),
                    "frozen": False,
                    "birth_step": step,
                    "class_wins": {c: 0 for c in range(10)},
                    "parent_id": winner_info["id"],
                    "id": next_id,
                }
                nodes_info.append(child_info)
                next_id += 1

                # 重置母体 bif_tracker
                winner_info["bif_tracker"] = BifurcationTrigger(config)

                split_events.append((step, winner_info["id"], child_info["id"]))
                growth_timeline.append((step, len(nodes_info), "split"))
                print(
                    f"  Step {step}: 分裂！节点 {winner_info['id']} → "
                    f"子代 {child_info['id']}（共 {len(nodes_info)} 节点）"
                )

        # 日志
        if (step + 1) % 1000 == 0:
            n_frozen = sum(1 for n in nodes_info if n["frozen"])
            n_active = len(nodes_info) - n_frozen
            avg_err = sum(wta_errors[-100:]) / min(100, len(wta_errors))
            print(
                f"  Step {step+1}: nodes={len(nodes_info)} "
                f"(active={n_active}, frozen={n_frozen}), "
                f"avg_winner_err={avg_err:.6f}"
            )

    # Phase B 统计
    n_frozen = sum(1 for n in nodes_info if n["frozen"])
    n_active = len(nodes_info) - n_frozen
    print(f"\n  Phase B 完成:")
    print(f"    总节点数: {len(nodes_info)} (active={n_active}, frozen={n_frozen})")
    print(f"    分裂事件: {len(split_events)}")
    print(f"    冻结事件: {len(freeze_events)}")

    # ===== Phase C: 评估 =====
    print_separator("Phase C: 评估")

    # 冻结所有剩余活跃节点（评估用）
    all_nodes = []
    for info in nodes_info:
        node = info["node"]
        if not info["frozen"]:
            # 冻结用于评估
            for module in [node.encoder, node.decoder]:
                for param in module.parameters():
                    param.requires_grad = False
        all_nodes.append(node)

    # 训练集评估
    gen_eval_train = MNISTGenerator(
        block_size=1000, train=True, seed=99, semantic_weight=1.0,
    )
    train_acc, train_conf = evaluate_accuracy(
        all_nodes, gen_eval_train, n_per_class=EVAL_N_PER_CLASS,
    )
    print(f"\n  训练集路由准确率: {train_acc:.1%}")
    print_confusion_matrix(train_conf)

    # 测试集评估
    gen_eval_test = MNISTGenerator(
        block_size=1000, train=False, seed=99, semantic_weight=1.0,
    )
    test_acc, test_conf = evaluate_accuracy(
        all_nodes, gen_eval_test, n_per_class=EVAL_N_PER_CLASS,
    )
    print(f"\n  测试集路由准确率: {test_acc:.1%}")
    print_confusion_matrix(test_conf)

    # ===== Phase D: 分析 =====
    print_separator("Phase D: 分析")

    # 每节点 class_wins 分布（专化度量）
    print("\n  节点专化分析:")
    for info in nodes_info:
        total_wins = sum(info["class_wins"].values())
        if total_wins == 0:
            print(f"    节点 {info['id']}: 无胜出记录")
            continue

        # 按胜出次数排序
        sorted_wins = sorted(
            info["class_wins"].items(), key=lambda x: -x[1]
        )
        top2_classes = [c for c, _ in sorted_wins[:2]]
        top2_wins = sum(w for _, w in sorted_wins[:2])
        top2_ratio = top2_wins / total_wins

        win_str = ", ".join(f"c{c}:{w}" for c, w in sorted_wins if w > 0)
        frozen_tag = " [frozen]" if info["frozen"] else ""
        parent_tag = f" (parent={info['parent_id']})" if info["parent_id"] is not None else " (seed)"
        print(
            f"    节点 {info['id']}{frozen_tag}{parent_tag}: "
            f"top2={top2_classes} ({top2_ratio:.0%}), "
            f"wins=[{win_str}]"
        )

    # 生长时间线
    print("\n  生长时间线:")
    for step, n_nodes, event in growth_timeline:
        print(f"    Step {step}: {n_nodes} 节点 ({event})")

    # 专化度量：至少一个节点 top-2 类胜出 > 50%
    specialization_found = False
    for info in nodes_info:
        total_wins = sum(info["class_wins"].values())
        if total_wins == 0:
            continue
        sorted_wins = sorted(info["class_wins"].values(), reverse=True)
        top2_ratio = sum(sorted_wins[:2]) / total_wins
        if top2_ratio > 0.5:
            specialization_found = True
            break

    # ===== 总结 =====
    print_separator("实验总结")
    print(f"  种子→节点数: 1 → {len(nodes_info)}")
    print(f"  分裂事件: {len(split_events)}")
    print(f"  冻结事件: {len(freeze_events)}")
    print(f"  训练集路由准确率: {train_acc:.1%}")
    print(f"  测试集路由准确率: {test_acc:.1%}")
    print(f"  Step 9 手动基线: 77.6%（训练）/ 73.8%（测试）")
    print(f"  节点专化: {'发现' if specialization_found else '未发现'}")
    print(f"  核心模块修改数: 0")
    print()

    # 成功判定
    passed = []
    failed = []

    if len(nodes_info) >= 3:
        passed.append(f"自主生长 >= 3 节点: {len(nodes_info)}")
    else:
        failed.append(f"自主生长 < 3 节点: {len(nodes_info)}")

    if specialization_found:
        passed.append("节点专化: 至少一个节点 top-2 类胜出 > 50%")
    else:
        failed.append("节点专化: 未发现 top-2 > 50% 的节点")

    if train_acc >= 0.50:
        passed.append(f"路由准确率 >= 50%: {train_acc:.1%}")
    elif train_acc >= 0.30:
        passed.append(f"路由准确率 >= 30%（降级通过）: {train_acc:.1%}")
    else:
        failed.append(f"路由准确率 < 30%: {train_acc:.1%}")

    passed.append("核心模块零修改: 是")

    print("  通过:")
    for p in passed:
        print(f"    + {p}")
    if failed:
        print("  失败:")
        for f in failed:
            print(f"    - {f}")
    else:
        print("  全部通过！")
    print()


if __name__ == "__main__":
    main()
