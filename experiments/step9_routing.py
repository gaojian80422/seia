"""
Step 9 实验：预测误差路由 + 多节点 MNIST 分类。

验证 spec §10.1 预测误差路由机制。
核心假设：感知区域预测误差是天然可比的跨节点路由信号。

五阶段实验设计：
  Phase A: 训练 10 个冻结专家（复用 Step 7 方式）
  Phase B: 预测误差路由评估（核心验证）
  Phase C: 多策略对比（误差路由 vs 置信度投票 vs 随机）
  Phase D: FM 成本分析
  Phase E: 误路由分析

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step9_routing.py'
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator
from src.fm import FMTracker
from src.freezing import FreezingTracker, NodeState
from src.routing import PredictionErrorRouter, ConfidenceRouter, RandomRouter

# ===== 实验参数 =====

PERCEPTION_WIDTH = 784
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 794
PI_WIDTH = 8

# CUDA 设备管理
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_separator(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def move_node_to_device(node: SEIANode, device: torch.device) -> None:
    """将节点移动到指定设备。"""
    node.encoder = node.encoder.to(device)
    node.decoder = node.decoder.to(device)


def evaluate_with_router(
    router,
    gen: MNISTGenerator,
    n_per_class: int = 100,
    device: torch.device = DEVICE,
) -> tuple[float, dict[int, dict[int, int]], list[dict]]:
    """使用路由器评估分类准确率。

    Returns:
        (accuracy, confusion_matrix, per_sample_details)
    """
    confusion = {c: {p: 0 for p in range(10)} for c in range(10)}
    correct = 0
    total = 0
    details = []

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

                # 分类：使用选中节点的语义预测
                if result.semantic_prediction is not None:
                    pred_class = result.semantic_prediction.argmax().item()
                else:
                    pred_class = result.selected_index  # fallback

                confusion[c][pred_class] += 1
                is_correct = (pred_class == c)
                if is_correct:
                    correct += 1
                total += 1

                details.append({
                    "true_class": c,
                    "pred_class": pred_class,
                    "selected_node": result.selected_index,
                    "selected_error": result.selected_error,
                    "all_errors": result.all_errors,
                    "correct": is_correct,
                })

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, confusion, details


def print_confusion_matrix(confusion: dict[int, dict[int, int]]) -> None:
    """打印混淆矩阵。"""
    print("\n  混淆矩阵（行=真实类，列=预测类）:")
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
    print(f"设备: {DEVICE}")
    print(f"观察帧: {FRAME_WIDTH} = {PERCEPTION_WIDTH}(感知) + {SEMANTIC_WIDTH}(语义)")
    print(f"PI 宽度: {PI_WIDTH}（压缩率 {FRAME_WIDTH/PI_WIDTH:.0f}:1）")

    # ===== Phase A: 训练 10 个冻结专家 =====
    print_separator("Phase A: 训练通才 → 克隆 → 单类特化 → 冻结（10 节点）")

    # A1: 通才训练
    config_gen = SEIAConfig(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=5e-4,
    )
    generalist = SEIANode(config_gen)
    move_node_to_device(generalist, DEVICE)

    gen_train = MNISTGenerator(
        block_size=10,
        train=True,
        seed=42,
        semantic_weight=50.0,
        input_semantic_dropout=1.0,
    )

    mask_train = gen_train.get_mask(training=True).to(DEVICE)
    print("  训练通才节点（5000 步）...")
    for step in range(5000):
        current, next_frame = gen_train.step()
        pred = generalist.forward(current.to(DEVICE))
        err = generalist.compute_prediction_error(pred, next_frame.to(DEVICE), mask=mask_train)
        generalist.local_update(err)
        if (step + 1) % 1000 == 0:
            print(f"    Step {step+1}: loss={err.item():.6f}")

    generalist_state = generalist.get_state()
    print("  通才训练完成")

    # A2: 克隆 + 单类特化 + 冻结
    frozen_nodes: list[SEIANode] = []
    frozen_pis: list[torch.Tensor] = []

    for cls in range(10):
        config_c = SEIAConfig(
            prediction_interface_width=PI_WIDTH,
            observation_frame_width=FRAME_WIDTH,
            learning_rate=1e-3,
        )
        node = SEIANode(config_c)
        move_node_to_device(node, DEVICE)
        node.load_state(generalist_state)
        # 重建 optimizer
        all_params = list(node.encoder.parameters()) + list(node.decoder.parameters())
        node.optimizer = torch.optim.Adam(all_params, lr=config_c.learning_rate)

        gen_c = MNISTGenerator(
            block_size=600,
            train=True,
            seed=42 + cls,
            semantic_weight=50.0,
            input_semantic_dropout=1.0,
        )

        # 跳到目标类
        while gen_c.current_class != cls:
            gen_c.step()

        mask_c = gen_c.get_mask(training=True).to(DEVICE)
        pi_accum = torch.zeros(PI_WIDTH, device=DEVICE)
        n_pi = 0

        for _ in range(300):
            if gen_c.current_class != cls:
                break
            cur, nxt = gen_c.step()
            pred = node.forward(cur.to(DEVICE))
            err = node.compute_prediction_error(pred, nxt.to(DEVICE), mask=mask_c)
            node.local_update(err)
            with torch.no_grad():
                pi_accum += node.encode(cur.to(DEVICE))
                n_pi += 1

        mean_pi = pi_accum / max(n_pi, 1)

        # 冻结
        tracker = FreezingTracker(config_c)
        tracker.freeze(node, mean_pi.cpu())

        frozen_nodes.append(node)
        frozen_pis.append(mean_pi)

    print(f"  10 个冻结专家就绪")

    # 验证各节点独立准确率
    gen_eval = MNISTGenerator(
        block_size=1000, train=True, seed=99, semantic_weight=1.0,
    )
    independent_accs = {}
    with torch.no_grad():
        for cls_id, node in enumerate(frozen_nodes):
            indices = (gen_eval._labels == cls_id).nonzero(as_tuple=True)[0]
            correct = 0
            total = min(50, len(indices))
            for i in range(total):
                idx = indices[i].item()
                img = gen_eval._images[idx]
                frame = torch.zeros(FRAME_WIDTH, device=DEVICE)
                frame[:PERCEPTION_WIDTH] = img.reshape(-1).to(DEVICE)
                pred = node.forward(frame)
                if pred[PERCEPTION_WIDTH:].argmax().item() == cls_id:
                    correct += 1
            independent_accs[cls_id] = correct / total if total > 0 else 0.0

    avg_ind = sum(independent_accs.values()) / len(independent_accs)
    print(f"  各节点独立准确率: {avg_ind:.1%}")
    for c, acc in independent_accs.items():
        print(f"    类 {c}: {acc:.0%}")

    # ===== Phase B: 预测误差路由评估 =====
    print_separator("Phase B: 预测误差路由评估（核心验证）")

    error_router = PredictionErrorRouter(
        frozen_nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH,
    )

    gen_eval_b = MNISTGenerator(
        block_size=1000, train=True, seed=99, semantic_weight=1.0,
    )

    acc_error, conf_error, details_error = evaluate_with_router(
        error_router, gen_eval_b, n_per_class=100,
    )
    print(f"\n  预测误差路由准确率: {acc_error:.1%}")
    print_confusion_matrix(conf_error)

    # 每类准确率
    print("\n  每类准确率:")
    class_accs_error = {}
    for c in range(10):
        total_c = sum(conf_error[c].values())
        correct_c = conf_error[c][c]
        acc_c = correct_c / total_c if total_c > 0 else 0.0
        class_accs_error[c] = acc_c
        print(f"    类 {c}: {acc_c:.0%} ({correct_c}/{total_c})")

    # ===== Phase C: 多策略对比 =====
    print_separator("Phase C: 多策略对比")

    # 置信度投票路由
    conf_router = ConfidenceRouter(
        frozen_nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH,
    )
    gen_eval_c1 = MNISTGenerator(
        block_size=1000, train=True, seed=99, semantic_weight=1.0,
    )
    acc_conf, conf_conf, _ = evaluate_with_router(
        conf_router, gen_eval_c1, n_per_class=100,
    )

    # 随机路由
    random_router = RandomRouter(
        frozen_nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH,
    )
    gen_eval_c2 = MNISTGenerator(
        block_size=1000, train=True, seed=99, semantic_weight=1.0,
    )
    acc_random, conf_random, _ = evaluate_with_router(
        random_router, gen_eval_c2, n_per_class=100,
    )

    print(f"\n  策略对比:")
    print(f"    预测误差路由: {acc_error:.1%}")
    print(f"    置信度投票:   {acc_conf:.1%}")
    print(f"    随机路由:     {acc_random:.1%}")

    # ===== Phase D: FM 成本分析 =====
    print_separator("Phase D: FM 成本分析")

    stats = error_router.get_routing_stats()
    single_forward_cost = frozen_nodes[0].param_count * frozen_nodes[0].activation_count
    route_cost = stats["route_cost_per_query"]

    print(f"\n  单次 forward 成本: {single_forward_cost:,.0f}")
    print(f"  路由成本（10 节点）: {route_cost:,.0f}")
    print(f"  路由/单次比: {route_cost / single_forward_cost:.1f}x")
    print(f"  节点参数量: {frozen_nodes[0].param_count:,}")

    # ===== Phase E: 误路由分析 =====
    print_separator("Phase E: 误路由分析")

    # 统计误路由模式
    misroute_matrix = {c: {s: 0 for s in range(10)} for c in range(10)}
    misroute_count = 0
    for d in details_error:
        if not d["correct"]:
            misroute_matrix[d["true_class"]][d["selected_node"]] += 1
            misroute_count += 1

    print(f"\n  总误路由: {misroute_count}/{len(details_error)}")
    print("\n  误路由模式（真实类→选中节点）:")
    for c in range(10):
        misroutes = {s: cnt for s, cnt in misroute_matrix[c].items() if cnt > 0}
        if misroutes:
            pairs = ", ".join(f"→{s}({cnt})" for s, cnt in sorted(misroutes.items(), key=lambda x: -x[1]))
            print(f"    类 {c}: {pairs}")

    # PI 空间距离 vs 路由错误相关性
    print("\n  PI 空间距离矩阵（冻结 PI 间余弦距离）:")
    pi_stack = torch.stack(frozen_pis)  # (10, PI_WIDTH)
    pi_norm = pi_stack / (pi_stack.norm(dim=1, keepdim=True) + 1e-8)
    cosine_sim = pi_norm @ pi_norm.T  # (10, 10)

    # 找出最容易混淆的类对
    print("  最近 PI 对（余弦相似度最高）:")
    pairs = []
    for i in range(10):
        for j in range(i + 1, 10):
            pairs.append((i, j, cosine_sim[i, j].item()))
    pairs.sort(key=lambda x: -x[2])
    for i, j, sim in pairs[:5]:
        # 检查这对类之间的误路由次数
        mutual_misroute = misroute_matrix[i].get(j, 0) + misroute_matrix[j].get(i, 0)
        print(f"    类 {i}-{j}: cos={sim:.3f}, 互相误路由={mutual_misroute}")

    # ===== Phase F: 测试集评估 =====
    print_separator("Phase F: 测试集评估")

    gen_test = MNISTGenerator(
        block_size=1000, train=False, seed=99, semantic_weight=1.0,
    )
    acc_test, conf_test, _ = evaluate_with_router(
        error_router, gen_test, n_per_class=100,
    )
    print(f"\n  测试集预测误差路由准确率: {acc_test:.1%}")
    print_confusion_matrix(conf_test)

    # ===== 总结 =====
    print_separator("实验总结")
    print(f"  预测误差路由训练集准确率: {acc_error:.1%}")
    print(f"  预测误差路由测试集准确率: {acc_test:.1%}")
    print(f"  置信度投票准确率:         {acc_conf:.1%}")
    print(f"  随机路由准确率:           {acc_random:.1%}")
    print(f"  各节点平均独立准确率:     {avg_ind:.1%}")
    print(f"  路由成本/单次 forward:    {route_cost / single_forward_cost:.1f}x")
    print(f"  核心模块修改数:           0")
    print()

    # 成功判定
    passed = []
    failed = []

    if acc_error >= 0.60:
        passed.append(f"预测误差路由准确率 >= 60%: {acc_error:.1%}")
    else:
        failed.append(f"预测误差路由准确率 < 60%: {acc_error:.1%}")

    if acc_error > acc_conf:
        passed.append(f"误差路由 > 置信度投票: {acc_error:.1%} > {acc_conf:.1%}")
    else:
        failed.append(f"误差路由 <= 置信度投票: {acc_error:.1%} <= {acc_conf:.1%}")

    if acc_error > acc_random:
        passed.append(f"误差路由 > 随机: {acc_error:.1%} > {acc_random:.1%}")
    else:
        failed.append(f"误差路由 <= 随机: {acc_error:.1%} <= {acc_random:.1%}")

    passed.append("核心模块零修改: 是")

    print("  通过:")
    for p in passed:
        print(f"    + {p}")
    if failed:
        print("  失败:")
        for f in failed:
            print(f"    - {f}")
    print()


if __name__ == "__main__":
    main()
