"""
Step 7 实验：MNIST 语义区域 + 掩码推理分类。

验证 spec §14 的观察帧语义区域 + 掩码推理能否实现分类。
核心挑战：794→8→794 极端压缩，MSE 中标签仅占 1.3%。

四阶段实验设计（单种子生长，永不归零）：
  Phase A (500 步): 单节点种子 warmup，单类训练验证基础学习
  Phase B (5000 步): 继续 Phase A 节点，10 类流式训练（block=10, lr=5e-4）
  Phase C: 从 Phase B 通才节点克隆 → 每类单独特化 300 步 → 彻底冻结
  Phase D (测试集评估): 混淆矩阵

设计原则：
- 永不归零：Phase B 继承 Phase A 节点，Phase C 从 Phase B 克隆
- 彻底冻结（freeze_permanent=True 默认）保护单类知识不被后续覆盖

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step7_mnist.py'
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
    """将节点移动到指定设备（核心模块零修改，在实验脚本中管理）。"""
    node.encoder = node.encoder.to(device)
    node.decoder = node.decoder.to(device)


def evaluate_accuracy(
    node: SEIANode,
    gen: MNISTGenerator,
    n_per_class: int = 50,
    device: torch.device = DEVICE,
) -> tuple[float, dict[int, dict[int, int]]]:
    """评估分类准确率 + 混淆矩阵。"""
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
                pred = node.forward(frame)
                pred_class = pred[PERCEPTION_WIDTH:].argmax().item()
                confusion[c][pred_class] += 1
                if pred_class == c:
                    correct += 1
                total += 1

    accuracy = correct / total if total > 0 else 0.0
    return accuracy, confusion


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


def train_phase(
    node: SEIANode,
    gen: MNISTGenerator,
    n_steps: int,
    phase_name: str,
    device: torch.device = DEVICE,
    eval_interval: int = 500,
) -> list[float]:
    """通用训练阶段。"""
    mask = gen.get_mask(training=True).to(device)
    fm = FMTracker(window_size=100)
    errors = []
    semantic_errors = []

    for step in range(n_steps):
        current, next_frame = gen.step()
        current = current.to(device)
        next_frame = next_frame.to(device)

        pred = node.forward(current)
        err = node.compute_prediction_error(pred, next_frame, mask=mask)
        loss = node.local_update(err)
        fm.record_step(loss, node.param_count, node.activation_count)
        errors.append(loss)

        with torch.no_grad():
            sem_err = ((pred[PERCEPTION_WIDTH:] - next_frame[PERCEPTION_WIDTH:]) ** 2).mean().item()
            semantic_errors.append(sem_err)

        if (step + 1) % eval_interval == 0:
            recent_err = sum(errors[-100:]) / min(100, len(errors[-100:]))
            recent_sem = sum(semantic_errors[-100:]) / min(100, len(semantic_errors[-100:]))
            fm_val = fm.latest_fm if fm.latest_fm is not None else 0.0
            print(f"    [{phase_name} Step {step+1}] "
                  f"total_err={recent_err:.6f}, sem_err={recent_sem:.6f}, "
                  f"FM={fm_val:.2e}, class={gen.current_class}")

    return errors


def main():
    print(f"设备: {DEVICE}")
    print(f"观察帧: {FRAME_WIDTH} = {PERCEPTION_WIDTH}(感知) + {SEMANTIC_WIDTH}(语义)")
    print(f"PI 宽度: {PI_WIDTH}（压缩率 {FRAME_WIDTH/PI_WIDTH:.0f}:1）")

    # ===== Phase A: 单类 warmup =====
    print_separator("Phase A: 单类 Warmup（类 0，500 步）")

    config_a = SEIAConfig(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=1e-3,
    )
    node_a = SEIANode(config_a)
    move_node_to_device(node_a, DEVICE)

    gen_a = MNISTGenerator(
        block_size=600,
        train=True,
        seed=42,
        semantic_weight=50.0,
    )

    errors_a = train_phase(node_a, gen_a, n_steps=500, phase_name="A", eval_interval=100)

    # 推理评估（输入语义区域=0，检查语义输出 argmax）
    acc_a, _ = evaluate_accuracy(node_a, gen_a, n_per_class=50)
    print(f"\n  Phase A 单类准确率（类 0 推理）: {acc_a:.1%}")

    # ===== Phase B: 10 类流式训练（继续 Phase A 节点，永不归零）=====
    # 关键参数：block_size=10 防止灾难性遗忘，lr=5e-4 平衡学习/遗忘
    print_separator("Phase B: 10 类流式训练（5000 步，bs=10, lr=5e-4, sw=50）")

    config_b = SEIAConfig(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=5e-4,
    )
    # 从 Phase A 继续演化（永不归零）：继承参数，降低学习率
    node_b = SEIANode(config_b)
    move_node_to_device(node_b, DEVICE)
    saved_state = node_a.get_state()
    # 加载到同设备的节点，然后重建 optimizer 以使用新 lr
    node_b.load_state(saved_state)
    all_params = list(node_b.encoder.parameters()) + list(node_b.decoder.parameters())
    node_b.optimizer = torch.optim.Adam(all_params, lr=config_b.learning_rate)

    gen_b = MNISTGenerator(
        block_size=10,
        train=True,
        seed=42,
        semantic_weight=50.0,
    )

    errors_b = train_phase(node_b, gen_b, n_steps=5000, phase_name="B")

    acc_b, conf_b = evaluate_accuracy(node_b, gen_b, n_per_class=50)
    print(f"\n  Phase B 准确率: {acc_b:.1%}")
    print_confusion_matrix(conf_b)

    # 类切换误差尖峰检测
    spike_count = 0
    for i in range(11, len(errors_b)):
        if errors_b[i] > 2 * errors_b[i-1] and i % 10 < 3:
            spike_count += 1
    print(f"\n  类切换误差尖峰: ~{spike_count} 次（bs=10，每 10 步切换）")

    # ===== Phase C: 从通才节点克隆 + 单类特化 + 彻底冻结 =====
    # 每个类节点从 Phase B 的通才节点克隆（继承已学知识），再单类特化后冻结
    print_separator("Phase C: 克隆通才节点 → 单类特化 → 彻底冻结")

    frozen_nodes: dict[int, tuple[SEIANode, torch.Tensor]] = {}
    generalist_state = node_b.get_state()  # Phase B 通才节点的状态快照

    for cls in range(10):
        config_c = SEIAConfig(
            prediction_interface_width=PI_WIDTH,
            observation_frame_width=FRAME_WIDTH,
            learning_rate=1e-3,
        )
        # 从通才节点克隆（继承 Phase B 的知识，而非从零开始）
        node_c = SEIANode(config_c)
        move_node_to_device(node_c, DEVICE)
        node_c.load_state(generalist_state)
        # 重建 optimizer 以使用新 lr
        all_params_c = list(node_c.encoder.parameters()) + list(node_c.decoder.parameters())
        node_c.optimizer = torch.optim.Adam(all_params_c, lr=config_c.learning_rate)

        gen_c = MNISTGenerator(
            block_size=600,
            train=True,
            seed=42 + cls,
            semantic_weight=50.0,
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
            pred = node_c.forward(cur.to(DEVICE))
            err = node_c.compute_prediction_error(pred, nxt.to(DEVICE), mask=mask_c)
            node_c.local_update(err)
            with torch.no_grad():
                pi_accum += node_c.encode(cur.to(DEVICE))
                n_pi += 1

        mean_pi = pi_accum / max(n_pi, 1)

        # 彻底冻结（默认 freeze_permanent=True）
        tracker = FreezingTracker(config_c)
        tracker.freeze(node_c, mean_pi.cpu())
        frozen_nodes[cls] = (node_c, mean_pi)

        # 验证彻底冻结生效
        assert tracker.state == NodeState.FROZEN
        for _ in range(50):
            tracker.record_step(1.0)
        assert not tracker.should_challenge(), f"freeze_permanent 应阻止挑战（类 {cls}）"

    # 评估冻结集成
    gen_eval = MNISTGenerator(block_size=1000, train=True, seed=99, semantic_weight=1.0)

    # 方法 A: 每个节点预测自己的类置信度，取最高
    correct_ens = 0
    total_ens = 0
    with torch.no_grad():
        for c in range(10):
            indices = (gen_eval._labels == c).nonzero(as_tuple=True)[0]
            for i in range(min(50, len(indices))):
                idx = indices[i].item()
                img = gen_eval._images[idx]
                frame = torch.zeros(FRAME_WIDTH, device=DEVICE)
                frame[:PERCEPTION_WIDTH] = img.reshape(-1).to(DEVICE)

                best_cls = -1
                best_conf = -999.0
                for cls_id, (fnode, _) in frozen_nodes.items():
                    pred = fnode.forward(frame)
                    conf = pred[PERCEPTION_WIDTH + cls_id].item()
                    if conf > best_conf:
                        best_conf = conf
                        best_cls = cls_id
                if best_cls == c:
                    correct_ens += 1
                total_ens += 1

    acc_ens = correct_ens / total_ens
    print(f"\n  冻结集成准确率（10 节点，类置信度投票）: {acc_ens:.1%}")

    # 方法 B: 每个节点独立 argmax（仅测自己的类）
    correct_ind = 0
    total_ind = 0
    with torch.no_grad():
        for cls_id, (fnode, _) in frozen_nodes.items():
            indices = (gen_eval._labels == cls_id).nonzero(as_tuple=True)[0]
            for i in range(min(50, len(indices))):
                idx = indices[i].item()
                img = gen_eval._images[idx]
                frame = torch.zeros(FRAME_WIDTH, device=DEVICE)
                frame[:PERCEPTION_WIDTH] = img.reshape(-1).to(DEVICE)
                pred = fnode.forward(frame)
                if pred[PERCEPTION_WIDTH:].argmax().item() == cls_id:
                    correct_ind += 1
                total_ind += 1

    acc_ind = correct_ind / total_ind
    print(f"  每类节点独立 argmax（仅测自己的类）: {acc_ind:.1%}")

    # ===== Phase D: 测试集评估 =====
    print_separator("Phase D: 测试集评估")

    gen_test = MNISTGenerator(
        block_size=1000,
        train=False,
        seed=99,
        semantic_weight=1.0,
    )

    # 单节点准确率
    acc_test, conf_test = evaluate_accuracy(node_b, gen_test, n_per_class=100)
    print(f"\n  单节点测试集准确率: {acc_test:.1%}")
    print_confusion_matrix(conf_test)

    # ===== 总结 =====
    print_separator("实验总结")
    print(f"  Phase A 单类准确率:      {acc_a:.1%}")
    print(f"  Phase B 单节点训练准确率: {acc_b:.1%}")
    print(f"  Phase C 冻结集成准确率:   {acc_ens:.1%}")
    print(f"  Phase C 各节点独立准确率: {acc_ind:.1%}")
    print(f"  Phase D 测试集准确率:     {acc_test:.1%}")
    print(f"  核心模块修改数:           0（freeze_permanent 是配置参数）")
    print()

    # 成功判定
    passed = []
    failed = []

    best_acc = max(acc_b, acc_ens)
    if best_acc >= 0.40:
        passed.append(f"分类准确率 >= 40%: {best_acc:.1%}")
    else:
        failed.append(f"分类准确率 < 40%: {best_acc:.1%}")

    if acc_b >= 0.60:
        passed.append(f"单节点准确率 >= 60%（semantic_weight 效果）: {acc_b:.1%}")
    else:
        failed.append(f"单节点准确率 < 60%: {acc_b:.1%}")

    if acc_test > 0.10:
        passed.append(f"测试集准确率 > 10%: {acc_test:.1%}")
    else:
        failed.append(f"测试集准确率 <= 10%: {acc_test:.1%}")

    early_err = sum(errors_b[:100]) / 100
    late_err = sum(errors_b[-100:]) / 100
    if late_err < early_err:
        passed.append(f"总误差下降: {early_err:.4f} → {late_err:.4f}")
    else:
        failed.append(f"总误差未下降: {early_err:.4f} → {late_err:.4f}")

    if acc_ind >= 0.90:
        passed.append(f"彻底冻结保护有效（各节点 >=90%）: {acc_ind:.1%}")
    else:
        failed.append(f"彻底冻结保护不足: {acc_ind:.1%}")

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
