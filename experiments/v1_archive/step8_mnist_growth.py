"""
Step 8 实验：MNIST 持续生长（节点热身训练）。

验证单种子在 MNIST 上持续生长的效果：
  种子节点 → 收集数据 → warmup 热身+冻结
  → 继续训练（冻结节点仍产生预测）
  → 误差平台 → 纵向分裂 → 子代 warmup 热身+冻结
  → 重复...

输出准确率和 loss 曲线，保存到 results/ 目录。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step8_mnist_growth.py'
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.vertical import VerticalChain
from src.warmup import InputSnapshotBuffer, node_warmup

# ===== 实验参数 =====

PERCEPTION_WIDTH = 784
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 794
PI_WIDTH = 8

TOTAL_STEPS = 15000
EVAL_INTERVAL = 500
WARMUP_BUFFER_FILL = 100  # 初始数据收集步数
MAX_NODES = 20             # 节点上限

# 训练中收敛检测（保守策略：充分训练后才冻结）
CONVERGENCE_WINDOW = 2000      # 长窗口：前 1000 步 vs 后 1000 步
CONVERGENCE_THRESHOLD = 0.03   # loss 变化率 < 3%（长窗口下已经很严格）
CONVERGENCE_CHECK_INTERVAL = 200  # 每 200 步检查一次
MIN_STEPS_BEFORE_FREEZE = 2000  # 至少训练 2000 步才考虑冻结

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def move_node_to_device(node: SEIANode, device: torch.device) -> None:
    """将节点移动到指定设备。"""
    node.encoder = node.encoder.to(device)
    node.decoder = node.decoder.to(device)


def evaluate_accuracy(
    node: SEIANode,
    gen: MNISTGenerator,
    n_per_class: int = 50,
    device: torch.device = DEVICE,
) -> float:
    """评估分类准确率。"""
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
                if pred_class == c:
                    correct += 1
                total += 1
    return correct / total if total > 0 else 0.0


def evaluate_chain_accuracy(
    chain: VerticalChain,
    gen: MNISTGenerator,
    n_per_class: int = 50,
    device: torch.device = DEVICE,
) -> float:
    """评估纵向链的分类准确率。"""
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
                if chain.depth == 1:
                    pred = chain.mother.forward(frame)
                else:
                    pred, _, _ = chain.forward_chain(frame)
                pred_class = pred[PERCEPTION_WIDTH:].argmax().item()
                if pred_class == c:
                    correct += 1
                total += 1
    return correct / total if total > 0 else 0.0


def convert_to_pi_space(
    snapshot: list[tuple[torch.Tensor, torch.Tensor]],
    mother: SEIANode,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """将帧对转换到 PI 空间（供纵向子代热身用）。"""
    pi_snapshot = []
    with torch.no_grad():
        for current, next_frame in snapshot:
            pi_current = mother.encode(current)
            pi_next = mother.encode(next_frame)
            pi_snapshot.append((pi_current.detach().clone(), pi_next.detach().clone()))
    return pi_snapshot


def main():
    start_time = time.time()
    print(f"设备: {DEVICE}")
    print(f"观察帧: {FRAME_WIDTH} = {PERCEPTION_WIDTH}(感知) + {SEMANTIC_WIDTH}(语义)")
    print(f"PI 宽度: {PI_WIDTH}（压缩率 {FRAME_WIDTH/PI_WIDTH:.0f}:1）")
    print(f"总步数: {TOTAL_STEPS}，热身数据收集: {WARMUP_BUFFER_FILL}")

    # ===== 配置 =====
    config = SEIAConfig(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=5e-4,
        warmup_enabled=True,
        warmup_buffer_size=WARMUP_BUFFER_FILL,
        warmup_max_steps=200,
        warmup_mask_ratio=0.3,
        warmup_convergence_window=30,
        warmup_convergence_threshold=1e-4,
        # 分裂参数
        vertical_split_alpha=1e-4,
        vertical_split_patience=50,
        # 冻结参数
        freeze_permanent=True,
    )

    # ===== 数据生成器 =====
    gen = MNISTGenerator(
        block_size=10,
        train=True,
        seed=42,
        semantic_weight=50.0,
    )

    # ===== 种子节点 =====
    seed_node = SEIANode(config)
    move_node_to_device(seed_node, DEVICE)

    # 纵向链
    chain = VerticalChain(seed_node, config)
    fm_tracker = FMTracker(window_size=config.fm_window_size)
    bif_trigger = BifurcationTrigger(config)

    # 输入快照缓冲区
    snapshot_buffer = InputSnapshotBuffer(config.warmup_buffer_size)

    # 训练掩码
    train_mask = gen.get_mask(training=True).to(DEVICE)

    # 追踪数据
    loss_curve: list[tuple[int, float]] = []
    semantic_loss_curve: list[tuple[int, float]] = []
    accuracy_curve: list[tuple[int, float]] = []
    split_events: list[int] = []  # 分裂发生的步数
    freeze_events: list[int] = []  # 冻结发生的步数
    warmup_events: list[tuple[int, str, int, bool]] = []  # (step, who, warmup_steps, frozen)

    # 节点冻结状态追踪
    mother_frozen = False
    # 每个子代的冻结状态
    children_frozen: list[bool] = []
    # 当前活跃节点的训练 loss 历史（用于收敛检测）
    active_node_losses: list[float] = []

    # ===== 阶段 1：收集初始数据 =====
    print(f"\n{'='*60}")
    print(f"  阶段 1：收集初始数据（{WARMUP_BUFFER_FILL} 步）")
    print(f"{'='*60}")

    for step in range(WARMUP_BUFFER_FILL):
        current, next_frame = gen.step()
        current = current.to(DEVICE)
        next_frame = next_frame.to(DEVICE)
        snapshot_buffer.record(current, next_frame)

    print(f"  缓冲区: {snapshot_buffer.size} 帧对")

    # ===== 阶段 1.5：种子节点热身 =====
    print(f"\n{'='*60}")
    print(f"  阶段 1.5：种子节点热身")
    print(f"{'='*60}")

    snapshot = snapshot_buffer.get_snapshot()
    warmup_losses, seed_frozen = node_warmup(seed_node, snapshot, config, mask=train_mask)
    warmup_events.append((0, "seed", len(warmup_losses), seed_frozen))
    mother_frozen = seed_frozen

    print(f"  热身步数: {len(warmup_losses)}")
    if warmup_losses:
        print(f"  热身 loss: {warmup_losses[0]:.6f} → {warmup_losses[-1]:.6f}")
    print(f"  冻结: {seed_frozen}")

    if seed_frozen:
        freeze_events.append(0)
        # 种子冻结后立即分裂，否则没有活跃节点
        child = chain.add_child()
        move_node_to_device(child, DEVICE)
        conn = chain.connections[-1]
        conn.prediction_head = conn.prediction_head.to(DEVICE)
        conn.scale = torch.nn.Parameter(conn.scale.to(DEVICE))
        children_frozen.append(False)
        node_count += 1
        split_events.append(0)
        print(f"  种子冻结 → 立即分裂，节点数={node_count}")

    # 热身后评估
    acc0 = evaluate_accuracy(seed_node, gen, device=DEVICE)
    accuracy_curve.append((0, acc0))
    print(f"  热身后准确率: {acc0:.1%}")

    # ===== 阶段 2：持续训练 + 生长 =====
    node_count = 1  # 总节点数（母体 + 所有子代）
    print(f"\n{'='*60}")
    print(f"  阶段 2：持续训练 + 生长（{TOTAL_STEPS} 步）")
    print(f"{'='*60}")

    recent_losses: list[float] = []
    recent_sem_losses: list[float] = []

    def check_convergence(loss_history: list[float], min_len: int) -> bool:
        """窗口化收敛检测：前半 vs 后半 loss 变化率 < 阈值。"""
        if len(loss_history) < max(CONVERGENCE_WINDOW, min_len):
            return False
        window = loss_history[-CONVERGENCE_WINDOW:]
        half = CONVERGENCE_WINDOW // 2
        first_mean = sum(window[:half]) / half
        second_mean = sum(window[half:]) / (CONVERGENCE_WINDOW - half)
        change_rate = abs(second_mean - first_mean) / (first_mean + 1e-10)
        return change_rate < CONVERGENCE_THRESHOLD

    def freeze_node_params(node: SEIANode) -> None:
        """冻结节点参数。"""
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = False

    def has_active_node() -> bool:
        """检查是否还有活跃（未冻结）的节点。"""
        if not mother_frozen:
            return True
        return any(not f for f in children_frozen)

    for step in range(TOTAL_STEPS):
        current, next_frame = gen.step()
        current = current.to(DEVICE)
        next_frame = next_frame.to(DEVICE)
        snapshot_buffer.record(current, next_frame)

        # 链式前向传播
        if chain.depth == 1:
            pred = seed_node.forward(current)
            err = seed_node.compute_prediction_error(pred, next_frame, mask=train_mask)
            if not mother_frozen:
                loss = seed_node.local_update(err)
            else:
                loss = err.item()
            pi = seed_node.encode(current)
        else:
            pred, z_eff, v_errors = chain.forward_chain(current)
            err = seed_node.compute_prediction_error(pred, next_frame, mask=train_mask)

            # 母体更新（如未冻结）
            if not mother_frozen:
                loss = seed_node.local_update(err)
            else:
                loss = err.item()

            # 子代更新（如未冻结）
            for i, child in enumerate(chain.children):
                if not children_frozen[i] and i < len(v_errors):
                    child.local_update(v_errors[i])

            pi = z_eff

        recent_losses.append(loss)
        active_node_losses.append(loss)
        recent_sem_losses.append(
            ((pred[PERCEPTION_WIDTH:] - next_frame[PERCEPTION_WIDTH:]) ** 2).mean().item()
        )

        # FM 追踪
        total_params = seed_node.param_count + sum(c.param_count for c in chain.children)
        total_act = seed_node.activation_count + sum(c.activation_count for c in chain.children)
        fm_tracker.record_step(loss, total_params, total_act)

        # 收敛检测 → 冻结 → 分裂（每 CONVERGENCE_CHECK_INTERVAL 步检查）
        if (step + 1) % CONVERGENCE_CHECK_INTERVAL == 0 and has_active_node() and node_count < MAX_NODES:
            if check_convergence(active_node_losses, MIN_STEPS_BEFORE_FREEZE):
                # 找到最深层的活跃节点并冻结
                frozen_who = None
                if chain.children and not all(children_frozen):
                    # 冻结最深层活跃子代
                    for i in range(len(chain.children) - 1, -1, -1):
                        if not children_frozen[i]:
                            freeze_node_params(chain.children[i])
                            children_frozen[i] = True
                            frozen_who = f"child_{i}"
                            break
                elif not mother_frozen:
                    freeze_node_params(seed_node)
                    mother_frozen = True
                    frozen_who = "mother"

                if frozen_who:
                    freeze_events.append(step)
                    active_node_losses.clear()  # 重置收敛追踪
                    print(f"    [Step {step}] 收敛冻结: {frozen_who}，"
                          f"节点数={node_count}，活跃={sum(1 for f in [not mother_frozen] + [not cf for cf in children_frozen] if f)}")

                    # 冻结后分裂：创建新子代
                    child = chain.add_child()
                    move_node_to_device(child, DEVICE)
                    # 纵向连接也需要移到同一设备
                    conn = chain.connections[-1]
                    conn.prediction_head = conn.prediction_head.to(DEVICE)
                    conn.scale = torch.nn.Parameter(conn.scale.to(DEVICE))
                    children_frozen.append(False)
                    node_count += 1
                    split_events.append(step)
                    print(f"    [Step {step}] 纵向分裂！链深度={chain.depth}，节点数={node_count}")

                    # 子代热身
                    pi_snapshot = convert_to_pi_space(
                        snapshot_buffer.get_snapshot(), seed_node
                    )
                    child_warmup_losses, child_warmup_frozen = node_warmup(child, pi_snapshot, config)
                    warmup_events.append((step, f"child_{len(chain.children)-1}", len(child_warmup_losses), child_warmup_frozen))
                    if child_warmup_frozen:
                        children_frozen[-1] = True
                        freeze_events.append(step)
                    print(f"    子代热身: {len(child_warmup_losses)} 步, 冻结={child_warmup_frozen}")

                    # 如果子代热身后也冻结了（全部节点冻结），立即再分裂
                    if child_warmup_frozen and not has_active_node() and node_count < MAX_NODES:
                        child2 = chain.add_child()
                        move_node_to_device(child2, DEVICE)
                        conn2 = chain.connections[-1]
                        conn2.prediction_head = conn2.prediction_head.to(DEVICE)
                        conn2.scale = torch.nn.Parameter(conn2.scale.to(DEVICE))
                        children_frozen.append(False)
                        node_count += 1
                        split_events.append(step)
                        print(f"    [Step {step}] 子代秒冻，再分裂！链深度={chain.depth}，节点数={node_count}")
                        # 不对这个新子代做热身，让它在后续训练循环中学习

        # 定期评估
        if (step + 1) % EVAL_INTERVAL == 0:
            avg_loss = sum(recent_losses[-100:]) / min(100, len(recent_losses))
            avg_sem = sum(recent_sem_losses[-100:]) / min(100, len(recent_sem_losses))
            loss_curve.append((step + 1, avg_loss))
            semantic_loss_curve.append((step + 1, avg_sem))

            acc = evaluate_chain_accuracy(chain, gen, device=DEVICE)
            accuracy_curve.append((step + 1, acc))

            n_active = sum(1 for f in [not mother_frozen] + [not cf for cf in children_frozen] if f)
            fm_val = fm_tracker.latest_fm if fm_tracker.latest_fm is not None else 0.0
            print(f"    [Step {step+1}] loss={avg_loss:.6f}, sem={avg_sem:.6f}, "
                  f"acc={acc:.1%}, nodes={node_count}, active={n_active}, "
                  f"depth={chain.depth}, FM={fm_val:.2e}")

    # ===== 输出结果 =====
    elapsed = time.time() - start_time

    print(f"\n{'='*60}")
    print(f"  实验结果")
    print(f"{'='*60}")

    final_acc = accuracy_curve[-1][1] if accuracy_curve else 0.0
    n_active = sum(1 for f in [not mother_frozen] + [not cf for cf in children_frozen] if f)
    print(f"  最终准确率: {final_acc:.1%}")
    print(f"  节点总数: {node_count}（活跃={n_active}，冻结={node_count - n_active}）")
    print(f"  链深度: {chain.depth}")
    print(f"  分裂事件: {len(split_events)} 次 at steps {split_events}")
    print(f"  冻结事件: {len(freeze_events)} 次 at steps {freeze_events}")
    print(f"  热身记录:")
    for evt in warmup_events:
        print(f"    step={evt[0]}, node={evt[1]}, warmup_steps={evt[2]}, frozen={evt[3]}")
    print(f"  耗时: {elapsed:.1f}s")

    if recent_losses:
        early_loss = sum(recent_losses[:100]) / min(100, len(recent_losses))
        late_loss = sum(recent_losses[-100:]) / min(100, len(recent_losses))
        print(f"  Loss 趋势: {early_loss:.6f} → {late_loss:.6f}")

    # ===== 保存曲线 =====
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        os.makedirs("results", exist_ok=True)

        fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)

        # 准确率曲线
        ax1 = axes[0]
        if accuracy_curve:
            steps_acc, accs = zip(*accuracy_curve)
            ax1.plot(steps_acc, accs, "b-o", markersize=3, label="accuracy")
        for s in split_events:
            ax1.axvline(x=s, color="red", linestyle="--", alpha=0.5, label="split" if s == split_events[0] else "")
        for s in freeze_events:
            ax1.axvline(x=s, color="blue", linestyle=":", alpha=0.5, label="freeze" if s == freeze_events[0] else "")
        ax1.set_ylabel("Accuracy")
        ax1.set_title("MNIST Continuous Growth: Accuracy")
        ax1.legend(loc="lower right")
        ax1.grid(True, alpha=0.3)

        # Loss 曲线
        ax2 = axes[1]
        if loss_curve:
            steps_loss, losses = zip(*loss_curve)
            ax2.plot(steps_loss, losses, "r-o", markersize=3, label="total loss")
        if semantic_loss_curve:
            steps_sem, sem_losses = zip(*semantic_loss_curve)
            ax2.plot(steps_sem, sem_losses, "g-s", markersize=3, label="semantic loss")
        for s in split_events:
            ax2.axvline(x=s, color="red", linestyle="--", alpha=0.5)
        for s in freeze_events:
            ax2.axvline(x=s, color="blue", linestyle=":", alpha=0.5)
        ax2.set_xlabel("Step")
        ax2.set_ylabel("Loss")
        ax2.set_title("MNIST Continuous Growth: Loss")
        ax2.legend(loc="upper right")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        fig_path = "results/mnist_growth_curves.png"
        plt.savefig(fig_path, dpi=150)
        plt.close()
        print(f"\n  曲线已保存: {fig_path}")
    except ImportError:
        print("\n  matplotlib 未安装，跳过曲线保存")

    # ===== 节点架构图 =====
    try:
        import graphviz

        dot = graphviz.Digraph(
            "chain",
            format="png",
            graph_attr={
                "rankdir": "TB",
                "bgcolor": "white",
                "fontsize": "14",
                "label": f"Vertical Chain (depth={chain.depth}, nodes={node_count})",
                "labelloc": "t",
                "dpi": "150",
            },
            node_attr={"fontsize": "11", "fontname": "monospace"},
            edge_attr={"fontsize": "9"},
        )

        # 输入帧
        dot.node("input", f"Observation Frame\n{FRAME_WIDTH}d\n(784 pixel + 10 label)",
                 shape="parallelogram", style="filled", fillcolor="#E8F5E9")

        # 母体节点
        m_enc_shape = f"{FRAME_WIDTH}→{PI_WIDTH}"
        m_dec_shape = f"{PI_WIDTH}→{FRAME_WIDTH}"
        m_params = seed_node.param_count
        m_status = "FROZEN" if mother_frozen else "ACTIVE"
        m_color = "#BBDEFB" if mother_frozen else "#C8E6C9"
        dot.node("mother",
                 f"Mother Node\n"
                 f"enc: Linear({m_enc_shape})+Tanh\n"
                 f"dec: Linear({m_dec_shape})\n"
                 f"PI: {PI_WIDTH}d | params: {m_params}\n"
                 f"[{m_status}]",
                 shape="box", style="filled,rounded", fillcolor=m_color)
        dot.edge("input", "mother", label="794d")

        prev_node_id = "mother"
        # 子代节点
        for i, child in enumerate(chain.children):
            c_params = child.param_count
            is_frozen = children_frozen[i] if i < len(children_frozen) else False
            c_status = "FROZEN" if is_frozen else "ACTIVE"
            c_color = "#BBDEFB" if is_frozen else "#C8E6C9"
            c_enc_shape = f"{PI_WIDTH}→{PI_WIDTH}"
            c_dec_shape = f"{PI_WIDTH}→{PI_WIDTH}"
            node_id = f"child_{i}"
            dot.node(node_id,
                     f"Child {i}\n"
                     f"enc: Linear({c_enc_shape})+Tanh\n"
                     f"dec: Linear({c_dec_shape})\n"
                     f"PI: {PI_WIDTH}d | params: {c_params}\n"
                     f"[{c_status}]",
                     shape="box", style="filled,rounded", fillcolor=c_color)

            # 纵向连接
            conn = chain.connections[i]
            scale_val = conn.scale.item()
            dot.edge(prev_node_id, node_id,
                     label=f"VertConn\nscale={scale_val:.4f}",
                     color="#1565C0", style="bold")
            # 误差回传
            dot.edge(node_id, prev_node_id,
                     label="pred_error",
                     color="#E53935", style="dashed")
            prev_node_id = node_id

        # 输出
        dot.node("output", f"Prediction\n{FRAME_WIDTH}d",
                 shape="parallelogram", style="filled", fillcolor="#FFF9C4")
        dot.edge("mother", "output", label=f"decode {PI_WIDTH}→{FRAME_WIDTH}")

        # 图例
        with dot.subgraph(name="cluster_legend") as leg:
            leg.attr(label="Legend", style="dashed", color="gray")
            leg.node("leg_active", "ACTIVE", shape="box", style="filled,rounded", fillcolor="#C8E6C9")
            leg.node("leg_frozen", "FROZEN", shape="box", style="filled,rounded", fillcolor="#BBDEFB")

        arch_path = "results/mnist_growth_architecture"
        dot.render(arch_path, cleanup=True)
        print(f"  架构图已保存: {arch_path}.png")
    except Exception as e:
        print(f"\n  架构图生成失败: {e}")

    # ===== 成功判定 =====
    print(f"\n{'='*60}")
    print(f"  判定")
    print(f"{'='*60}")

    passed = []
    failed = []

    if final_acc >= 0.10:
        passed.append(f"最终准确率 >= 10%: {final_acc:.1%}")
    else:
        failed.append(f"最终准确率 < 10%: {final_acc:.1%}")

    if warmup_events:
        passed.append(f"热身流程执行: {len(warmup_events)} 次")
    else:
        failed.append("热身流程未执行")

    if recent_losses:
        early = sum(recent_losses[:100]) / min(100, len(recent_losses))
        late = sum(recent_losses[-100:]) / min(100, len(recent_losses))
        if late <= early:
            passed.append(f"Loss 下降: {early:.6f} → {late:.6f}")
        else:
            failed.append(f"Loss 未下降: {early:.6f} → {late:.6f}")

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
