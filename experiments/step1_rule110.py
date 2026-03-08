"""
Step 1 实验：Rule 110 横向分裂与双节点协作预测。

单节点在 Rule 110 上训练 → 横向分裂触发 → 双节点通过横向连接协作预测。
成功标准：横向分裂触发、双节点全局误差 < 单节点最终误差、alpha 被学习。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step1_rule110.py'
"""
import os
import sys
import json
from datetime import datetime

import torch

# 确保项目根目录在路径中
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import Rule110Generator
from src.fm import FMTracker
from src.topology import Topology
from src.lateral import LateralConnection
from src.bifurcation import BifurcationTrigger

# 实验参数
RULE110_WIDTH = 32       # Rule 110 总宽度，32/16=2 个节点位置
WARMUP_STEPS = 200       # warmup 期，让节点先基本收敛再检查分裂
MAX_STEPS = 1500         # 最大训练步数
EVAL_STEPS = 50          # 评估步数


def run_experiment(seed: int = 42) -> dict:
    """运行 Step 1 实验。"""
    torch.manual_seed(seed)

    config = SEIAConfig(max_steps=MAX_STEPS)
    gen = Rule110Generator(width=RULE110_WIDTH)
    topo = Topology(config, total_width=RULE110_WIDTH)

    # 初始：position 0 的单节点
    slot_0 = topo.add_node(0)
    node_a = slot_0.node
    bif = BifurcationTrigger(config)

    print("=== SEIA Step 1: Rule 110 横向分裂 ===")
    print(f"Rule 110 宽度: {RULE110_WIDTH}")
    print(f"观察帧宽度: {config.observation_frame_width}")
    print(f"预测接口宽度: {config.prediction_interface_width}")
    print(f"Warmup: {WARMUP_STEPS} 步 | 最大: {MAX_STEPS} 步")
    print(f"随机种子: {seed}")
    print()

    # 训练记录
    errors_a, errors_b = [], []
    lat_errors_a, lat_errors_b = [], []
    fm_history_a, fm_history_b = [], []
    pi_variances = []
    alpha_history_a, alpha_history_b = [], []

    split_step = None
    single_node_final_error = None
    node_b = None
    slot_1 = None
    conn = None
    lat_optimizer = None

    print("--- Phase A: 单节点训练 ---")

    for t in range(MAX_STEPS):
        # 获取输入视野（各节点看各自区域）
        view_a = gen.get_view(0, config.observation_frame_width)
        if node_b is not None:
            view_b = gen.get_view(1, config.observation_frame_width)

        # 推进 Rule 110
        gen.step()

        # 获取目标视野
        target_a = gen.get_view(0, config.observation_frame_width)
        if node_b is not None:
            target_b = gen.get_view(1, config.observation_frame_width)

        if node_b is None:
            # === Phase A: 单节点 ===
            pred_a = node_a.forward(view_a)
            err_a = node_a.compute_prediction_error(pred_a, target_a)
            loss_a = node_a.local_update(err_a)

            fm_a = slot_0.fm_tracker.record_step(
                loss_a, node_a.param_count, node_a.activation_count
            )
            errors_a.append(loss_a)
            fm_history_a.append(fm_a)

            # PI 方差监控（分裂触发信号）
            with torch.no_grad():
                pi = node_a.encode(view_a)
            bif.record_step(loss_a, pi)
            pi_var = bif.compute_pi_variance()
            pi_variances.append(pi_var)

            if (t + 1) % 100 == 0:
                print(
                    f"步 {t+1:4d}/{MAX_STEPS} | "
                    f"error_a: {loss_a:.6f} | "
                    f"PI_var: {pi_var:.6f} | "
                    f"FM_a: {fm_a:.2e}"
                )

            # 纵向分裂检测（仅记录，Step 1 聚焦横向）
            if bif.should_split_vertical():
                print(f"  [步 {t+1}] 纵向分裂条件满足（仅记录）")
                bif.reset_plateau()

            # 横向分裂检测（warmup 后生效）
            if t >= WARMUP_STEPS and bif.should_split_horizontal():
                split_step = t + 1
                single_node_final_error = loss_a
                print(f"\n*** 横向分裂触发于步 {split_step}! ***")
                print(f"    PI 方差: {pi_var:.6f} > 阈值 {config.horizontal_split_beta}")

                # 执行分裂
                empty = topo.get_empty_neighbors(0)
                if empty:
                    child_pos = empty[0]
                    slot_1 = topo.add_node_from_parent(child_pos, node_a)
                    node_b = slot_1.node
                    conn = topo.connect_lateral(0, child_pos)
                    lat_optimizer = torch.optim.Adam(
                        conn.parameters(), lr=config.learning_rate
                    )
                    print(f"    子代位置: {child_pos}")
                    print(f"    拓扑: {topo.node_count} 节点, 连接 0↔{child_pos}")
                    print(f"\n--- Phase B: 双节点协作训练 ---")

        else:
            # === Phase B: 双节点协作 ===
            # 编码
            z_a = node_a.encode(view_a)
            z_b = node_b.encode(view_b)

            # 横向交换融合
            z_a_f, z_b_f, lat_err_a, lat_err_b = conn.exchange_and_fuse(z_a, z_b)

            # 解码
            pred_a = node_a.decode(z_a_f)
            pred_b = node_b.decode(z_b_f)

            # 主误差
            err_a = node_a.compute_prediction_error(pred_a, target_a)
            err_b = node_b.compute_prediction_error(pred_b, target_b)

            # Combined backward（各 optimizer 只更新自己的参数）
            total_loss = err_a + err_b + lat_err_a + lat_err_b
            node_a.optimizer.zero_grad()
            node_b.optimizer.zero_grad()
            lat_optimizer.zero_grad()
            total_loss.backward()
            node_a.optimizer.step()
            node_b.optimizer.step()
            lat_optimizer.step()

            loss_a = err_a.item()
            loss_b = err_b.item()

            fm_a = slot_0.fm_tracker.record_step(
                loss_a, node_a.param_count, node_a.activation_count
            )
            fm_b = slot_1.fm_tracker.record_step(
                loss_b, node_b.param_count, node_b.activation_count
            )

            errors_a.append(loss_a)
            errors_b.append(loss_b)
            lat_errors_a.append(lat_err_a.item())
            lat_errors_b.append(lat_err_b.item())
            fm_history_a.append(fm_a)
            fm_history_b.append(fm_b)
            alpha_history_a.append(conn.alpha_a.item())
            alpha_history_b.append(conn.alpha_b.item())

            if (t + 1) % 100 == 0:
                print(
                    f"步 {t+1:4d}/{MAX_STEPS} | "
                    f"err_a: {loss_a:.6f} err_b: {loss_b:.6f} | "
                    f"lat: {lat_err_a.item():.6f}/{lat_err_b.item():.6f} | "
                    f"α: {conn.alpha_a.item():.4f}/{conn.alpha_b.item():.4f}"
                )

    # === 评估 ===
    eval_result = evaluate_dual_node(gen, config, node_a, node_b, conn)

    # === 汇总 ===
    print("\n=== 实验结果 ===")
    print(f"横向分裂: {'步 ' + str(split_step) if split_step else '未触发'}")

    if split_step:
        print(f"单节点最终误差（分裂时）: {single_node_final_error:.6f}")
        print(f"双节点最终误差 A/B: {errors_a[-1]:.6f} / {errors_b[-1]:.6f}")
        print(f"融合评估误差: {eval_result['fused_avg']:.6f}")
        print(f"独立评估误差: {eval_result['independent_avg']:.6f}")
        print(f"融合改善: {eval_result['fusion_improvement']:.2%}")
        print(f"Alpha 最终: α_a={alpha_history_a[-1]:.4f}, α_b={alpha_history_b[-1]:.4f}")
        print(f"Alpha 变化: "
              f"Δα_a={abs(alpha_history_a[-1] - config.lateral_alpha_init):.4f}, "
              f"Δα_b={abs(alpha_history_b[-1] - config.lateral_alpha_init):.4f}")
        print(f"FM 最终: A={fm_history_a[-1]:.2e}, B={fm_history_b[-1]:.2e}")

        # 成功标准检查
        split_ok = split_step is not None
        dual_better = (errors_a[-1] + errors_b[-1]) / 2 < single_node_final_error
        fusion_better = eval_result['fused_avg'] < eval_result['independent_avg']
        alpha_changed = (
            abs(alpha_history_a[-1] - config.lateral_alpha_init) > 1e-4 or
            abs(alpha_history_b[-1] - config.lateral_alpha_init) > 1e-4
        )

        print()
        print(f"横向分裂触发: {'通过' if split_ok else '未通过'}")
        print(f"双节点优于单节点: {'通过' if dual_better else '未通过'}")
        print(f"融合优于独立: {'通过' if fusion_better else '未通过'}")
        print(f"Alpha 被学习: {'通过' if alpha_changed else '未通过'}")
        passed = split_ok and dual_better and fusion_better and alpha_changed
    else:
        print(f"单节点最终误差: {errors_a[-1]:.6f}")
        passed = False

    return {
        "config": {
            "rule110_width": RULE110_WIDTH,
            "observation_frame_width": config.observation_frame_width,
            "prediction_interface_width": config.prediction_interface_width,
            "warmup_steps": WARMUP_STEPS,
            "max_steps": MAX_STEPS,
            "learning_rate": config.learning_rate,
            "seed": seed,
        },
        "results": {
            "passed": passed,
            "split_step": split_step,
            "single_node_final_error": single_node_final_error,
            "final_error_a": errors_a[-1],
            "final_error_b": errors_b[-1] if errors_b else None,
            "final_fm_a": fm_history_a[-1] if fm_history_a else 0.0,
            "final_fm_b": fm_history_b[-1] if fm_history_b else 0.0,
            "final_alpha_a": alpha_history_a[-1] if alpha_history_a else None,
            "final_alpha_b": alpha_history_b[-1] if alpha_history_b else None,
            "eval_fused_avg": eval_result['fused_avg'],
            "eval_independent_avg": eval_result['independent_avg'],
            "node_count": topo.node_count,
        },
        "history": {
            "errors_a": errors_a,
            "errors_b": errors_b,
            "lateral_errors_a": lat_errors_a,
            "lateral_errors_b": lat_errors_b,
            "fm_a": fm_history_a,
            "fm_b": fm_history_b,
            "pi_variances": pi_variances,
            "alpha_a": alpha_history_a,
            "alpha_b": alpha_history_b,
        },
        "nodes": {
            "node_a": node_a,
            "node_b": node_b,
            "conn": conn,
        },
    }


def evaluate_dual_node(
    gen: Rule110Generator,
    config: SEIAConfig,
    node_a: SEIANode,
    node_b: SEIANode | None,
    conn: LateralConnection | None,
) -> dict:
    """评估：重置 Rule 110，对比融合 vs 独立预测误差。"""
    gen.reset()
    fused_errors, independent_errors = [], []

    if node_b is None or conn is None:
        # 无分裂，只评估单节点
        with torch.no_grad():
            for _ in range(EVAL_STEPS):
                view_a = gen.get_view(0, config.observation_frame_width)
                gen.step()
                target_a = gen.get_view(0, config.observation_frame_width)
                pred_a = node_a.forward(view_a)
                err = node_a.compute_prediction_error(pred_a, target_a).item()
                fused_errors.append(err)
                independent_errors.append(err)
    else:
        with torch.no_grad():
            for _ in range(EVAL_STEPS):
                view_a = gen.get_view(0, config.observation_frame_width)
                view_b = gen.get_view(1, config.observation_frame_width)
                gen.step()
                target_a = gen.get_view(0, config.observation_frame_width)
                target_b = gen.get_view(1, config.observation_frame_width)

                z_a = node_a.encode(view_a)
                z_b = node_b.encode(view_b)

                # 融合预测
                z_a_f, z_b_f, _, _ = conn.exchange_and_fuse(z_a, z_b)
                pred_a_f = node_a.decode(z_a_f)
                pred_b_f = node_b.decode(z_b_f)
                err_fused = (
                    node_a.compute_prediction_error(pred_a_f, target_a).item()
                    + node_b.compute_prediction_error(pred_b_f, target_b).item()
                ) / 2
                fused_errors.append(err_fused)

                # 独立预测（不用横向融合）
                pred_a_i = node_a.decode(z_a)
                pred_b_i = node_b.decode(z_b)
                err_indep = (
                    node_a.compute_prediction_error(pred_a_i, target_a).item()
                    + node_b.compute_prediction_error(pred_b_i, target_b).item()
                ) / 2
                independent_errors.append(err_indep)

    fused_avg = sum(fused_errors) / len(fused_errors)
    indep_avg = sum(independent_errors) / len(independent_errors)
    improvement = (indep_avg - fused_avg) / indep_avg if indep_avg > 0 else 0.0

    print(f"\n--- 评估（{EVAL_STEPS} 步） ---")
    print(f"融合平均误差: {fused_avg:.6f}")
    print(f"独立平均误差: {indep_avg:.6f}")
    print(f"融合改善: {improvement:.2%}")

    return {
        "fused_avg": fused_avg,
        "independent_avg": indep_avg,
        "fusion_improvement": improvement,
        "fused_errors": fused_errors,
        "independent_errors": independent_errors,
    }


def save_results(experiment: dict, checkpoint_dir: str = "data/checkpoints"):
    """保存实验结果和 checkpoint。"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存节点 checkpoint（永不归零，详见 spec §16）
    nodes = experiment["nodes"]
    states = {"node_a": nodes["node_a"].get_state()}
    if nodes["node_b"] is not None:
        states["node_b"] = nodes["node_b"].get_state()
    if nodes["conn"] is not None:
        # 保存横向连接参数
        conn = nodes["conn"]
        states["lateral"] = {
            "head_a_to_b": conn.head_a_to_b.state_dict(),
            "head_b_to_a": conn.head_b_to_a.state_dict(),
            "alpha_a": conn.alpha_a.item(),
            "alpha_b": conn.alpha_b.item(),
        }

    checkpoint_path = os.path.join(checkpoint_dir, f"step1_{timestamp}.pt")
    torch.save(states, checkpoint_path)
    print(f"\nCheckpoint 保存: {checkpoint_path}")

    # 保存实验日志
    log = {
        "timestamp": timestamp,
        "config": experiment["config"],
        "results": experiment["results"],
        "history": experiment["history"],
    }
    log_path = os.path.join(checkpoint_dir, f"step1_{timestamp}.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"实验日志保存: {log_path}")


def main():
    experiment = run_experiment(seed=42)
    save_results(experiment)

    if experiment["results"]["passed"]:
        print("\n*** Step 1 验证通过 ***")
        return 0
    else:
        print("\n*** Step 1 验证未通过 ***")
        return 1


if __name__ == "__main__":
    sys.exit(main())
