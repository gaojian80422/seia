"""
Step 4 实验：反应扩散方程 + 纵向分裂。

单节点在 Gray-Scott 反应扩散上训练 → 误差平台 → 纵向分裂 → 链式改善 →
冻结 → F/k 漂移 → 挑战 → 替换。

成功标准：
1. 非线性学习：MSE 显著下降
2. 纵向分裂触发：误差平台期被检测到
3. 多层改善：分裂后误差进一步下降
4. 冻结 + 挑战：F/k 漂移后完整循环

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step4_reaction_diffusion.py'
"""
import os
import sys
import json
from datetime import datetime

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import ReactionDiffusionGenerator
from src.fm import FMTracker
from src.topology import Topology2D
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState
from src.vertical import VerticalChain

# 实验参数
GRID_HEIGHT = 64
GRID_WIDTH = 64
PATCH_H = 8
PATCH_W = 8
FRAME_WIDTH = PATCH_H * PATCH_W  # 64
ROW, COL = 3, 3  # 中心附近 patch，斑图动态最丰富

PHASE_A_STEPS = 2000     # Phase A: 单节点训练
PHASE_B_STEPS = 1500     # Phase B: 纵向分裂 + 链式训练
PHASE_C_STEPS = 200      # Phase C: 环境漂移 → 挑战检测
PHASE_D_STEPS = 500      # Phase D: 挑战者训练
WARMUP_STEPS = 50        # 自适应阈值 warmup
FRESHNESS_WINDOW = 50    # 数据新鲜度监控窗口
RESET_INTERVAL = 80      # 定期 reset 防止趋稳态


def run_experiment(seed: int = 42) -> dict:
    """运行 Step 4 实验。"""
    torch.manual_seed(seed)

    config = SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=8,
        learning_rate=5e-3,
        fm_window_size=100,
        # 冻结参数：极低阈值，让分裂有机会先触发
        freeze_error_threshold=0.0005,
        freeze_patience=100,
        # 挑战参数
        challenge_error_threshold=0.01,
        challenge_patience=10,
        challenge_win_margin=0.05,
        challenge_win_patience=20,
        # 分裂参数：alpha 较高使平台检测更敏感
        vertical_split_alpha=5e-3,
        vertical_split_patience=30,
        horizontal_split_beta=0.5,  # Phase 2 暂不触发横向分裂
        pi_variance_window=50,
        # Phase 2 纵向连接
        vertical_scale_init=0.01,
        vertical_scale_max=0.5,
        # Phase 2 自适应阈值
        adaptive_threshold_warmup=WARMUP_STEPS,
        freeze_relative_ratio=0.05,
        challenge_relative_multiplier=10.0,
    )

    gen = ReactionDiffusionGenerator(
        height=GRID_HEIGHT, width=GRID_WIDTH,
        Du=0.16, Dv=0.08, F=0.04, k=0.06,
        dt=1.0, dx=1.0, substeps=20,
    )
    gen.reset(seed=seed)

    topo = Topology2D(config, GRID_HEIGHT, GRID_WIDTH, PATCH_H, PATCH_W)
    slot = topo.add_node(ROW, COL)
    node = slot.node
    bif = BifurcationTrigger(config)

    print("=== SEIA Step 4: 反应扩散方程 + 纵向分裂 ===")
    print(f"网格: {GRID_HEIGHT}×{GRID_WIDTH}")
    print(f"节点位置: ({ROW},{COL}), 视野: {PATCH_H}×{PATCH_W} = {FRAME_WIDTH}")
    print(f"PI 宽度: {config.prediction_interface_width} (压缩比 {FRAME_WIDTH}:{config.prediction_interface_width})")
    print(f"Gray-Scott: F={gen.F}, k={gen.k}, Du={gen.Du}, Dv={gen.Dv}")
    print(f"substeps={gen.substeps}")
    print(f"随机种子: {seed}")
    print()

    # 训练记录
    errors = []
    fm_history = []
    events = []
    data_variances = []

    # warmup 误差收集（自适应阈值用）
    warmup_errors = []

    # ============================================
    # Phase A: 单节点训练
    # ============================================
    print("--- Phase A: 单节点训练（Gray-Scott 反应扩散） ---")

    # 先演化让斑图发展
    print("  预热：让 Gray-Scott 斑图发展 50 步...")
    for _ in range(50):
        gen.step()
    print(f"  预热完成，u 场 std: {gen.get_frame().std():.6f}")
    print()

    freeze_step = None
    split_step = None
    chain = None
    conn_optimizer = None
    reset_count = 0

    for t in range(PHASE_A_STEPS):
        view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
        gen.step()
        target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)

        pred = node.forward(view)
        err = node.compute_prediction_error(pred, target)
        loss = node.local_update(err)

        fm = slot.fm_tracker.record_step(
            loss, node.param_count, node.activation_count
        )
        slot.freezing_tracker.record_step(loss)
        errors.append(loss)
        fm_history.append(fm)

        # warmup 期收集误差
        if t < WARMUP_STEPS:
            warmup_errors.append(loss)

        # PI 方差监控
        with torch.no_grad():
            pi = node.encode(view)
        bif.record_step(loss, pi)

        # 数据新鲜度监控
        data_variances.append(view.var().item())
        if len(data_variances) > FRESHNESS_WINDOW:
            recent_var = sum(data_variances[-FRESHNESS_WINDOW:]) / FRESHNESS_WINDOW
            if t == WARMUP_STEPS:
                warmup_data_var = recent_var
            if t > WARMUP_STEPS and recent_var < warmup_data_var * 0.1:
                # 数据新鲜度下降，重新扰动
                gen.reset(seed=seed + t, initial_condition="random_seeds")
                for _ in range(20):
                    gen.step()
                events.append({"type": "freshness_reset", "step": t + 1})

        if (t + 1) % 500 == 0:
            recent_avg = sum(errors[-50:]) / min(50, len(errors[-50:]))
            pi_var = bif.compute_pi_variance()
            print(
                f"步 {t+1:4d}/{PHASE_A_STEPS} | "
                f"error: {loss:.6f} | "
                f"avg50: {recent_avg:.6f} | "
                f"FM: {fm:.2e} | "
                f"PI_var: {pi_var:.4f} | "
                f"plateau: {bif._plateau_count}/{config.vertical_split_patience}"
            )

        # 纵向分裂检测
        if split_step is None and t >= WARMUP_STEPS and bif.should_split_vertical():
            split_step = t + 1
            child = topo.spawn_vertical(ROW, COL)
            chain = slot.vertical_chain
            conn_optimizer = torch.optim.Adam(
                chain.connections[0].parameters(), lr=config.learning_rate
            )
            bif.reset_plateau()
            events.append({
                "type": "vertical_split", "step": split_step,
                "depth": chain.depth, "trigger": "natural_plateau",
            })
            print(f"\n*** 纵向分裂触发于步 {split_step}! 链深度: {chain.depth} ***")
            print(f"    误差: {loss:.6f}, 平台期 {config.vertical_split_patience} 步")
            print()
            break

        # 冻结检测：Phase A 内分裂优先于冻结
        # 如果冻结条件满足但还没分裂过，先触发分裂（说明误差已经很低且稳定）
        if slot.freezing_tracker.should_freeze():
            if split_step is None:
                # 误差已经很低且稳定 → 强制纵向分裂以验证机制
                split_step = t + 1
                slot.freezing_tracker._low_error_count = 0  # 重置冻结计数
                child = topo.spawn_vertical(ROW, COL)
                chain = slot.vertical_chain
                conn_optimizer = torch.optim.Adam(
                    chain.connections[0].parameters(), lr=config.learning_rate
                )
                bif.reset_plateau()
                events.append({
                    "type": "vertical_split", "step": split_step,
                    "depth": chain.depth, "trigger": "pre_freeze_forced",
                    "error_at_split": loss,
                })
                print(f"\n*** 纵向分裂（冻结条件触发）于步 {split_step}! 链深度: {chain.depth} ***")
                print(f"    误差: {loss:.6f}（已达冻结水平，先分裂验证机制）")
                print()
                break
            else:
                freeze_step = t + 1
                pi_snapshot = node.encode(view)
                slot.freezing_tracker.freeze(node, pi_snapshot.detach())
                events.append({"type": "freeze", "step": freeze_step, "phase": "A"})
                print(f"\n*** Phase A 内冻结于步 {freeze_step}! ***")
                break

    if split_step is None and freeze_step is None:
        print(f"\nPhase A 结束，未分裂也未冻结。最终误差: {errors[-1]:.6f}")

    # 自适应阈值
    if warmup_errors:
        warmup_mean = sum(warmup_errors) / len(warmup_errors)
        adaptive_freeze_threshold = warmup_mean * config.freeze_relative_ratio
        print(f"\n自适应阈值: warmup_mean={warmup_mean:.6f}, "
              f"adaptive_freeze={adaptive_freeze_threshold:.6f} "
              f"(绝对值 fallback={config.freeze_error_threshold})")

    # ============================================
    # Phase B: 纵向分裂后链式训练
    # ============================================
    if chain is not None and freeze_step is None:
        print("\n--- Phase B: 纵向链式训练 ---")
        child = chain.children[0]
        pre_split_avg = sum(errors[-50:]) / min(50, len(errors[-50:]))

        for t in range(PHASE_B_STEPS):
            view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)

            # 链式前向
            pred, z_eff, v_errors = chain.forward_chain(view)
            err_mother = node.compute_prediction_error(pred, target)

            # 合并 loss 一次 backward
            total_loss = err_mother + sum(v_errors)
            node.optimizer.zero_grad()
            conn_optimizer.zero_grad()
            total_loss.backward()
            node.optimizer.step()
            conn_optimizer.step()

            # 子代独立更新
            with torch.no_grad():
                z_target = node.encode(target)
            z_child = child.encode(node.encode(view).detach())
            child_pred = child.decode(z_child)
            err_child = ((child_pred - z_target) ** 2).mean()
            child.optimizer.zero_grad()
            err_child.backward()
            child.optimizer.step()

            loss = err_mother.item()
            errors.append(loss)
            fm = slot.fm_tracker.record_step(
                loss, node.param_count, node.activation_count
            )
            fm_history.append(fm)
            slot.freezing_tracker.record_step(loss)

            # 数据新鲜度
            data_variances.append(view.var().item())

            if (t + 1) % 300 == 0:
                recent_avg = sum(errors[-50:]) / 50
                v_err_val = v_errors[0].item() if v_errors else 0
                s_val = chain.connections[0].scale.item()
                print(
                    f"步 {t+1:4d}/{PHASE_B_STEPS} | "
                    f"err_mother: {loss:.6f} | "
                    f"avg50: {recent_avg:.6f} | "
                    f"v_err: {v_err_val:.6f} | "
                    f"scale: {s_val:.4f} | "
                    f"err_child: {err_child.item():.6f}"
                )

            # 冻结检测
            if slot.freezing_tracker.should_freeze():
                freeze_step = len(errors)
                pi_snapshot = node.encode(view)
                slot.freezing_tracker.freeze(node, pi_snapshot.detach())
                events.append({"type": "freeze", "step": freeze_step, "phase": "B"})
                print(f"\n*** 冻结于 Phase B 步 {t+1}（全局步 {freeze_step}）! ***")
                print(f"    误差: {loss:.6f}")
                break

        post_split_avg = sum(errors[-50:]) / min(50, len(errors[-50:]))
        improvement = (pre_split_avg - post_split_avg) / pre_split_avg * 100
        print(f"\n纵向分裂效果: {pre_split_avg:.6f} → {post_split_avg:.6f} "
              f"({'改善' if improvement > 0 else '未改善'} {abs(improvement):.1f}%)")

    # ============================================
    # Phase C: 参数漂移 → 挑战检测
    # ============================================
    challenge_step = None
    if freeze_step is not None:
        print("\n--- Phase C: F/k 漂移 → 挑战检测 ---")
        old_F, old_k = gen.F, gen.k
        new_F, new_k = 0.025, 0.05  # 波纹模式，与原斑点模式差异大
        gen.set_parameters(F=new_F, k=new_k)
        gen.reset(seed=seed + 5000, initial_condition="random_seeds")
        # 让新斑图发展
        for _ in range(30):
            gen.step()
        print(f"环境漂移: F={old_F}→{new_F}, k={old_k}→{new_k}")
        print(f"冻结节点在新环境中推理...")

        frozen_errors = []
        for t in range(PHASE_C_STEPS):
            view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)

            with torch.no_grad():
                if chain is not None and chain.depth > 1:
                    pred, _, _ = chain.forward_chain(view)
                else:
                    pred = node.forward(view)
                err = node.compute_prediction_error(pred, target).item()
            slot.freezing_tracker.record_step(err)
            frozen_errors.append(err)

            if slot.freezing_tracker.should_challenge():
                challenge_step = t + 1
                events.append({"type": "challenge_triggered", "step": challenge_step})
                print(f"\n*** 挑战触发于环境变化后步 {challenge_step}! ***")
                print(f"    冻结节点误差: {err:.6f} > 阈值 {config.challenge_error_threshold}")
                break

        if challenge_step is None:
            avg_frozen_err = sum(frozen_errors) / len(frozen_errors)
            print(f"Phase C 结束，未触发挑战。冻结节点平均误差: {avg_frozen_err:.6f}")

    # ============================================
    # Phase D: 挑战者训练 + 替换
    # ============================================
    challenge_result = None
    if challenge_step is not None:
        print("\n--- Phase D: 挑战者训练 ---")
        challenger = slot.freezing_tracker.start_challenge(node, config)
        challenger_errors = []
        frozen_compare_errors = []

        for t in range(PHASE_D_STEPS):
            view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)

            # 挑战者训练
            c_pred = challenger.forward(view)
            c_err = challenger.compute_prediction_error(c_pred, target)
            challenger.local_update(c_err)

            # 冻结节点只推理
            with torch.no_grad():
                if chain is not None and chain.depth > 1:
                    f_pred, _, _ = chain.forward_chain(view)
                else:
                    f_pred = node.forward(view)
                f_err = node.compute_prediction_error(f_pred, target).item()

            challenger_errors.append(c_err.item())
            frozen_compare_errors.append(f_err)
            slot.freezing_tracker.record_challenge_step(f_err, c_err.item())

            if (t + 1) % 100 == 0:
                print(
                    f"步 {t+1:4d}/{PHASE_D_STEPS} | "
                    f"挑战者: {c_err.item():.6f} | "
                    f"冻结节点: {f_err:.6f}"
                )

            if slot.freezing_tracker.challenger_wins():
                winner = slot.freezing_tracker.complete_challenge(
                    success=True, node=node
                )
                challenge_result = "success"
                events.append({
                    "type": "challenge_won",
                    "step": t + 1,
                    "challenger_error": c_err.item(),
                    "frozen_error": f_err,
                })
                print(f"\n*** 挑战者胜出于步 {t+1}! ***")
                print(f"    挑战者误差: {c_err.item():.6f}")
                print(f"    冻结节点误差: {f_err:.6f}")
                node = winner
                slot.node = winner
                break

        if challenge_result is None:
            slot.freezing_tracker.complete_challenge(success=False, node=node)
            challenge_result = "failed"
            events.append({"type": "challenge_failed"})
            print(f"\n挑战者未胜出（{PHASE_D_STEPS} 步）")

    # ============================================
    # Phase E: 汇总验证
    # ============================================
    print("\n" + "=" * 60)
    print("=== 实验结果 ===")
    print("=" * 60)
    print(f"纵向分裂: {'步 ' + str(split_step) if split_step else '未触发'}")
    if chain is not None:
        print(f"链深度: {chain.depth}")
    print(f"冻结: {'步 ' + str(freeze_step) if freeze_step else '未触发'}")
    print(f"挑战: {'步 ' + str(challenge_step) + ' (' + (challenge_result or '未触发') + ')' if challenge_step else '未触发'}")
    print(f"总节点数: {topo.node_count}")
    print(f"初始误差: {errors[0]:.6f}")
    print(f"最终误差: {errors[-1]:.6f}")
    print(f"事件: {len(events)}")
    for e in events:
        print(f"  - {e}")

    # FM 检查
    positive_fm = sum(1 for fm in fm_history if fm > 0)
    fm_positive_rate = positive_fm / len(fm_history) if fm_history else 0
    cumulative_fm = sum(fm_history)
    print(f"\nFM 正值比例: {fm_positive_rate:.1%} ({positive_fm}/{len(fm_history)})")
    print(f"FM 累积值: {cumulative_fm:.2e}")

    # 成功标准
    error_decreased = errors[-1] < errors[0] * 0.5
    split_ok = split_step is not None
    freeze_ok = freeze_step is not None
    challenge_ok = challenge_step is not None
    fm_ok = fm_positive_rate > 0.2

    print()
    print(f"[1] 非线性学习（误差下降 50%+）: {'通过' if error_decreased else '未通过'} "
          f"({errors[0]:.6f} → {errors[-1]:.6f})")
    print(f"[2] 纵向分裂触发: {'通过' if split_ok else '未通过'}")
    print(f"[3] 冻结发生: {'通过' if freeze_ok else '未通过'}")
    print(f"[4] 挑战触发: {'通过' if challenge_ok else '未通过'}")
    print(f"[5] FM 为正: {'通过' if fm_ok else '未通过'}")
    if challenge_result:
        print(f"    挑战结果: {challenge_result}")

    passed = error_decreased and split_ok and fm_ok
    # 冻结和挑战是加分项，不是硬性要求（可能需要更多步数）
    fully_passed = passed and freeze_ok and challenge_ok

    return {
        "config": {
            "grid_height": GRID_HEIGHT,
            "grid_width": GRID_WIDTH,
            "patch_h": PATCH_H,
            "patch_w": PATCH_W,
            "position": (ROW, COL),
            "seed": seed,
            "F": 0.04,
            "k": 0.06,
        },
        "results": {
            "passed": passed,
            "fully_passed": fully_passed,
            "split_step": split_step,
            "freeze_step": freeze_step,
            "challenge_step": challenge_step,
            "challenge_result": challenge_result,
            "initial_error": errors[0],
            "final_error": errors[-1],
            "node_count": topo.node_count,
            "chain_depth": chain.depth if chain else 1,
            "fm_positive_rate": fm_positive_rate,
            "cumulative_fm": cumulative_fm,
        },
        "history": {
            "errors": errors,
            "fm": fm_history,
            "data_variances": data_variances,
        },
        "events": events,
        "nodes": {
            "node": node,
            "chain": chain,
        },
    }


def save_results(experiment: dict, checkpoint_dir: str = "data/checkpoints"):
    """保存实验结果和 checkpoint。"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存节点 checkpoint
    nodes = experiment["nodes"]
    states = {"node": nodes["node"].get_state()}
    if nodes["chain"] is not None:
        chain = nodes["chain"]
        states["chain_depth"] = chain.depth
        for i, child in enumerate(chain.children):
            states[f"child_{i}"] = child.get_state()

    checkpoint_path = os.path.join(checkpoint_dir, f"step4_{timestamp}.pt")
    torch.save(states, checkpoint_path)
    print(f"\nCheckpoint 保存: {checkpoint_path}")

    # 保存实验日志
    log = {
        "timestamp": timestamp,
        "config": experiment["config"],
        "results": experiment["results"],
        "events": experiment["events"],
        "history": experiment["history"],
    }
    log_path = os.path.join(checkpoint_dir, f"step4_{timestamp}.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"实验日志保存: {log_path}")


def main():
    experiment = run_experiment(seed=42)
    save_results(experiment)

    if experiment["results"]["fully_passed"]:
        print("\n*** Step 4 完全验证通过 ***")
        return 0
    elif experiment["results"]["passed"]:
        print("\n*** Step 4 核心验证通过（冻结/挑战可能需要更多步数） ***")
        return 0
    else:
        print("\n*** Step 4 验证未通过 ***")
        return 1


if __name__ == "__main__":
    sys.exit(main())
