"""
Step 3 实验：热传导方程 — 从二进制到连续值的跨域适应。

单节点在热传导 PDE 上训练 → 冻结 → 扩散率漂移 → 挑战 → 替换。
成功标准：MSE 显著下降 + 至少一次冻结 + 挑战触发 + FM 为正。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step3_heat_diffusion.py'
"""
import os
import sys
import json
from datetime import datetime

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import HeatDiffusionGenerator
from src.fm import FMTracker
from src.topology import Topology2D
from src.lateral import LateralConnection
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState

# 实验参数
GRID_HEIGHT = 16
GRID_WIDTH = 16
PATCH_H = 4
PATCH_W = 4
FRAME_WIDTH = PATCH_H * PATCH_W  # 16

PHASE_A_STEPS = 1500     # Phase A: 单节点训练直到冻结
WARMUP_STEPS = 100        # 分裂前 warmup
PHASE_B_STEPS = 800       # Phase B: 双节点协作训练
PHASE_C_STEPS = 200       # Phase C: 环境变化检测挑战
PHASE_D_STEPS = 500       # Phase D: 挑战者训练
RESET_INTERVAL = 100      # 热传导趋稳态，每 N 步 reset 初始条件


def run_experiment(seed: int = 42) -> dict:
    """运行 Step 3 实验。"""
    torch.manual_seed(seed)

    config = SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=8,
        learning_rate=5e-3,
        fm_window_size=100,
        # 冻结参数：连续值 MSE 量级与二进制不同
        freeze_error_threshold=0.01,
        freeze_patience=80,
        # 挑战参数：扩散率漂移后误差应显著上升
        challenge_error_threshold=0.03,
        challenge_patience=20,
        challenge_win_margin=0.05,
        challenge_win_patience=20,
        # 分裂参数
        horizontal_split_beta=0.01,
        pi_variance_window=50,
    )

    gen = HeatDiffusionGenerator(
        height=GRID_HEIGHT, width=GRID_WIDTH,
        alpha=0.25, dt=0.5, dx=1.0,
        boundary="dirichlet", boundary_value=0.0,
    )
    gen.reset(seed=seed)
    topo = Topology2D(config, GRID_HEIGHT, GRID_WIDTH, PATCH_H, PATCH_W)

    # 初始：position (0,0)
    slot_00 = topo.add_node(0, 0)
    node_a = slot_00.node
    bif = BifurcationTrigger(config)

    print("=== SEIA Step 3: 热传导方程 — 跨域适应 ===")
    print(f"网格: {GRID_HEIGHT}×{GRID_WIDTH}")
    print(f"节点视野: {PATCH_H}×{PATCH_W} = {FRAME_WIDTH}")
    print(f"PI 宽度: {config.prediction_interface_width}")
    print(f"扩散参数: alpha={gen.alpha}, dt={gen.dt}, boundary={gen.boundary}")
    print(f"Reset 间隔: {RESET_INTERVAL} 步")
    print(f"随机种子: {seed}")
    print()

    # 训练记录
    errors_a = []
    fm_history_a = []
    events = []

    # ============================================
    # Phase A: 单节点训练直到冻结
    # ============================================
    print("--- Phase A: 单节点训练（连续值热传导） ---")

    freeze_step = None
    split_step = None
    node_b = None
    slot_01 = None
    conn = None
    lat_optimizer = None
    reset_count = 0

    for t in range(PHASE_A_STEPS):
        # 定期 reset 防止趋向稳态
        if t > 0 and t % RESET_INTERVAL == 0:
            reset_count += 1
            gen.reset(seed=seed + reset_count)

        view_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        gen.step()
        target_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

        pred_a = node_a.forward(view_a)
        err_a = node_a.compute_prediction_error(pred_a, target_a)
        loss_a = node_a.local_update(err_a)

        fm_a = slot_00.fm_tracker.record_step(
            loss_a, node_a.param_count, node_a.activation_count
        )
        slot_00.freezing_tracker.record_step(loss_a)
        errors_a.append(loss_a)
        fm_history_a.append(fm_a)

        # PI 方差监控
        with torch.no_grad():
            pi = node_a.encode(view_a)
        bif.record_step(loss_a, pi)

        if (t + 1) % 200 == 0:
            recent_avg = sum(errors_a[-50:]) / min(50, len(errors_a[-50:]))
            print(
                f"步 {t+1:4d}/{PHASE_A_STEPS} | "
                f"error: {loss_a:.6f} | "
                f"avg50: {recent_avg:.6f} | "
                f"FM: {fm_a:.2e} | "
                f"resets: {reset_count} | "
                f"状态: {slot_00.freezing_tracker.state.name}"
            )

        # 横向分裂检测
        if (
            split_step is None
            and t >= WARMUP_STEPS
            and bif.should_split_horizontal()
        ):
            split_step = t + 1
            empty = topo.get_empty_neighbors(0, 0)
            if empty:
                child_pos = empty[0]
                slot_01 = topo.add_node_from_parent(
                    child_pos[0], child_pos[1], node_a
                )
                node_b = slot_01.node
                conn = topo.connect_lateral((0, 0), child_pos)
                lat_optimizer = torch.optim.Adam(
                    conn.parameters(), lr=config.learning_rate
                )
                events.append({"type": "split", "step": split_step, "pos": child_pos})
                print(f"\n*** 横向分裂触发于步 {split_step}! 子代位置: {child_pos} ***\n")

        # 冻结检测
        if slot_00.freezing_tracker.should_freeze():
            freeze_step = t + 1
            pi_snapshot = node_a.encode(view_a)
            slot_00.freezing_tracker.freeze(node_a, pi_snapshot.detach())
            events.append({"type": "freeze", "step": freeze_step, "node": "(0,0)"})
            print(f"\n*** 节点 (0,0) 冻结于步 {freeze_step}! ***")
            print(f"    误差: {loss_a:.6f} < 阈值 {config.freeze_error_threshold}")
            print(f"    特征身份码已快照")
            print()
            break

    if freeze_step is None:
        print(f"\nPhase A 结束，未冻结。最终误差: {errors_a[-1]:.6f}")

    # ============================================
    # Phase B: 双节点协作训练（如有分裂）
    # ============================================
    if node_b is not None and freeze_step is None:
        print("--- Phase B: 双节点协作训练 ---")
        errors_b = []
        for t in range(PHASE_B_STEPS):
            if t > 0 and t % RESET_INTERVAL == 0:
                reset_count += 1
                gen.reset(seed=seed + reset_count + 1000)

            view_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            view_b = gen.get_view_2d(
                slot_01.position[0], slot_01.position[1], PATCH_H, PATCH_W
            )
            gen.step()
            target_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            target_b = gen.get_view_2d(
                slot_01.position[0], slot_01.position[1], PATCH_H, PATCH_W
            )

            z_a = node_a.encode(view_a)
            z_b = node_b.encode(view_b)
            z_a_f, z_b_f, lat_err_a, lat_err_b = conn.exchange_and_fuse(z_a, z_b)
            pred_a = node_a.decode(z_a_f)
            pred_b = node_b.decode(z_b_f)

            err_a = node_a.compute_prediction_error(pred_a, target_a)
            err_b = node_b.compute_prediction_error(pred_b, target_b)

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
            errors_a.append(loss_a)
            errors_b.append(loss_b)

            fm_a = slot_00.fm_tracker.record_step(
                loss_a, node_a.param_count, node_a.activation_count
            )
            fm_history_a.append(fm_a)
            slot_00.freezing_tracker.record_step(loss_a)

            if (t + 1) % 200 == 0:
                print(
                    f"步 {t+1:4d}/{PHASE_B_STEPS} | "
                    f"err_a: {loss_a:.6f} err_b: {loss_b:.6f} | "
                    f"α: {conn.alpha_a.item():.4f}/{conn.alpha_b.item():.4f}"
                )

            # 冻结检测
            if slot_00.freezing_tracker.should_freeze():
                freeze_step = len(errors_a)
                view_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
                pi_snapshot = node_a.encode(view_a)
                slot_00.freezing_tracker.freeze(node_a, pi_snapshot.detach())
                events.append({"type": "freeze", "step": freeze_step, "node": "(0,0)"})
                print(f"\n*** 节点 (0,0) 冻结于步 {freeze_step}! ***\n")
                break

    # ============================================
    # Phase C: 扩散率漂移 → 挑战检测
    # ============================================
    challenge_step = None
    if freeze_step is not None:
        print("--- Phase C: 扩散率漂移 → 挑战检测 ---")
        # 从快扩散(0.25)变慢扩散(0.05)
        gen.set_diffusion_params(alpha=0.05)
        gen.reset(seed=seed + 2000)
        print(f"环境漂移: alpha 0.25 → 0.05，冻结节点在新环境中推理...")

        frozen_errors = []
        for t in range(PHASE_C_STEPS):
            if t > 0 and t % RESET_INTERVAL == 0:
                reset_count += 1
                gen.reset(seed=seed + reset_count + 2000)

            view_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            with torch.no_grad():
                pred_a = node_a.forward(view_a)
                err = node_a.compute_prediction_error(pred_a, target_a).item()
            slot_00.freezing_tracker.record_step(err)
            frozen_errors.append(err)

            if slot_00.freezing_tracker.should_challenge():
                challenge_step = t + 1
                events.append({"type": "challenge_triggered", "step": challenge_step})
                print(f"\n*** 挑战触发于环境变化后步 {challenge_step}! ***")
                print(f"    冻结节点误差: {err:.6f} > 阈值 {config.challenge_error_threshold}")
                break

        if challenge_step is None:
            avg_frozen_err = sum(frozen_errors) / len(frozen_errors)
            print(f"Phase C 结束，未触发挑战。冻结节点平均误差: {avg_frozen_err:.6f}")

    # ============================================
    # Phase D: 挑战者训练
    # ============================================
    challenge_result = None
    if challenge_step is not None:
        print("\n--- Phase D: 挑战者训练 ---")
        challenger = slot_00.freezing_tracker.start_challenge(node_a, config)
        challenger_errors = []
        frozen_compare_errors = []

        for t in range(PHASE_D_STEPS):
            if t > 0 and t % RESET_INTERVAL == 0:
                reset_count += 1
                gen.reset(seed=seed + reset_count + 3000)

            view_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target_a = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            # 挑战者训练
            c_pred = challenger.forward(view_a)
            c_err = challenger.compute_prediction_error(c_pred, target_a)
            challenger.local_update(c_err)

            # 冻结节点只推理
            with torch.no_grad():
                f_pred = node_a.forward(view_a)
                f_err = node_a.compute_prediction_error(f_pred, target_a).item()

            challenger_errors.append(c_err.item())
            frozen_compare_errors.append(f_err)
            slot_00.freezing_tracker.record_challenge_step(f_err, c_err.item())

            if (t + 1) % 100 == 0:
                print(
                    f"步 {t+1:4d}/{PHASE_D_STEPS} | "
                    f"挑战者: {c_err.item():.6f} | "
                    f"冻结节点: {f_err:.6f}"
                )

            if slot_00.freezing_tracker.challenger_wins():
                winner = slot_00.freezing_tracker.complete_challenge(
                    success=True, node=node_a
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
                # 替换节点
                node_a = winner
                slot_00.node = winner
                break

        if challenge_result is None:
            slot_00.freezing_tracker.complete_challenge(success=False, node=node_a)
            challenge_result = "failed"
            events.append({"type": "challenge_failed"})
            print(f"\n挑战者未胜出（{PHASE_D_STEPS} 步）")

    # ============================================
    # 汇总
    # ============================================
    print("\n=== 实验结果 ===")
    print(f"横向分裂: {'步 ' + str(split_step) if split_step else '未触发'}")
    print(f"冻结: {'步 ' + str(freeze_step) if freeze_step else '未触发'}")
    print(f"挑战: {'步 ' + str(challenge_step) + ' (' + (challenge_result or '未触发') + ')' if challenge_step else '未触发'}")
    print(f"最终节点数: {topo.node_count}")
    print(f"最终误差: {errors_a[-1]:.6f}")
    print(f"Reset 次数: {reset_count}")
    print(f"事件: {len(events)}")
    for e in events:
        print(f"  - {e}")

    # FM 检查
    positive_fm = sum(1 for fm in fm_history_a if fm > 0)
    fm_positive_rate = positive_fm / len(fm_history_a) if fm_history_a else 0
    print(f"FM 正值比例: {fm_positive_rate:.1%} ({positive_fm}/{len(fm_history_a)})")

    # 成功标准
    error_decreased = errors_a[-1] < errors_a[0] * 0.5
    freeze_ok = freeze_step is not None
    challenge_ok = challenge_step is not None
    fm_ok = fm_positive_rate > 0.3
    passed = error_decreased and freeze_ok and challenge_ok and fm_ok

    print()
    print(f"误差显著下降: {'通过' if error_decreased else '未通过'} ({errors_a[0]:.6f} → {errors_a[-1]:.6f})")
    print(f"冻结发生: {'通过' if freeze_ok else '未通过'}")
    print(f"挑战触发: {'通过' if challenge_ok else '未通过'}")
    print(f"FM 为正: {'通过' if fm_ok else '未通过'}")
    if challenge_result:
        print(f"挑战结果: {challenge_result}")

    return {
        "config": {
            "grid_height": GRID_HEIGHT,
            "grid_width": GRID_WIDTH,
            "patch_h": PATCH_H,
            "patch_w": PATCH_W,
            "seed": seed,
            "alpha": 0.25,
            "reset_interval": RESET_INTERVAL,
        },
        "results": {
            "passed": passed,
            "freeze_step": freeze_step,
            "split_step": split_step,
            "challenge_step": challenge_step,
            "challenge_result": challenge_result,
            "final_error": errors_a[-1],
            "initial_error": errors_a[0],
            "node_count": topo.node_count,
            "fm_positive_rate": fm_positive_rate,
            "reset_count": reset_count,
        },
        "history": {
            "errors_a": errors_a,
            "fm_a": fm_history_a,
        },
        "events": events,
        "nodes": {
            "node_a": node_a,
            "node_b": node_b,
        },
    }


def save_results(experiment: dict, checkpoint_dir: str = "data/checkpoints"):
    """保存实验结果和 checkpoint。"""
    os.makedirs(checkpoint_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存节点 checkpoint
    nodes = experiment["nodes"]
    states = {"node_a": nodes["node_a"].get_state()}
    if nodes["node_b"] is not None:
        states["node_b"] = nodes["node_b"].get_state()

    checkpoint_path = os.path.join(checkpoint_dir, f"step3_{timestamp}.pt")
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
    log_path = os.path.join(checkpoint_dir, f"step3_{timestamp}.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"实验日志保存: {log_path}")


def main():
    experiment = run_experiment(seed=42)
    save_results(experiment)

    if experiment["results"]["passed"]:
        print("\n*** Step 3 验证通过 ***")
        return 0
    else:
        print("\n*** Step 3 验证未通过 ***")
        return 1


if __name__ == "__main__":
    sys.exit(main())
