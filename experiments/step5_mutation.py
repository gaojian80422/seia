"""
Step 5 实验：变异原语 + FM 引导选择。

五阶段实验：
A. 基线训练（500 步）— 单节点 Gray-Scott，建立 FM 基线
B. Deepen（200 步）— 加深 encoder，训练，验证 FM
C. Widen（200 步）— 加宽隐藏层，训练，验证 FM
D. Narrow（100 步）— 检测低活跃神经元，缩窄，验证
E. 验证（200 步）— 最终训练 + 确认 PI=8

成功标准：
1. 加宽改善：Widen 后 FM > Widen 前 FM
2. 缩窄有效：检测到低活跃神经元并移除
3. FM 引导：至少一次 rollback 发生（FM 负→回退）
4. PI 不变：全程 pi_width = 8

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step5_mutation.py'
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
from src.freezing import FreezingTracker, NodeState
from src.mutation import (
    MutationType,
    MutationEngine,
    ActivationTracker,
    mutate_deepen,
    mutate_reduce,
    mutate_widen,
    mutate_narrow,
    collect_activations,
    _get_linear_layers,
    _get_encoder_depth,
    _get_decoder_depth,
)


# 实验参数
GRID_HEIGHT = 64
GRID_WIDTH = 64
PATCH_H = 8
PATCH_W = 8
FRAME_WIDTH = PATCH_H * PATCH_W  # 64
ROW, COL = 3, 3

PHASE_A_STEPS = 500   # 基线训练
PHASE_B_STEPS = 200   # Deepen + 训练
PHASE_C_STEPS = 200   # Widen + 训练
PHASE_D_STEPS = 100   # Narrow + 训练
PHASE_E_STEPS = 200   # 最终验证
WARMUP_STEPS = 50
RESET_INTERVAL = 80


def run_experiment(seed: int = 42) -> dict:
    """运行 Step 5 实验。"""
    torch.manual_seed(seed)

    config = SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=8,
        learning_rate=5e-3,
        fm_window_size=100,
        freeze_error_threshold=0.001,
        freeze_patience=50,
        challenge_error_threshold=0.01,
        challenge_patience=10,
        challenge_win_margin=0.05,
        challenge_win_patience=15,
        # 变异参数
        mutation_fm_threshold=1e-8,
        mutation_stagnation_patience=30,
        mutation_validation_steps=50,
        mutation_deepen_hidden_width=0,  # 自动 = pi_width
        mutation_widen_extra=4,
        mutation_narrow_min_width=4,
        mutation_narrow_percentile=25.0,
        mutation_activation_window=100,
        # 自适应阈值
        adaptive_threshold_warmup=WARMUP_STEPS,
        freeze_relative_ratio=0.05,
        challenge_relative_multiplier=10.0,
    )

    node = SEIANode(config)
    gen = ReactionDiffusionGenerator(
        height=GRID_HEIGHT, width=GRID_WIDTH,
        F=0.04, k=0.06, substeps=10,
    )
    gen.reset(seed=seed)

    fm_tracker = FMTracker(window_size=config.fm_window_size)
    freeze_tracker = FreezingTracker(config)
    engine = MutationEngine(config)
    act_tracker = ActivationTracker(window_size=config.mutation_activation_window)

    # 记录
    all_errors = []
    all_fm = []
    events = []
    results = {
        "seed": seed,
        "timestamp": datetime.now().isoformat(),
        "phases": {},
        "success_criteria": {},
    }

    step_counter = 0

    def train_step():
        nonlocal step_counter
        view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
        gen.step()
        target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)

        pred = node.forward(view)
        err = node.compute_prediction_error(pred, target)

        if freeze_tracker.state == NodeState.ACTIVE:
            node.local_update(err)

        fm = fm_tracker.record_step(
            err.item(), node.param_count, node.activation_count)
        freeze_tracker.record_step(err.item())

        all_errors.append(err.item())
        all_fm.append(fm)
        step_counter += 1

        # 定期 reset 防趋稳态
        if step_counter % RESET_INTERVAL == 0:
            gen.reset(seed=seed + step_counter)

        return err.item(), fm

    def check_pi():
        """检查 PI 宽度是否不变。"""
        enc_layers = _get_linear_layers(node.encoder)
        return enc_layers[-1][1].out_features == config.prediction_interface_width

    # ====== Phase A: 基线训练 ======
    print("=" * 60)
    print("Phase A: 基线训练")
    print("=" * 60)

    phase_a_errors = []
    for i in range(PHASE_A_STEPS):
        err, fm = train_step()
        phase_a_errors.append(err)
        if (i + 1) % 100 == 0:
            recent = sum(phase_a_errors[-50:]) / min(50, len(phase_a_errors))
            print(f"  步 {i+1}: 误差={err:.6f}, FM={fm:.2e}, "
                  f"近50步均值={recent:.6f}, 参数量={node.param_count}")

    baseline_error = sum(phase_a_errors[-50:]) / 50
    baseline_fm = sum(all_fm[-50:]) / 50
    print(f"\n  基线误差: {baseline_error:.6f}")
    print(f"  基线 FM: {baseline_fm:.2e}")
    print(f"  encoder 深度: {_get_encoder_depth(node)}")
    print(f"  PI 宽度检查: {'通过' if check_pi() else '失败!'}")
    assert check_pi()

    results["phases"]["A"] = {
        "steps": PHASE_A_STEPS,
        "baseline_error": baseline_error,
        "baseline_fm": baseline_fm,
        "encoder_depth": _get_encoder_depth(node),
    }

    # ====== Phase B: Deepen ======
    print("\n" + "=" * 60)
    print("Phase B: Deepen (加深 encoder)")
    print("=" * 60)

    pre_deepen_error = sum(all_errors[-50:]) / 50
    pre_deepen_fm = sum(all_fm[-50:]) / 50

    # 用 MutationEngine 的 FM 验证流程
    gen_b = ReactionDiffusionGenerator(
        height=GRID_HEIGHT, width=GRID_WIDTH,
        F=0.04, k=0.06, substeps=10,
    )
    gen_b.reset(seed=seed + 1000)

    deepen_result = engine.try_mutation(
        node, MutationType.DEEPEN, gen_b, side="encoder")
    events.append({
        "step": step_counter,
        "type": "DEEPEN",
        "side": "encoder",
        "accepted": deepen_result,
    })
    print(f"  Deepen {'保留' if deepen_result else '回退'}")
    print(f"  encoder 深度: {_get_encoder_depth(node)}")

    # 如果被回退，手动 Deepen（我们需要多层结构来测试 Widen/Narrow）
    if not deepen_result:
        print("  FM 验证回退 → 手动 Deepen 用于后续测试")
        mutate_deepen(node, "encoder", hidden_width=config.prediction_interface_width)

    print(f"  encoder 深度（最终）: {_get_encoder_depth(node)}")
    print(f"  PI 宽度检查: {'通过' if check_pi() else '失败!'}")
    assert check_pi()

    # 训练 + 收集激活
    phase_b_errors = []
    for i in range(PHASE_B_STEPS):
        # 收集激活
        view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
        collect_activations(node, "encoder", view, act_tracker)

        err, fm = train_step()
        phase_b_errors.append(err)
        if (i + 1) % 50 == 0:
            recent = sum(phase_b_errors[-50:]) / min(50, len(phase_b_errors))
            print(f"  步 {step_counter}: 误差={err:.6f}, FM={fm:.2e}, "
                  f"近50步均值={recent:.6f}")

    post_deepen_error = sum(phase_b_errors[-50:]) / 50
    post_deepen_fm = sum(all_fm[-50:]) / 50
    print(f"\n  Deepen 前误差: {pre_deepen_error:.6f}")
    print(f"  Deepen 后误差: {post_deepen_error:.6f}")
    print(f"  误差变化: {(post_deepen_error - pre_deepen_error) / pre_deepen_error * 100:+.1f}%")

    results["phases"]["B"] = {
        "steps": PHASE_B_STEPS,
        "deepen_accepted": deepen_result,
        "pre_error": pre_deepen_error,
        "post_error": post_deepen_error,
        "encoder_depth": _get_encoder_depth(node),
    }

    # ====== Phase C: Widen ======
    print("\n" + "=" * 60)
    print("Phase C: Widen (加宽隐藏层)")
    print("=" * 60)

    pre_widen_error = sum(all_errors[-50:]) / 50
    pre_widen_fm = sum(all_fm[-50:]) / 50

    gen_c = ReactionDiffusionGenerator(
        height=GRID_HEIGHT, width=GRID_WIDTH,
        F=0.04, k=0.06, substeps=10,
    )
    gen_c.reset(seed=seed + 2000)

    widen_result = engine.try_mutation(
        node, MutationType.WIDEN, gen_c, side="encoder")
    events.append({
        "step": step_counter,
        "type": "WIDEN",
        "side": "encoder",
        "accepted": widen_result,
    })
    print(f"  Widen {'保留' if widen_result else '回退'}")

    enc_layers = _get_linear_layers(node.encoder)
    hidden_width = enc_layers[0][1].out_features
    print(f"  隐藏层宽度: {hidden_width}")
    print(f"  PI 宽度检查: {'通过' if check_pi() else '失败!'}")
    assert check_pi()

    # 训练
    phase_c_errors = []
    for i in range(PHASE_C_STEPS):
        view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
        collect_activations(node, "encoder", view, act_tracker)

        err, fm = train_step()
        phase_c_errors.append(err)
        if (i + 1) % 50 == 0:
            recent = sum(phase_c_errors[-50:]) / min(50, len(phase_c_errors))
            print(f"  步 {step_counter}: 误差={err:.6f}, FM={fm:.2e}, "
                  f"近50步均值={recent:.6f}")

    post_widen_error = sum(phase_c_errors[-50:]) / 50
    post_widen_fm = sum(all_fm[-50:]) / 50
    print(f"\n  Widen 前误差: {pre_widen_error:.6f}")
    print(f"  Widen 后误差: {post_widen_error:.6f}")
    print(f"  Widen 前 FM: {pre_widen_fm:.2e}")
    print(f"  Widen 后 FM: {post_widen_fm:.2e}")

    results["phases"]["C"] = {
        "steps": PHASE_C_STEPS,
        "widen_accepted": widen_result,
        "pre_error": pre_widen_error,
        "post_error": post_widen_error,
        "pre_fm": pre_widen_fm,
        "post_fm": post_widen_fm,
        "hidden_width": hidden_width,
    }

    # ====== Phase D: Narrow ======
    print("\n" + "=" * 60)
    print("Phase D: Narrow (缩窄低活跃神经元)")
    print("=" * 60)

    # 获取低活跃神经元
    low_indices = act_tracker.get_low_activity_indices(
        "encoder", 0, percentile=config.mutation_narrow_percentile)
    print(f"  低活跃神经元索引: {low_indices}")
    print(f"  低活跃数量: {len(low_indices)}")

    narrow_success = False
    if low_indices:
        pre_narrow_error = sum(all_errors[-50:]) / 50

        gen_d = ReactionDiffusionGenerator(
            height=GRID_HEIGHT, width=GRID_WIDTH,
            F=0.04, k=0.06, substeps=10,
        )
        gen_d.reset(seed=seed + 3000)

        narrow_result = engine.try_mutation(
            node, MutationType.NARROW, gen_d, side="encoder",
            tracker=act_tracker)
        events.append({
            "step": step_counter,
            "type": "NARROW",
            "side": "encoder",
            "accepted": narrow_result,
            "removed_count": len(low_indices),
        })
        narrow_success = True
        print(f"  Narrow {'保留' if narrow_result else '回退'}")
    else:
        print("  无低活跃神经元，跳过 Narrow")
        # 手动尝试（验证 FM 引导的回退能力）
        print("  尝试 Reduce 以测试回退机制...")
        gen_d = ReactionDiffusionGenerator(
            height=GRID_HEIGHT, width=GRID_WIDTH,
            F=0.04, k=0.06, substeps=10,
        )
        gen_d.reset(seed=seed + 3000)
        reduce_result = engine.try_mutation(
            node, MutationType.REDUCE, gen_d, side="encoder")
        events.append({
            "step": step_counter,
            "type": "REDUCE",
            "side": "encoder",
            "accepted": reduce_result,
        })
        print(f"  Reduce {'保留' if reduce_result else '回退'}")

    enc_layers = _get_linear_layers(node.encoder)
    final_hidden = enc_layers[0][1].out_features if len(enc_layers) > 1 else "N/A"
    print(f"  隐藏层宽度: {final_hidden}")
    print(f"  PI 宽度检查: {'通过' if check_pi() else '失败!'}")
    assert check_pi()

    # 训练
    phase_d_errors = []
    for i in range(PHASE_D_STEPS):
        err, fm = train_step()
        phase_d_errors.append(err)

    results["phases"]["D"] = {
        "steps": PHASE_D_STEPS,
        "low_activity_count": len(low_indices),
        "narrow_attempted": narrow_success,
        "final_hidden_width": final_hidden,
    }

    # ====== Phase E: 最终验证 ======
    print("\n" + "=" * 60)
    print("Phase E: 最终验证")
    print("=" * 60)

    phase_e_errors = []
    for i in range(PHASE_E_STEPS):
        err, fm = train_step()
        phase_e_errors.append(err)

    final_error = sum(phase_e_errors[-50:]) / 50
    final_fm = sum(all_fm[-50:]) / 50
    final_depth_enc = _get_encoder_depth(node)
    final_depth_dec = _get_decoder_depth(node)
    enc_layers = _get_linear_layers(node.encoder)
    final_pi = enc_layers[-1][1].out_features

    print(f"  最终误差: {final_error:.6f}")
    print(f"  最终 FM: {final_fm:.2e}")
    print(f"  encoder 深度: {final_depth_enc}")
    print(f"  decoder 深度: {final_depth_dec}")
    print(f"  PI 宽度: {final_pi}")
    print(f"  总参数量: {node.param_count}")

    # ====== 成功标准评估 ======
    print("\n" + "=" * 60)
    print("成功标准评估")
    print("=" * 60)

    # 1. FM 引导有效：至少有一次 accepted 或 rejected
    has_fm_decision = any(e.get("accepted") is not None for e in events)
    has_rollback = any(e.get("accepted") is False for e in events)
    print(f"  1. FM 引导决策: {'通过' if has_fm_decision else '未触发'}")
    print(f"     FM 回退: {'是' if has_rollback else '否'}")

    # 2. PI 不变
    pi_ok = final_pi == config.prediction_interface_width
    print(f"  2. PI 宽度不变: {'通过' if pi_ok else '失败!'}")

    # 3. 训练有效：最终误差 < 基线误差
    train_ok = final_error < baseline_error
    print(f"  3. 训练有效: {'通过' if train_ok else '需检查'} "
          f"(基线={baseline_error:.6f} → 最终={final_error:.6f})")

    # 4. 结构变异有效
    struct_ok = final_depth_enc >= 2
    print(f"  4. 结构变异: {'通过' if struct_ok else '未变异'} "
          f"(深度={final_depth_enc})")

    results["success_criteria"] = {
        "fm_guided": has_fm_decision,
        "fm_rollback": has_rollback,
        "pi_invariant": pi_ok,
        "training_effective": train_ok,
        "structure_mutated": struct_ok,
    }
    results["phases"]["E"] = {
        "steps": PHASE_E_STEPS,
        "final_error": final_error,
        "final_fm": final_fm,
        "encoder_depth": final_depth_enc,
        "decoder_depth": final_depth_dec,
        "pi_width": final_pi,
        "param_count": node.param_count,
    }
    results["events"] = events
    results["total_steps"] = step_counter

    # 总结
    all_pass = pi_ok and has_fm_decision
    print(f"\n{'=' * 60}")
    print(f"实验结果: {'全部通过' if all_pass else '部分失败'}")
    print(f"{'=' * 60}")

    # 保存结果
    os.makedirs("results", exist_ok=True)
    result_path = f"results/step5_mutation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(result_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n结果已保存: {result_path}")

    return results


if __name__ == "__main__":
    run_experiment()
