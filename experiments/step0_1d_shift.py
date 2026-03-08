"""
Step 0 实验：单种子节点在 1D 位移序列上学会预测。

训练 + 日志 + FM 曲线 + checkpoint 保存。
成功标准：全部 16 个模式 argmax 预测正确，FM 最终为正。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step0_1d_shift.py'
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
from src.data import ShiftSequenceGenerator
from src.fm import FMTracker


def run_experiment(seed: int = 42) -> dict:
    """运行 Step 0 实验。"""
    torch.manual_seed(seed)

    config = SEIAConfig()
    node = SEIANode(config)
    data = ShiftSequenceGenerator(width=config.observation_frame_width)
    fm_tracker = FMTracker(window_size=config.fm_window_size)

    print("=== SEIA Step 0: 1D 位移预测 ===")
    print(f"观察帧宽度: {config.observation_frame_width}")
    print(f"预测接口宽度: {config.prediction_interface_width}")
    print(f"节点参数量: {node.param_count}")
    print(f"最大步数: {config.max_steps}")
    print(f"随机种子: {seed}")
    print()

    errors = []
    for t in range(config.max_steps):
        frame_t = data.get_frame(t)
        prediction = node.forward(frame_t)
        frame_t1 = data.get_frame(t + 1)
        pred_error = node.compute_prediction_error(prediction, frame_t1)
        loss = node.local_update(pred_error)
        fm_value = fm_tracker.record_step(
            loss, node.param_count, node.activation_count
        )
        errors.append(loss)

        # 每 64 步打印进度
        if (t + 1) % 64 == 0:
            print(
                f"步 {t+1:4d}/{config.max_steps} | "
                f"prediction_error: {loss:.6f} | "
                f"FM: {fm_value:.2e}"
            )

    # 训练后评估：全部模式
    correct_count = 0
    eval_errors = []
    print("\n=== 逐模式评估 ===")
    with torch.no_grad():
        for i in range(config.observation_frame_width):
            frame = data.get_frame(i)
            pred = node.forward(frame)
            target = data.get_frame(i + 1)
            err = torch.mean((pred - target) ** 2).item()
            eval_errors.append(err)
            pred_pos = pred.argmax().item()
            target_pos = target.argmax().item()
            ok = pred_pos == target_pos
            if ok:
                correct_count += 1
            print(
                f"  模式 {i:2d}→{(i+1)%config.observation_frame_width:2d}: "
                f"MSE={err:.6f}, 预测={pred_pos}, "
                f"{'正确' if ok else '错误'}"
            )

    accuracy = correct_count / config.observation_frame_width
    avg_eval_error = sum(eval_errors) / len(eval_errors)

    print()
    print("=== 实验结果 ===")
    print(f"预测准确率: {accuracy:.0%} ({correct_count}/{config.observation_frame_width})")
    print(f"平均评估 MSE: {avg_eval_error:.6f}")
    print(f"最终训练 prediction_error: {errors[-1]:.6f}")
    print(f"最终 FM: {fm_tracker.latest_fm:.2e}")
    print(f"准确率判定 (= 100%): {'通过' if accuracy == 1.0 else '未通过'}")
    print(f"FM 为正: {'通过' if fm_tracker.latest_fm > 0 else '未通过'}")
    print()
    print(f"注：平均 MSE={avg_eval_error:.4f} 是 8 维预测接口对 16 维 one-hot 的")
    print(f"固有重建限制，这是预测接口带宽约束的正常表现。")

    return {
        "config": {
            "observation_frame_width": config.observation_frame_width,
            "prediction_interface_width": config.prediction_interface_width,
            "learning_rate": config.learning_rate,
            "max_steps": config.max_steps,
            "fm_window_size": config.fm_window_size,
            "seed": seed,
        },
        "results": {
            "accuracy": accuracy,
            "avg_eval_error": avg_eval_error,
            "final_train_error": errors[-1],
            "final_fm": fm_tracker.latest_fm,
            "passed": accuracy == 1.0 and fm_tracker.latest_fm > 0,
            "param_count": node.param_count,
        },
        "error_history": errors,
        "fm_history": fm_tracker.fm_history,
        "node": node,
    }


def save_results(experiment: dict, checkpoint_dir: str = "data/checkpoints"):
    """保存实验结果和 checkpoint。"""
    os.makedirs(checkpoint_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 保存 checkpoint（永不归零，详见 spec §16）
    checkpoint_path = os.path.join(checkpoint_dir, f"step0_{timestamp}.pt")
    node = experiment["node"]
    torch.save(node.get_state(), checkpoint_path)
    print(f"\nCheckpoint 保存: {checkpoint_path}")

    # 保存实验日志（JSON）
    log = {
        "timestamp": timestamp,
        "config": experiment["config"],
        "results": experiment["results"],
        "error_history": experiment["error_history"],
        "fm_history": experiment["fm_history"],
    }
    log_path = os.path.join(checkpoint_dir, f"step0_{timestamp}.json")
    with open(log_path, "w") as f:
        json.dump(log, f, indent=2)
    print(f"实验日志保存: {log_path}")


def main():
    experiment = run_experiment(seed=42)
    save_results(experiment)

    if experiment["results"]["passed"]:
        print("\n*** Step 0 验证通过 ***")
        return 0
    else:
        print("\n*** Step 0 验证未通过 ***")
        return 1


if __name__ == "__main__":
    sys.exit(main())
