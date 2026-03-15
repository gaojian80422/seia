"""Step 30: SEIA v2 MNIST 端到端验证

成功标准:
- MNIST ≥ 80%

使用 MNISTGenerator 流式 API（step() 返回 input_frame, target_frame）。
MNISTGenerator 已处理帧构造（784 像素 + 10 one-hot = 794 维），
不需要 ImageAdapter。
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from src.system import System
from src.config import SystemConfig
from src.data import MNISTGenerator
from src.receptor import ObservationFrame


def run_experiment():
    config = SystemConfig(
        meta_enabled=False,  # 先不开元学习
        max_cells=50,
    )
    obs_dim = 794  # 784 pixels + 10 one-hot

    system = System(obs_dim=obs_dim, config=config)

    # 训练数据: input_semantic_dropout=1.0 表示输入帧语义区域掩码
    gen = MNISTGenerator(
        perception_width=784,
        semantic_width=10,
        block_size=100,
        train=True,
        data_root="/tmp/mnist",
        input_semantic_dropout=1.0,
    )

    # 训练: 使用 target_frame（含完整标签）作为 observation
    print("=== 训练 ===")
    for epoch in range(5):
        correct = 0
        total = 0
        for i in range(1000):
            input_frame, target_frame = gen.step()
            obs = ObservationFrame(raw=target_frame, timestamp=epoch * 1000 + i)
            system.step(obs)

            # 检查重建预测
            root = system.cells[0]
            pred = root.W(root.mu)
            pred_label = pred[-10:].argmax().item()
            true_label = target_frame[-10:].argmax().item()
            if pred_label == true_label:
                correct += 1
            total += 1

        acc = correct / total * 100
        print(f"Epoch {epoch}: acc={acc:.1f}%, cells={len(system.cells)}")

    # 测试: 使用 input_frame（语义区域已掩码为零）
    # 系统通过推理填补标签区域
    print("\n=== 测试 ===")
    test_gen = MNISTGenerator(
        perception_width=784,
        semantic_width=10,
        block_size=100,
        train=False,
        data_root="/tmp/mnist",
        input_semantic_dropout=1.0,
    )
    correct = 0
    total = 200
    for i in range(total):
        input_frame, target_frame = test_gen.step()
        # 仅推理，不学习
        obs = ObservationFrame(raw=input_frame, timestamp=10000 + i)
        root = system.cells[0]
        root.infer(obs, steps=20)  # 更多推理步数提高收敛
        pred = root.W(root.mu)
        pred_label = pred[-10:].argmax().item()
        true_label = target_frame[-10:].argmax().item()
        if pred_label == true_label:
            correct += 1

    acc = correct / total * 100
    print(f"测试准确率: {acc:.1f}%")
    print(f"目标: ≥80%")
    return acc


if __name__ == "__main__":
    run_experiment()
