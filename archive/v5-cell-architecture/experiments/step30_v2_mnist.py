# experiments/step30_v2_mnist.py — 完整替换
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
        meta_enabled=False,
        max_cells=50,
        inference_mode="jacobi",
        expand_warmup_min=30,
        expand_z_threshold=2.0,
    )
    obs_dim = 794  # 784 pixels + 10 one-hot

    system = System(obs_dim=obs_dim, config=config)

    gen = MNISTGenerator(
        perception_width=784,
        semantic_width=10,
        block_size=100,
        train=True,
        data_root="/tmp/mnist",
        input_semantic_dropout=1.0,
    )

    # 训练
    print("=== 训练 ===")
    for epoch in range(5):
        correct = 0
        total = 0
        for i in range(1000):
            input_frame, target_frame = gen.step()
            obs = ObservationFrame(raw=target_frame, timestamp=epoch * 1000 + i)
            system.step(obs)

            root = system.cells[0]
            pred = root.predict()
            pred_label = pred[-10:].argmax().item()
            true_label = target_frame[-10:].argmax().item()
            if pred_label == true_label:
                correct += 1
            total += 1

        acc = correct / total * 100
        print(f"Epoch {epoch}: acc={acc:.1f}%, cells={len(system.cells)}")

    # 测试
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
        obs = ObservationFrame(raw=input_frame, timestamp=10000 + i)
        root = system.cells[0]
        root.infer(obs, steps=20)
        pred = root.predict()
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
