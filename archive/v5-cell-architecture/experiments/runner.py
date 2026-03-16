"""配置驱动的实验执行器 — 详见设计文档"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Optional

import torch

from src.genome import Genome, LayerGene, build_generative_model
from src.system import System
from src.config import SystemConfig
from src.data import MNISTGenerator
from src.receptor import ObservationFrame


@dataclass
class ExperimentConfig:
    """一次实验的完整描述"""
    name: str
    # Genome 参数
    width: int = 32
    layers: Optional[list[LayerGene]] = None
    pi_bandwidth: int = 8
    lr: float = 1e-3
    inference_steps: int = 5
    inference_alpha: float = 0.1
    # System 配置
    max_cells: int = 50
    inference_mode: str = "jacobi"
    expand_warmup_min: int = 30
    expand_z_threshold: float = 2.0
    meta_enabled: bool = False
    # 设备
    device: str = "auto"
    # 训练参数
    epochs: int = 5
    steps_per_epoch: int = 1000
    test_samples: int = 200
    test_inference_steps: int = 20


@dataclass
class EpochMetrics:
    """单 epoch 指标"""
    epoch: int
    accuracy: float
    mean_error: float
    cell_count: int


@dataclass
class ExperimentResult:
    """单次实验结果"""
    config: ExperimentConfig
    epoch_metrics: list[EpochMetrics]
    test_accuracy: float
    train_accuracy: float
    cell_count: int
    duration_seconds: float


class ExperimentRunner:
    """配置驱动的实验执行器"""

    def __init__(self, synthetic: bool = False, synthetic_n: int = 200,
                 data_root: str = "/tmp/mnist"):
        self.synthetic = synthetic
        self.synthetic_n = synthetic_n
        self.data_root = data_root

    def _build(self, config: ExperimentConfig) -> tuple[Genome, SystemConfig]:
        """ExperimentConfig → Genome + SystemConfig"""
        layers = config.layers
        if layers is None:
            layers = [LayerGene("linear", out_features=config.width, activation="tanh")]
        genome = Genome(
            layers=copy.deepcopy(layers),
            width=config.width,
            pi_bandwidth=config.pi_bandwidth,
            lr=config.lr,
            inference_steps=config.inference_steps,
            inference_alpha=config.inference_alpha,
        )
        sys_config = SystemConfig(
            meta_enabled=config.meta_enabled,
            max_cells=config.max_cells,
            inference_mode=config.inference_mode,
            expand_warmup_min=config.expand_warmup_min,
            expand_z_threshold=config.expand_z_threshold,
            max_inference_steps=config.inference_steps,
            device=config.device,
        )
        return genome, sys_config

    def _make_generator(self, train: bool, seed: int = 42) -> MNISTGenerator:
        return MNISTGenerator(
            perception_width=784,
            semantic_width=10,
            block_size=100,
            train=train,
            data_root=self.data_root,
            input_semantic_dropout=1.0,
            synthetic=self.synthetic,
            synthetic_n=self.synthetic_n,
            seed=seed,
        )

    def run(self, config: ExperimentConfig) -> ExperimentResult:
        """执行单次实验"""
        start = time.time()
        genome, sys_config = self._build(config)
        obs_dim = 794  # 784 pixels + 10 one-hot
        system = System(obs_dim=obs_dim, config=sys_config, seed_genome=genome)
        train_gen = self._make_generator(train=True)

        # 训练
        epoch_metrics = []
        for epoch in range(config.epochs):
            correct = 0
            total_error = 0.0
            for i in range(config.steps_per_epoch):
                input_frame, target_frame = train_gen.step()
                obs = ObservationFrame(
                    raw=target_frame,
                    timestamp=epoch * config.steps_per_epoch + i,
                )
                system.step(obs)
                root = system.cells[0]
                pred = root.predict()
                pred_label = pred[-10:].argmax().item()
                true_label = target_frame[-10:].argmax().item()
                if pred_label == true_label:
                    correct += 1
                total_error += root.epsilon.norm().item()

            acc = correct / config.steps_per_epoch * 100
            mean_err = total_error / config.steps_per_epoch
            epoch_metrics.append(EpochMetrics(
                epoch=epoch, accuracy=acc,
                mean_error=mean_err, cell_count=len(system.cells),
            ))
            print(f"  Epoch {epoch}: acc={acc:.1f}%, err={mean_err:.4f}, cells={len(system.cells)}")

        # 测试（直接调 cell.infer，需手动转 device）
        test_gen = self._make_generator(train=False, seed=123)
        correct = 0
        for i in range(config.test_samples):
            input_frame, target_frame = test_gen.step()
            raw = input_frame.to(system.device)
            obs = ObservationFrame(raw=raw, timestamp=10000 + i)
            root = system.cells[0]
            root.infer(obs, steps=config.test_inference_steps)
            pred = root.predict()
            pred_label = pred[-10:].argmax().item()
            true_label = target_frame[-10:].argmax().item()
            if pred_label == true_label:
                correct += 1

        test_acc = correct / config.test_samples * 100
        duration = time.time() - start

        # 清理 GPU 内存
        del system
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return ExperimentResult(
            config=config,
            epoch_metrics=epoch_metrics,
            test_accuracy=test_acc,
            train_accuracy=epoch_metrics[-1].accuracy,
            cell_count=epoch_metrics[-1].cell_count,
            duration_seconds=duration,
        )

    def sweep(self, configs: list[ExperimentConfig]) -> list[ExperimentResult]:
        """批量执行实验并打印对比表格"""
        results = []
        for config in configs:
            print(f"\n{'=' * 50}")
            print(f"运行: {config.name}")
            print(f"  width={config.width}, layers={len(config.layers) if config.layers else 1}")
            try:
                result = self.run(config)
                results.append(result)
            except Exception as e:
                print(f"  实验失败: {e}")
        if results:
            self._print_comparison(results)
        return results

    def _print_comparison(self, results: list[ExperimentResult]):
        """打印对比表格，按测试准确率降序"""
        sorted_results = sorted(results, key=lambda r: r.test_accuracy, reverse=True)
        print(f"\n{'=' * 60}")
        print("实验对比（按测试准确率降序）")
        print(f"{'=' * 60}")
        print(f"{'实验名':<20} {'训练 acc':>10} {'测试 acc':>10} {'Cells':>6} {'耗时':>8}")
        print(f"{'-' * 20} {'-' * 10} {'-' * 10} {'-' * 6} {'-' * 8}")
        for r in sorted_results:
            print(f"{r.config.name:<20} {r.train_accuracy:>9.1f}% {r.test_accuracy:>9.1f}% {r.cell_count:>6} {r.duration_seconds:>7.1f}s")
