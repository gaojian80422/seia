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
