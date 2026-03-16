# MNIST 实验管线实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 构建配置驱动的自动化实验管线，系统化测试不同参数组合以提升 MNIST 准确率至 ≥80%

**Architecture:** ExperimentConfig dataclass 描述实验参数 → ExperimentRunner 执行单次/批量实验 → sweep 脚本定义参数组合。Runner 复用现有 System/Cell/Genome 代码，不修改核心模块。

**Tech Stack:** Python 3.10+, PyTorch, 现有 SEIA v2 架构

**Spec:** `docs/superpowers/specs/2026-03-15-mnist-experiment-pipeline-design.md`

---

## Chunk 1: 数据结构与 Runner 核心

### Task 1: ExperimentConfig / EpochMetrics / ExperimentResult 数据结构

**Files:**
- Create: `experiments/__init__.py` (空文件，使 experiments 成为可导入的包)
- Create: `experiments/runner.py`
- Test: `tests/test_runner.py`

- [ ] **Step 1: 写失败测试 — 数据结构可导入**

```python
# tests/test_runner.py
"""实验管线测试"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from experiments.runner import ExperimentConfig, EpochMetrics, ExperimentResult


def test_config_defaults():
    """默认 ExperimentConfig 与 SEED_GENOME 一致"""
    cfg = ExperimentConfig(name="test")
    assert cfg.width == 32
    assert cfg.epochs == 5
    assert cfg.steps_per_epoch == 1000
    assert cfg.inference_mode == "jacobi"
    assert cfg.layers is None


def test_epoch_metrics():
    m = EpochMetrics(epoch=0, accuracy=50.0, mean_error=0.5, cell_count=1)
    assert m.accuracy == 50.0


def test_experiment_result():
    cfg = ExperimentConfig(name="test")
    m = EpochMetrics(epoch=0, accuracy=50.0, mean_error=0.5, cell_count=1)
    r = ExperimentResult(
        config=cfg, epoch_metrics=[m],
        test_accuracy=48.0, train_accuracy=50.0,
        cell_count=1, duration_seconds=10.0,
    )
    assert r.test_accuracy == 48.0
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_runner.py -v'`
Expected: FAIL — `ModuleNotFoundError: No module named 'experiments.runner'`

- [ ] **Step 3: 实现数据结构**

```python
# experiments/runner.py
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_runner.py -v'`
Expected: 3 tests PASS

- [ ] **Step 5: 提交**

```bash
git add experiments/__init__.py experiments/runner.py tests/test_runner.py
git commit -m "feat: 实验管线数据结构 ExperimentConfig/EpochMetrics/ExperimentResult"
```

---

### Task 2: ExperimentRunner.run() — config 到 System 的映射 + 训练/测试循环

**Files:**
- Modify: `experiments/runner.py`
- Test: `tests/test_runner.py`

- [ ] **Step 1: 写失败测试 — run() 基本功能**

```python
# tests/test_runner.py 追加

def test_runner_run_synthetic():
    """用合成数据跑一个极简实验，验证 run() 返回正确结构"""
    from experiments.runner import ExperimentRunner
    cfg = ExperimentConfig(
        name="synthetic_test",
        width=16,
        epochs=1,
        steps_per_epoch=10,
        test_samples=5,
        test_inference_steps=5,
    )
    runner = ExperimentRunner(synthetic=True)
    result = runner.run(cfg)
    assert isinstance(result, ExperimentResult)
    assert len(result.epoch_metrics) == 1
    assert result.epoch_metrics[0].epoch == 0
    assert 0 <= result.test_accuracy <= 100
    assert 0 <= result.train_accuracy <= 100
    assert result.cell_count >= 1
    assert result.duration_seconds >= 0


def test_runner_config_mapping():
    """验证 ExperimentConfig 正确映射到 Genome + SystemConfig"""
    from experiments.runner import ExperimentRunner
    runner = ExperimentRunner(synthetic=True)
    cfg = ExperimentConfig(name="map_test", width=64, lr=0.01, inference_steps=10)
    genome, sys_config = runner._build(cfg)
    assert genome.width == 64
    assert genome.lr == 0.01
    assert genome.inference_steps == 10
    assert sys_config.max_inference_steps == 10  # 同时映射
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_runner.py::test_runner_run_synthetic tests/test_runner.py::test_runner_config_mapping -v'`
Expected: FAIL — `ImportError: cannot import name 'ExperimentRunner'`

- [ ] **Step 3: 实现 ExperimentRunner**

在 `experiments/runner.py` 末尾追加：

```python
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

        # 测试
        test_gen = self._make_generator(train=False, seed=123)
        correct = 0
        for i in range(config.test_samples):
            input_frame, target_frame = test_gen.step()
            obs = ObservationFrame(raw=input_frame, timestamp=10000 + i)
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_runner.py -v'`
Expected: 5 tests PASS

- [ ] **Step 5: 提交**

```bash
git add experiments/runner.py tests/test_runner.py
git commit -m "feat: ExperimentRunner.run() 训练/测试循环与参数映射"
```

---

### Task 3: ExperimentRunner.sweep() — 批量执行与对比表格

**Files:**
- Modify: `experiments/runner.py`
- Test: `tests/test_runner.py`

- [ ] **Step 1: 写失败测试 — sweep 基本功能**

```python
# tests/test_runner.py 追加

def test_runner_sweep():
    """sweep 多个配置，返回结果列表"""
    from experiments.runner import ExperimentRunner
    configs = [
        ExperimentConfig(name="w=8", width=8, epochs=1, steps_per_epoch=5,
                         test_samples=3, test_inference_steps=3),
        ExperimentConfig(name="w=16", width=16, epochs=1, steps_per_epoch=5,
                         test_samples=3, test_inference_steps=3),
    ]
    runner = ExperimentRunner(synthetic=True, synthetic_n=50)
    results = runner.sweep(configs)
    assert len(results) == 2
    assert results[0].config.name == "w=8"
    assert results[1].config.name == "w=16"
```

- [ ] **Step 2: 运行测试，确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_runner.py::test_runner_sweep -v'`
Expected: FAIL — `AttributeError: 'ExperimentRunner' object has no attribute 'sweep'`

- [ ] **Step 3: 实现 sweep 和打印方法**

在 `ExperimentRunner` 类中追加：

```python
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
```

- [ ] **Step 4: 运行测试，确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -m pytest tests/test_runner.py -v'`
Expected: 6 tests PASS

- [ ] **Step 5: 提交**

```bash
git add experiments/runner.py tests/test_runner.py
git commit -m "feat: ExperimentRunner.sweep() 批量执行与对比表格"
```

---

## Chunk 2: Sweep 脚本与 Phase 1 Width 扫描

### Task 4: sweep_mnist.py — Phase 函数定义

**Files:**
- Create: `experiments/sweep_mnist.py`

- [ ] **Step 1: 创建 sweep 脚本**

```python
# experiments/sweep_mnist.py
"""MNIST 参数扫描 — 分阶段递进实验

Phase 1: Width 扫描（32→64→128→256）
Phase 2: 最优 width + 多层 PC（2/3 层）
Phase 3: 最优配置 + EXPAND 生长
Phase 4: 最优配置 + 对抗双路径

用法:
    bash -c 'source /root/gaojian/seia_env/enable && python experiments/sweep_mnist.py'
"""
import sys
import os
import copy
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.genome import LayerGene
from experiments.runner import ExperimentConfig, ExperimentRunner


def width_sweep() -> list[ExperimentConfig]:
    """Phase 1: Width 扫描"""
    return [
        ExperimentConfig(name=f"width={w}", width=w)
        for w in [32, 64, 128, 256]
    ]


def depth_sweep(best_width: int) -> list[ExperimentConfig]:
    """Phase 2: 最优 width + 多层 PC"""
    configs = []
    for n_layers in [2, 3]:
        layers = [
            LayerGene("linear", out_features=best_width, activation="tanh")
            for _ in range(n_layers)
        ]
        configs.append(ExperimentConfig(
            name=f"w={best_width}_layers={n_layers}",
            width=best_width,
            layers=layers,
        ))
    return configs


def expand_sweep(best_width: int,
                 best_layers: list[LayerGene] | None) -> list[ExperimentConfig]:
    """Phase 3: EXPAND 生长"""
    return [ExperimentConfig(
        name=f"w={best_width}_expand",
        width=best_width,
        layers=copy.deepcopy(best_layers) if best_layers else None,
        expand_warmup_min=20,
        expand_z_threshold=1.5,
    )]


def adversarial_sweep(best_width: int,
                      best_layers: list[LayerGene] | None) -> list[ExperimentConfig]:
    """Phase 4: 对抗双路径"""
    adv_layers = copy.deepcopy(best_layers) if best_layers else [
        LayerGene("linear", out_features=best_width, activation="tanh")
    ]
    for layer in adv_layers:
        layer.adversarial = True
    return [ExperimentConfig(
        name=f"w={best_width}_adversarial",
        width=best_width,
        layers=adv_layers,
    )]


def pick_best(results) -> tuple[int, list[LayerGene] | None]:
    """从结果中提取最优 width 和 layers"""
    best = max(results, key=lambda r: r.test_accuracy)
    return best.config.width, best.config.layers


if __name__ == "__main__":
    runner = ExperimentRunner()
    print("=" * 60)
    print("Phase 1: Width 扫描")
    print("=" * 60)
    results = runner.sweep(width_sweep())
    best_width, best_layers = pick_best(results)
    print(f"\n最优: width={best_width}")
    print("\n后续 Phase 请根据结果手动调用:")
    print(f"  Phase 2: depth_sweep({best_width})")
    print(f"  Phase 3: expand_sweep({best_width}, ...)")
    print(f"  Phase 4: adversarial_sweep({best_width}, ...)")
```

- [ ] **Step 2: 验证脚本语法**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python -c "import experiments.sweep_mnist; print(len(experiments.sweep_mnist.width_sweep()))"'`
Expected: 输出 `4`

- [ ] **Step 3: 提交**

```bash
git add experiments/sweep_mnist.py
git commit -m "feat: MNIST sweep 脚本 — 4 阶段实验配置函数"
```

---

### Task 5: 运行 Phase 1 Width 扫描

**Files:**
- 无代码修改，纯实验运行
- Create: `devlog/step32-findings.md`（记录实验结果）

- [ ] **Step 1: 运行 Phase 1 width 扫描**

Run: `bash -c 'source /root/gaojian/seia_env/enable && cd /root/gaojian/working/seia && python experiments/sweep_mnist.py'`
Expected: 4 个实验依次运行，输出对比表格

- [ ] **Step 2: 记录结果到 devlog**

将对比表格和关键发现写入 `devlog/step32-findings.md`，包括：
- 各 width 的训练/测试准确率
- Width 对准确率的边际效应（是否递增/饱和）
- Hebbian 单 Cell 的表达力天花板判断
- 下一步决策（是否需要多层/EXPAND）

- [ ] **Step 3: 根据结果决定后续 Phase**

基于 width 扫描结果：
- 若最优 width ≥80% → 目标达成，记录结论
- 若 <80% 且仍有上升趋势 → 可尝试更大 width
- 若 <80% 且趋势饱和 → 进入 Phase 2（多层 PC）

- [ ] **Step 4: 提交实验记录**

```bash
git add devlog/step32-findings.md
git commit -m "docs: Step 32 Phase 1 width 扫描结果"
```

---

### Task 6: 后续 Phase 实验（根据 Phase 1 结果决定）

**Files:**
- Modify: `devlog/step32-findings.md`
- Modify: `PROGRESS.md`

- [ ] **Step 1: 运行后续 Phase**

根据 Phase 1 结果选择：
```python
# Phase 2 示例
from experiments.sweep_mnist import depth_sweep
from experiments.runner import ExperimentRunner
runner = ExperimentRunner()
results = runner.sweep(depth_sweep(best_width=128))  # 替换为实际最优 width
```

- [ ] **Step 2: 记录结果追加到 devlog**

- [ ] **Step 3: 更新 PROGRESS.md**

更新当前状态、MNIST 最新准确率、待解决问题。

- [ ] **Step 4: 提交**

```bash
git add devlog/step32-findings.md PROGRESS.md
git commit -m "docs: Step 32 MNIST 准确率提升实验完成"
```
