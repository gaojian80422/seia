"""实验管线测试"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from experiments.runner import ExperimentConfig, EpochMetrics, ExperimentResult


def test_config_defaults():
    """默认 ExperimentConfig 的 Genome 参数与 SEED_GENOME 一致"""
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
