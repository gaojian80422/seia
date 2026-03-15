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
    assert sys_config.max_inference_steps == 10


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
