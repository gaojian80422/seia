"""实验运行器测试"""
import torch
import pytest


def test_run_single_experiment():
    from src.experiment import run_experiment
    metrics = run_experiment(
        model_type='fixed',
        n_nodes=8, d_hidden=8, k_neighbors=3,
        total_steps=20, switch_at=10,
        lr=0.01, seed=42,
    )
    assert 'losses' in metrics
    assert len(metrics['losses']) == 20


def test_run_all_variants():
    from src.experiment import run_experiment
    for model_type in ['fixed', 'dynamic', 'dynamic_mdl', 'dynamic_sym_mdl']:
        metrics = run_experiment(
            model_type=model_type,
            n_nodes=8, d_hidden=8, k_neighbors=3,
            total_steps=20, switch_at=10,
            lr=0.01, seed=42,
        )
        assert len(metrics['losses']) == 20, f"{model_type} 失败"


def test_metrics_contain_recovery_info():
    from src.experiment import run_experiment
    metrics = run_experiment(
        model_type='fixed',
        n_nodes=8, d_hidden=8, k_neighbors=3,
        total_steps=40, switch_at=20,
        lr=0.01, seed=42,
    )
    assert 'pre_switch_final_loss' in metrics
    assert 'post_switch_peak_loss' in metrics
    assert 'post_switch_final_loss' in metrics
