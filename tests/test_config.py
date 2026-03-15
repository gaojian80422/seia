"""测试 SystemConfig 和 SeedGenome — spec §12, §3.5"""
import pytest
from src.config import SystemConfig, PARAM_CONSTRAINTS


class TestSystemConfig:
    def test_default_values(self):
        cfg = SystemConfig()
        assert cfg.meta_enabled is True
        assert cfg.max_cells == 1000
        assert cfg.max_depth == 10
        assert cfg.max_inference_steps == 50
        assert cfg.convergence_threshold == 1e-3
        assert cfg.coordinate_check_interval == 50
        assert "linear" in cfg.available_operators

    def test_custom_values(self):
        cfg = SystemConfig(meta_enabled=False, max_cells=500)
        assert cfg.meta_enabled is False
        assert cfg.max_cells == 500

    def test_device_field(self):
        cfg = SystemConfig()
        assert cfg.device == "auto"
        cfg2 = SystemConfig(device="cpu")
        assert cfg2.device == "cpu"

    def test_expand_and_recycle_fields(self):
        cfg = SystemConfig()
        assert cfg.min_receptor_length == 0
        assert cfg.si_threshold == 0.3
        assert cfg.ap_threshold == 0.01

    def test_param_constraints_have_bounds(self):
        for name, bounds in PARAM_CONSTRAINTS.items():
            assert "min" in bounds
            assert "max" in bounds
            assert bounds["min"] < bounds["max"]
