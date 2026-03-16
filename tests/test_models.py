"""四种模型变体测试"""
import torch
import pytest


def test_fixed_gnn_forward():
    from src.models import FixedGNN
    model = FixedGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                     k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    assert y.shape == (4,)


def test_dynamic_gnn_forward():
    from src.models import DynamicGNN
    model = DynamicGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                       k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    assert y.shape == (4,)


def test_dynamic_gnn_pos_has_grad():
    from src.models import DynamicGNN
    model = DynamicGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                       k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    loss = y.sum()
    loss.backward()
    assert model.pos.grad is not None


def test_fixed_gnn_pos_no_grad():
    from src.models import FixedGNN
    model = FixedGNN(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                     k_neighbors=4, seed=42)
    assert not model.pos.requires_grad


def test_symmetric_kernel():
    from src.models import DynamicSymMDL
    model = DynamicSymMDL(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                          k_neighbors=4, seed=42)
    x = torch.randn(4)
    y = model(x)
    assert y.shape == (4,)


def test_all_models_param_count():
    from src.models import FixedGNN, DynamicGNN, DynamicSymMDL
    kwargs = dict(d_in=4, d_out=4, d_hidden=16, n_nodes=10,
                  k_neighbors=4, seed=42)
    m_fixed = FixedGNN(**kwargs)
    m_dyn = DynamicGNN(**kwargs)
    m_sym = DynamicSymMDL(**kwargs)

    counts = {
        'fixed': sum(p.numel() for p in m_fixed.parameters()),
        'dynamic': sum(p.numel() for p in m_dyn.parameters()),
        'sym': sum(p.numel() for p in m_sym.parameters()),
    }
    max_c = max(counts.values())
    min_c = min(counts.values())
    assert max_c / min_c < 2.0, f"参数量差异过大: {counts}"
