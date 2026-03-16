"""实验运行器 — 运行单个模型的训练循环并记录指标"""
import torch
from src.task import PatternSwitchTask, MultiPatternTask
from src.models import FixedGNN, DynamicGNN, DynamicSymMDL
from src.losses import task_loss, mdl_complexity, combined_loss


def run_experiment(
    model_type: str,
    n_nodes: int = 20,
    d_hidden: int = 16,
    k_neighbors: int = 4,
    total_steps: int = 200,
    switch_at: int = 100,
    lr: float = 0.01,
    mdl_weight: float = 0.01,
    seed: int = 42,
    d_in: int = 4,
    d_out: int = 4,
) -> dict:
    """运行单次实验，返回指标字典。"""
    task = PatternSwitchTask(d_in=d_in, d_out=d_out,
                             switch_at=switch_at, seed=seed)
    x_all, y_all = task.generate(total_steps)

    model_kwargs = dict(d_in=d_in, d_out=d_out, d_hidden=d_hidden,
                        n_nodes=n_nodes, k_neighbors=k_neighbors, seed=seed)
    use_mdl = model_type in ('dynamic_mdl', 'dynamic_sym_mdl')

    if model_type == 'fixed':
        model = FixedGNN(**model_kwargs)
    elif model_type in ('dynamic', 'dynamic_mdl'):
        model = DynamicGNN(**model_kwargs)
    elif model_type == 'dynamic_sym_mdl':
        model = DynamicSymMDL(**model_kwargs)
    else:
        raise ValueError(f"未知模型类型: {model_type}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    for t in range(total_steps):
        optimizer.zero_grad()

        y_hat = model(x_all[t])
        t_loss = task_loss(y_hat, y_all[t])

        if use_mdl:
            param_norm_sq = sum((p ** 2).sum() for p in model.parameters())
            n_edges = n_nodes * k_neighbors
            mdl_l = mdl_complexity(n_edges=n_edges, param_norm_sq=param_norm_sq)
            total = combined_loss(t_loss, mdl_l, mdl_weight=mdl_weight)
        else:
            total = t_loss

        total.backward()
        optimizer.step()

        losses.append(t_loss.item())

    # 汇总指标
    window = 5
    pre_start = max(0, switch_at - window)
    pre_switch_final = sum(losses[pre_start:switch_at]) / max(1, switch_at - pre_start)

    post_end = min(switch_at + 10, total_steps)
    post_switch_peak = max(losses[switch_at:post_end]) if switch_at < total_steps else 0.0

    final_start = max(switch_at, total_steps - window)
    remaining = total_steps - switch_at
    post_switch_final = sum(losses[final_start:total_steps]) / max(1, min(window, remaining)) if remaining > 0 else 0.0

    return {
        'model_type': model_type,
        'losses': losses,
        'pre_switch_final_loss': pre_switch_final,
        'post_switch_peak_loss': post_switch_peak,
        'post_switch_final_loss': post_switch_final,
    }


def _make_model(model_type: str, model_kwargs: dict):
    """根据类型创建模型。"""
    if model_type == 'fixed':
        return FixedGNN(**model_kwargs)
    elif model_type in ('dynamic', 'dynamic_mdl'):
        return DynamicGNN(**model_kwargs)
    elif model_type == 'dynamic_sym_mdl':
        return DynamicSymMDL(**model_kwargs)
    else:
        raise ValueError(f"未知模型类型: {model_type}")


def run_multi_pattern(
    model_type: str,
    n_patterns: int = 3,
    n_nodes: int = 20,
    d_hidden: int = 16,
    d_data: int = 4,
    d_out: int = 4,
    k_neighbors: int = 4,
    total_steps: int = 600,
    lr: float = 0.005,
    mdl_weight: float = 0.005,
    seed: int = 42,
) -> dict:
    """运行多模式专化实验。"""
    task = MultiPatternTask(n_patterns=n_patterns, d_data=d_data,
                            d_out=d_out, seed=seed)
    x_all, y_all, pattern_ids = task.generate(total_steps)
    d_in = task.d_in

    model_kwargs = dict(d_in=d_in, d_out=d_out, d_hidden=d_hidden,
                        n_nodes=n_nodes, k_neighbors=k_neighbors, seed=seed)
    use_mdl = model_type in ('dynamic_mdl', 'dynamic_sym_mdl')
    model = _make_model(model_type, model_kwargs)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    per_pattern_losses = {k: [] for k in range(n_patterns)}

    for t in range(total_steps):
        optimizer.zero_grad()

        y_hat = model(x_all[t])
        t_loss = task_loss(y_hat, y_all[t])

        if use_mdl:
            param_norm_sq = sum((p ** 2).sum() for p in model.parameters())
            n_edges = n_nodes * k_neighbors
            mdl_l = mdl_complexity(n_edges=n_edges, param_norm_sq=param_norm_sq)
            total = combined_loss(t_loss, mdl_l, mdl_weight=mdl_weight)
        else:
            total = t_loss

        total.backward()
        optimizer.step()

        losses.append(t_loss.item())
        per_pattern_losses[pattern_ids[t].item()].append(t_loss.item())

    # 汇总指标
    window = 50
    final_loss = sum(losses[-window:]) / window
    early_loss = sum(losses[:window]) / window

    # 每种模式的最终损失
    pattern_final = {}
    for k in range(n_patterns):
        pl = per_pattern_losses[k]
        pattern_final[k] = sum(pl[-20:]) / max(1, min(20, len(pl)))

    # 位置漂移量（仅动态模型）
    pos_drift = 0.0
    if hasattr(model, 'pos') and isinstance(model.pos, torch.nn.Parameter):
        pos_drift = (model.pos.data - model._init_pos).norm().item()

    return {
        'model_type': model_type,
        'losses': losses,
        'early_loss': early_loss,
        'final_loss': final_loss,
        'pattern_final': pattern_final,
        'pos_drift': pos_drift,
    }
