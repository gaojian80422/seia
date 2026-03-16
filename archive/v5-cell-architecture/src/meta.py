"""元学习系统 — spec §7"""
from __future__ import annotations
from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class MetaSignals:
    """元学习输入信号 — spec §7.2"""
    eps_mean: float
    eps_trend: float
    eps_variance: float
    convergence_steps: float
    mu_change_rate: float
    fm_current: float
    fm_trend: float
    energy: float
    peer_fm_rank: float
    peer_count: float

    def to_tensor(self) -> torch.Tensor:
        return torch.tensor([
            self.eps_mean, self.eps_trend, self.eps_variance,
            self.convergence_steps, self.mu_change_rate,
            self.fm_current, self.fm_trend, self.energy,
            self.peer_fm_rank, self.peer_count,
        ])


class MetaLearner:
    """元学习器 — 学习如何学习 — spec §7

    预测编码递归应用: 预测调整效果，从元预测误差中学习。
    """

    # 输出参数名
    OUTPUT_PARAMS = ["lr", "inference_alpha", "inference_steps", "mutation_rate"]

    def __init__(self, signal_dim: int = 10, meta_lr: float = 0.01):
        self.meta_lr = meta_lr
        self.W = nn.Linear(signal_dim, len(self.OUTPUT_PARAMS), bias=True)
        nn.init.zeros_(self.W.weight)
        nn.init.zeros_(self.W.bias)
        self._last_prediction: torch.Tensor | None = None

    def suggest(self, signals: MetaSignals) -> dict[str, float]:
        """产生基因组参数的调整建议 — spec §7.3

        返回各参数的乘数（1.0 = 不变，>1 增大，<1 减小）
        """
        x = signals.to_tensor()
        with torch.no_grad():
            raw = self.W(x)
            # tanh 限制到 [-0.2, 0.2]，加 1 得到 [0.8, 1.2] — spec §7.6
            multipliers = 1.0 + 0.2 * torch.tanh(raw)
        return {
            name: multipliers[i].item()
            for i, name in enumerate(self.OUTPUT_PARAMS)
        }

    def learn(self, delta_actual: float, delta_predicted: float,
              signals: MetaSignals):
        """元学习更新 — spec §7.4"""
        meta_error = delta_actual - delta_predicted
        x = signals.to_tensor()
        with torch.no_grad():
            # Δmeta_W = +meta_lr · 元预测误差 · signalsᵀ — spec §7.4
            # meta_error 是标量，x 是 (signal_dim,)，broadcast 到 (output_dim, signal_dim)
            delta = self.meta_lr * meta_error * x.unsqueeze(0)
            self.W.weight.data += delta
