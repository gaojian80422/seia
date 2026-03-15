"""Link 双向预测通道 — spec §9"""
from __future__ import annotations
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass
class LinkGenome:
    """Link 基因组 — spec §9.1"""
    bandwidth: int
    coupling: float = 0.01
    operator: str = "linear"


class Link:
    """双向预测通道 — spec §9.1, §9.2"""

    def __init__(self, genome: LinkGenome, device: torch.device | None = None):
        self.genome = genome
        self.device = device or torch.device("cpu")
        bw = genome.bandwidth
        self.W_ab = nn.Linear(bw, bw, bias=False).to(self.device)
        self.W_ba = nn.Linear(bw, bw, bias=False).to(self.device)
        # 小初始化
        nn.init.uniform_(self.W_ab.weight, -0.01, 0.01)
        nn.init.uniform_(self.W_ba.weight, -0.01, 0.01)
        self.flow_ab: deque[float] = deque(maxlen=100)
        self.flow_ba: deque[float] = deque(maxlen=100)
        self.fm_balance: float = 0.0

    def exchange(self, mu_a: torch.Tensor,
                 mu_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """双向预测误差交换 — spec §9.2"""
        bw = self.genome.bandwidth
        coupling = self.genome.coupling
        mu_a_pub = mu_a[:bw]
        mu_b_pub = mu_b[:bw]

        with torch.no_grad():
            pred_ab = self.W_ab(mu_a_pub)
            pred_ba = self.W_ba(mu_b_pub)
            eps_ab = mu_b_pub - pred_ab
            eps_ba = mu_a_pub - pred_ba

            mu_a_new = mu_a.clone()
            mu_b_new = mu_b.clone()
            mu_a_new[:bw] = mu_a_pub + coupling * eps_ba
            mu_b_new[:bw] = mu_b_pub + coupling * eps_ab

        self.flow_ab.append(eps_ab.norm().item())
        self.flow_ba.append(eps_ba.norm().item())
        return mu_a_new, mu_b_new

    def exchange_and_learn(self, mu_a: torch.Tensor, mu_b: torch.Tensor,
                           lr: float = 0.001) -> tuple[torch.Tensor, torch.Tensor]:
        """交换 + Hebbian 学习"""
        bw = self.genome.bandwidth
        mu_a_pub = mu_a[:bw]
        mu_b_pub = mu_b[:bw]

        pred_ab = self.W_ab(mu_a_pub)
        pred_ba = self.W_ba(mu_b_pub)
        eps_ab = mu_b_pub - pred_ab
        eps_ba = mu_a_pub - pred_ba

        with torch.no_grad():
            # Hebbian: ΔW = lr · ε · inputᵀ
            self.W_ab.weight.data += lr * torch.outer(eps_ab, mu_a_pub)
            self.W_ba.weight.data += lr * torch.outer(eps_ba, mu_b_pub)

            coupling = self.genome.coupling
            mu_a_new = mu_a.clone()
            mu_b_new = mu_b.clone()
            mu_a_new[:bw] = mu_a_pub + coupling * eps_ba
            mu_b_new[:bw] = mu_b_pub + coupling * eps_ab

        return mu_a_new, mu_b_new

    def learn(self, mu_a: torch.Tensor, mu_b: torch.Tensor,
              lr: float = 0.001):
        """仅更新预测权重，不修改 μ — Phase 3 学习阶段

        与 exchange_and_learn 的区别: 不修改 mu，仅更新 W_ab/W_ba。
        System.step() Phase 2C 调用 exchange()，Phase 3 调用 learn()。
        """
        bw = self.genome.bandwidth
        mu_a_pub = mu_a[:bw]
        mu_b_pub = mu_b[:bw]
        with torch.no_grad():
            pred_ab = self.W_ab(mu_a_pub)
            pred_ba = self.W_ba(mu_b_pub)
            eps_ab = mu_b_pub - pred_ab
            eps_ba = mu_a_pub - pred_ba
            self.W_ab.weight.data += lr * torch.outer(eps_ab, mu_a_pub)
            self.W_ba.weight.data += lr * torch.outer(eps_ba, mu_b_pub)
