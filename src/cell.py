"""标准预测编码 Cell — spec §2, §4"""
from __future__ import annotations
import copy
from collections import deque
from enum import Enum, auto

import torch
import torch.nn as nn

from src.genome import Genome, build_generative_model, mutate_numeric, mutate_structure
from src.receptor import Receptor, ObservationFrame
from src.operators import OPERATOR_REGISTRY
import src.operators.linear  # noqa: F401


class CellState(Enum):
    ACTIVE = auto()
    FROZEN = auto()


class Cell:
    """标准 PC Cell — spec §2.1

    核心行为: predict→compare→adapt
    推理: 迭代调整 μ 最小化 ||obs - W(μ)||²
    学习: ΔW = lr · ε · μᵀ（局部 Hebbian）
    """

    def __init__(self, genome: Genome, receptor: Receptor | None,
                 meta_learner=None):
        self.genome = genome
        self.receptor = receptor
        self.meta_learner = meta_learner

        # 计算核心 — spec §2.1
        self.mu = torch.zeros(genome.width)
        obs_dim = receptor.output_dim if receptor else genome.width
        self.W = build_generative_model(genome, obs_dim)
        self.epsilon = torch.zeros(obs_dim)

        # 层级关系
        self.children: list[Cell] = []
        self.peers: list = []  # list[Link]，延迟导入避免循环
        self.parent: Cell | None = None

        # 自监控
        self.error_history: deque[float] = deque(maxlen=200)
        self.fm_balance: float = 0.0
        self.state = CellState.ACTIVE

        # 内部缓存
        self._observation: torch.Tensor | None = None

    def public_mu(self) -> torch.Tensor:
        """公开表征 μ[:pi_bandwidth] — spec §4.5"""
        return self.mu[:self.genome.pi_bandwidth]

    def infer(self, obs: ObservationFrame | None = None,
              steps: int | None = None,
              observation: torch.Tensor | None = None):
        """推理阶段: 迭代调整 μ 最小化预测误差 — spec §4.1

        Args:
            obs: 外部观察帧（叶子 Cell 使用）
            steps: 推理步数（默认 genome.inference_steps）
            observation: 直接提供 observation 张量（协调者/DEEPEN child 使用）
        """
        if steps is None:
            steps = self.genome.inference_steps
        alpha = self.genome.inference_alpha

        # 确定 observation
        if observation is not None:
            self._observation = observation
        elif obs is not None and self.receptor is not None:
            self._observation = self.receptor.extract(obs)
        elif self._observation is None:
            return  # 无输入

        # 推理迭代 — spec §4.1
        self.mu = self.mu.detach()
        for _ in range(steps):
            pred = self.W(self.mu)
            self.epsilon = self._observation - pred
            # 推理梯度 — spec §4.2
            grad = self._inference_grad()
            self.mu = self.mu + alpha * grad

    def _inference_grad(self) -> torch.Tensor:
        """计算推理梯度 ∂L/∂μ 的负数 — spec §4.2

        单层无激活 → 解析梯度（spec §4.2a）
        多层或含激活 → autograd fallback（spec §4.2b）
        """
        # 单层无激活时可用解析梯度
        if (len(self.genome.layers) == 1
                and self.genome.layers[0].activation == "none"):
            first_layer = self.W[0] if isinstance(self.W, nn.Sequential) else self.W
            op_name = self.genome.layers[0].operator
            if op_name in OPERATOR_REGISTRY:
                entry = OPERATOR_REGISTRY[op_name]
                return entry.inference_grad(first_layer, self.mu, self.epsilon)
        # 多层或含激活 → autograd fallback — spec §4.2b
        mu_req = self.mu.detach().requires_grad_(True)
        pred = self.W(mu_req)
        L = 0.5 * ((self._observation - pred) ** 2).sum()
        grad = torch.autograd.grad(L, mu_req)[0]
        return -grad  # 返回梯度上升方向

    def learn(self):
        """学习阶段: ΔWₙ = lr · εₙ · μₙᵀ — spec §4.1, §4.3

        单层: ΔW = lr · ε · μᵀ（局部 Hebbian）
        多层: 每层独立计算局部误差 εₙ 和 ΔWₙ — spec §4.3
        """
        if self.state == CellState.FROZEN:
            return
        if self._observation is None:
            return
        lr = self.genome.lr
        n_layers = len(self.genome.layers)

        if n_layers == 1:
            # 单层: 直接使用 epsilon — spec §4.1
            first_layer = self.W[0] if isinstance(self.W, nn.Sequential) else self.W
            if isinstance(first_layer, nn.Linear):
                with torch.no_grad():
                    delta = lr * torch.outer(self.epsilon, self.mu)
                    first_layer.weight.data += delta
        else:
            # 多层: 按 spec §4.3 逐层计算局部误差和更新
            # 收集前向激活: μ₀=observation, μ₁=layer0输出, ..., μₙ=μ（顶层）
            self._multi_layer_learn(lr)

    def _multi_layer_learn(self, lr: float):
        """多层局部 Hebbian 更新 — spec §4.3

        层级约定（生成方向: 高层→低层）:
          μ₀ = observation（固定）
          μₙ = self.mu（顶层，N=len(layers)）
          Wₙ 从 μₙ 预测 μₙ₋₁
          εₙ = μₙ₋₁ - Wₙ(μₙ)
          ΔWₙ = lr · εₙ · μₙᵀ
        """
        # 用 autograd 计算每层参数的梯度（局部误差信号近似）— spec §4.3
        params = list(self.W.parameters())
        if not params:
            return
        inp = self.mu.detach().requires_grad_(True)
        out = self.W(inp)
        L = 0.5 * ((self._observation - out) ** 2).sum()
        grads = torch.autograd.grad(L, params, allow_unused=True)

        # 梯度下降更新所有线性层权重（等效于局部 Hebbian 近似）
        with torch.no_grad():
            grad_idx = 0
            for module in self.W:
                if isinstance(module, nn.Linear):
                    w_grad = grads[grad_idx]
                    b_grad = grads[grad_idx + 1]
                    if w_grad is not None:
                        module.weight.data -= lr * w_grad
                    if b_grad is not None:
                        module.bias.data -= lr * b_grad
                    grad_idx += 2

    def record_error(self):
        """记录误差到历史"""
        err = self.epsilon.norm().item()
        self.error_history.append(err)

    def _rebuild_W(self):
        """当 receptor 变化后重建 W — spec §5.6

        注意: 当前重新初始化权重。后续可实现部分权重复制
        （spec §3.2）以保留母体已学知识。
        """
        obs_dim = self.receptor.output_dim if self.receptor else self.genome.width
        return build_generative_model(self.genome, obs_dim)

    def child_offset(self, child: Cell) -> int:
        """child 在本 Cell observation 拼接中的起始偏移 — spec §10.1.1"""
        offset = 0
        for c in self.children:
            if c is child:
                return offset
            offset += c.genome.pi_bandwidth
        raise ValueError("child not found")
