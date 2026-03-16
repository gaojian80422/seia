# src/cell.py — 完整替换
"""标准预测编码 Cell — spec §2, §4"""
from __future__ import annotations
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
    MARKED = auto()    # 回收候选（仍正常运行，给恢复机会）— spec §6.4
    BUFFERED = auto()  # 确认回收（停止学习，等待清除）— spec §6.4


class Cell:
    """标准 PC Cell — spec §2.1

    核心行为: predict→compare→adapt
    推理: 迭代调整各层 μₙ 最小化 ||μₙ₋₁ - Wₙ(μₙ)||²
    学习: ΔWₙ = lr · εₙ · μₙᵀ（逐层 Hebbian）
    """

    def __init__(self, genome: Genome, receptor: Receptor | None,
                 meta_learner=None, device: torch.device | None = None):
        self.genome = genome
        self.receptor = receptor
        self.meta_learner = meta_learner
        self.device = device or torch.device("cpu")

        # 计算核心 — spec §2.1: 分层 PC 单元栈
        obs_dim = receptor.output_dim if receptor else genome.width
        self.pc_layers = build_generative_model(genome, obs_dim, device=self.device)

        # 层级关系
        self.children: list[Cell] = []
        self.peers: list = []  # list[Link]
        self.parent: Cell | None = None

        # 自监控
        self.error_history: deque[float] = deque(maxlen=200)
        self.mu_change_history: deque[float] = deque(maxlen=200)
        self.fm_balance: float = 0.0
        self.state = CellState.ACTIVE
        self._negative_fm_steps: int = 0
        self._plateau_steps: int = 0

        # 冻结与漂移检测 — spec §6.4
        self.frozen_error_baseline: float | None = None  # 冻结时的误差均值
        self._drift_alarm_steps: int = 0                  # 环境漂移警报计数
        self._last_awake_step: int = 0  # 最近一次唤醒的全局 step（容量压力回收用）

        # EXPAND 自适应 warmup — spec §5.1
        self._warmup_variances: list[float] = []
        self._baseline_mean: float | None = None
        self._baseline_std: float | None = None
        self._warmup_done: bool = False
        self._initial_error_mean: float | None = None  # warmup 完成时的误差均值（分化压力基线）

        # 内部缓存
        self._observation: torch.Tensor | None = None

    @property
    def mu(self) -> torch.Tensor:
        """最高层 μ — spec §2.1 对外接口"""
        return self.pc_layers[0].mu

    @mu.setter
    def mu(self, value: torch.Tensor):
        self.pc_layers[0].mu = value

    @property
    def epsilon(self) -> torch.Tensor:
        """最底层 ε（observation 级误差）— spec §2.1 对外接口"""
        return self.pc_layers[-1].epsilon

    def public_mu(self) -> torch.Tensor:
        """公开表征 μ[:pi_bandwidth] — spec §4.5"""
        return self.mu[:self.genome.pi_bandwidth]

    def compute_all_epsilons(self):
        """计算所有层的 εₙ — Jacobi Phase A 原语"""
        N = len(self.pc_layers)
        for i in range(N):
            if i < N - 1:
                mu_below = self.pc_layers[i + 1].mu
            else:
                mu_below = self._observation
            self.pc_layers[i].compute_epsilon(mu_below)

    def update_all_mus(self, top_down: torch.Tensor | None = None):
        """更新所有层的 μₙ — Jacobi Phase B 原语

        Args:
            top_down: 来自 parent Cell 的 top-down 信号（作用于最高层）
        """
        alpha = self.genome.inference_alpha
        N = len(self.pc_layers)
        for i in range(N):
            if i == 0:
                epsilon_above = top_down
            else:
                epsilon_above = self.pc_layers[i - 1].epsilon
            grad = self.pc_layers[i].inference_grad(epsilon_above)
            self.pc_layers[i].mu = (self.pc_layers[i].mu + alpha * grad).detach()

    def infer(self, obs: ObservationFrame | None = None,
              steps: int | None = None,
              observation: torch.Tensor | None = None,
              top_down: torch.Tensor | None = None):
        """完整推理循环 — spec §4.1

        Autonomous 模式和单 Cell 测试调用此方法。
        Jacobi 模式不调用此方法，由 System 调用单步原语。
        """
        if steps is None:
            steps = self.genome.inference_steps
        # 确定 observation
        if observation is not None:
            self._observation = observation
        elif obs is not None and self.receptor is not None:
            self._observation = self.receptor.extract(obs)
        elif self._observation is None:
            return
        for _ in range(steps):
            self.compute_all_epsilons()
            self.update_all_mus(top_down=top_down)
        # 最终误差反映更新后的 μ — spec §4.1
        self.compute_all_epsilons()

    def learn(self):
        """学习阶段: 每个 PCLayer 独立 Hebbian 更新 — spec §4.3"""
        if self.state == CellState.FROZEN:
            return
        if self._observation is None:
            return
        for layer in self.pc_layers:
            layer.learn(lr=self.genome.lr)

    def predict(self) -> torch.Tensor:
        """最底层的生成预测（对 observation 的预测）"""
        return self.pc_layers[-1].predict()

    def update_homeostasis(self):
        """稳态可塑性 — spec §4.5
        对每层 PCLayer 调用 update_gain，慢时间尺度管理激活水平避免 tanh 饱和
        """
        tau = self.genome.developmental.homeo_tau
        target = self.genome.developmental.homeo_target
        for layer in self.pc_layers:
            layer.update_gain(tau, target)

    def dormant_step(self):
        """休眠步：计算 ε + 单步 μ 更新，不改 W — spec §4.4

        冻结 cell 每步执行此方法替代完整推理。
        仅做一次前向计算 ε 和一步推理更新 μ（保持响应性），W 不变。
        """
        if self._observation is None:
            return
        # 一次前向：计算所有层 ε
        self.compute_all_epsilons()
        # 单步推理更新 μ（不迭代，仅一步）
        self.update_all_mus(top_down=None)
        # 再算一次 ε 反映更新后的 μ
        self.compute_all_epsilons()

    def freeze(self):
        """冻结 Cell — spec §6.4

        设置状态为 FROZEN，记录冻结时的误差均值作为漂移检测基线，
        同时重置漂移警报计数器。
        """
        self.state = CellState.FROZEN
        if len(self.error_history) > 0:
            self.frozen_error_baseline = sum(self.error_history) / len(self.error_history)
        else:
            self.frozen_error_baseline = None
        self._drift_alarm_steps = 0

    def record_error(self):
        """记录误差到历史"""
        err = self.epsilon.norm().item()
        self.error_history.append(err)

    def _rebuild_pc_layers(self):
        """当 receptor 变化后重建 pc_layers — spec §5.6"""
        obs_dim = self.receptor.output_dim if self.receptor else self.genome.width
        return build_generative_model(self.genome, obs_dim, device=self.device)

    def child_offset(self, child: Cell) -> int:
        """child 在本 Cell observation 拼接中的起始偏移 — spec §10.1.1"""
        offset = 0
        for c in self.children:
            if c is child:
                return offset
            offset += c.genome.pi_bandwidth
        raise ValueError("child not found")
