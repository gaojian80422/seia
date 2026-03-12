"""
Cell — SEIA 的自治分形单元。

分形核心模式：predict → compare → adapt
每个 Cell 自我监控、自我决策、自我演化。
包含子代链（纵向深度），构成递归分形。

吸收：node.py + fm.py + bifurcation.py + freezing.py 核心逻辑。
详见 spec §3.3（节点内部结构）、§2.1（学习机制）、§4（分裂）、§8（冻结）、§9（FM）。
"""
from __future__ import annotations

import statistics
from collections import deque
from dataclasses import replace
from enum import Enum, auto

import torch
import torch.nn as nn

from src.config import SEIAConfig
from src.adversarial_encoder import AdversarialEncoder


class CellState(Enum):
    """细胞生命周期状态。"""
    ACTIVE = auto()
    FROZEN = auto()


class GrowthSignal(Enum):
    """生长信号类型。"""
    NONE = auto()
    DEEPEN = auto()   # 纵向：误差平台期，当前结构预测能力饱和
    EXPAND = auto()   # 横向：PI 方差高，当前视野信息不足


class Cell:
    """自治分形单元 —— SEIA 的万物之种。

    分形模式：predict → compare → adapt
    每个 Cell 自我监控、自我决策、自我演化。
    包含子代链（纵向深度），构成递归分形。
    """

    def __init__(self, config: SEIAConfig):
        self.config = config
        self.state = CellState.ACTIVE

        # 计算核心：encoder → PI → decoder（spec §3.3）
        self.encoder = self._create_encoder(config)
        self.decoder = nn.Linear(config.pi_width, config.input_width)

        # 独立 optimizer——局部更新，禁止跨节点（spec §2.1）
        self.optimizer = torch.optim.Adam(self._pos_params(), lr=config.lr)
        self._neg_optimizer: torch.optim.Optimizer | None = None
        if config.unit_type == "adversarial":
            self._neg_optimizer = torch.optim.Adam(
                self._neg_params(), lr=config.lr * config.lr_neg_ratio
            )

        # 自监控：统一历史
        self.error_history: list[float] = []
        self.fm_history: list[float] = []
        self.fm_balance: float = 0.0
        self._pi_buffer: deque[torch.Tensor] = deque(
            maxlen=config.history_window
        )
        self._plateau_count: int = 0
        self._freeze_count: int = 0
        self._last_activation_count: int = 0
        self.identity_code: torch.Tensor | None = None

        # 自适应阈值（warmup 期自动校准）
        self._warmup_errors: list[float] = []
        self._warmup_pi_vars: list[float] = []
        self._adaptive_freeze_th: float | None = None
        self._adaptive_entropy_th: float | None = None

        # 分形子代（纵向链，spec §6 家族）
        self.children: list[Cell] = []
        self.child_links: list = []  # list[Link]，延迟导入避免循环

    @staticmethod
    def _create_encoder(config: SEIAConfig) -> nn.Module:
        """根据 unit_type 创建编码器。"""
        if config.unit_type == "adversarial":
            return AdversarialEncoder(config.input_width, config.pi_width)
        return nn.Sequential(
            nn.Linear(config.input_width, config.pi_width),
            nn.Tanh(),
        )

    def _pos_params(self) -> list[nn.Parameter]:
        """正向可训练参数（编码器正向 + 解码器）。"""
        if isinstance(self.encoder, AdversarialEncoder):
            return self.encoder.pos_parameters() + list(self.decoder.parameters())
        return list(self.encoder.parameters()) + list(self.decoder.parameters())

    def _neg_params(self) -> list[nn.Parameter]:
        """负向可训练参数（仅对抗模式有值）。"""
        if isinstance(self.encoder, AdversarialEncoder):
            return self.encoder.neg_parameters()
        return []

    def _all_params(self) -> list[nn.Parameter]:
        """所有可训练参数。"""
        return self._pos_params() + self._neg_params()

    # ===== 核心接口（分形模式）=====

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """前向预测：观察帧 → 预测下一帧。"""
        z = self.encoder(x)
        self._last_activation_count = (
            self.config.pi_width + self.config.input_width
        )
        return self.decoder(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """编码到 PI 空间。"""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """从 PI 空间解码为预测。"""
        self._last_activation_count = (
            self.config.pi_width + self.config.input_width
        )
        return self.decoder(z)

    def compute_error(
        self,
        prediction: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """计算预测误差（MSE），支持掩码/权重（spec §14 掩码机制）。"""
        err = (prediction - target) ** 2
        if mask is not None:
            return (err * mask).sum() / mask.sum()
        return err.mean()

    def learn(self, error: torch.Tensor) -> float:
        """局部梯度下降更新（spec §2.1）。冻结态跳过更新。

        对抗模式：正向参数梯度下降，负向参数梯度上升（取反梯度后 step）。
        """
        if self.state == CellState.FROZEN:
            return error.item()
        self.optimizer.zero_grad()
        if self._neg_optimizer is not None:
            self._neg_optimizer.zero_grad()
        error.backward()
        # 负向路径：取反梯度实现梯度上升
        if self._neg_optimizer is not None:
            for p in self._neg_params():
                if p.grad is not None:
                    p.grad.neg_()
            self._neg_optimizer.step()
        self.optimizer.step()
        return error.item()

    # ===== 链式前向（含子代）=====

    def forward_chain(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """链式前向：母体编码 → 子代逐层融合 → 母体解码。

        Returns:
            prediction: 预测输出
            z_effective: 最终融合后的 PI 编码
            vertical_errors: 每层纵向连接的预测误差
        """
        z = self.encode(x)
        vertical_errors: list[torch.Tensor] = []

        for child, link in zip(self.children, self.child_links):
            z_child = child.encode(z.detach())
            z_fused, _, err_a, _ = link.exchange(z, z_child.detach())
            z = z_fused
            vertical_errors.append(err_a)

        prediction = self.decode(z)
        return prediction, z, vertical_errors

    # ===== 自监控 =====

    def record(self, error: float, pi: torch.Tensor) -> None:
        """记录一步状态，更新所有自监控指标。"""
        self.error_history.append(error)
        self._pi_buffer.append(pi.detach().clone())
        self._update_fm(error)
        self._update_plateau(error)
        self._update_freeze(error)
        self._update_adaptive_thresholds(error)

    def growth_signal(self) -> GrowthSignal:
        """检测生长信号：DEEPEN（纵向）/ EXPAND（横向）/ NONE。"""
        if self.state != CellState.ACTIVE:
            return GrowthSignal.NONE
        if self._plateau_count >= self.config.plateau_patience:
            return GrowthSignal.DEEPEN
        if len(self._pi_buffer) >= self.config.history_window:
            pi_var = self._pi_variance()
            threshold = self._entropy_threshold()
            if pi_var > threshold:
                return GrowthSignal.EXPAND
        return GrowthSignal.NONE

    def should_freeze(self) -> bool:
        """是否应该冻结（spec §8.1）。"""
        return (
            self.state == CellState.ACTIVE
            and self._freeze_count >= self.config.freeze_patience
        )

    def freeze(self, pi_snapshot: torch.Tensor) -> None:
        """执行冻结：参数只读 + 快照特征身份码（spec §8.2）。"""
        self.state = CellState.FROZEN
        self.identity_code = pi_snapshot.detach().clone()
        self._freeze_count = 0
        for p in self._all_params():
            p.requires_grad = False

    # ===== 繁殖 =====

    def spawn_child(self) -> Cell:
        """纵向分裂：创建在 PI 空间工作的子代（spec §4.1.1）。"""
        from src.link import Link
        child_config = replace(self.config, input_width=self.config.pi_width)
        child = Cell(child_config)
        link = Link(self.config)
        self.children.append(child)
        self.child_links.append(link)
        self._plateau_count = 0
        return child

    def clone_mutate(self, config: SEIAConfig | None = None) -> Cell:
        """克隆+变异创建子代（spec §7.7，横向分裂用）。

        W_child = W_parent × (1 - μ) + N(0, σ²) × μ
        维度不同时只变异不复制权重。
        """
        cfg = config or self.config
        child = Cell(cfg)
        mu, sigma = cfg.clone_mu, cfg.clone_sigma

        # 维度相同时复制权重，否则只施加变异（新随机初始化）
        same_shape = (
            cfg.input_width == self.config.input_width
            and cfg.pi_width == self.config.pi_width
        )
        if same_shape:
            child.encoder.load_state_dict(self.encoder.state_dict())
            child.decoder.load_state_dict(self.decoder.state_dict())

        for p in child._all_params():
            noise = torch.randn_like(p.data) * sigma
            p.data = p.data * (1 - mu) + noise * mu
        child.optimizer = torch.optim.Adam(child._pos_params(), lr=cfg.lr)
        if cfg.unit_type == "adversarial":
            child._neg_optimizer = torch.optim.Adam(
                child._neg_params(), lr=cfg.lr * cfg.lr_neg_ratio
            )
        return child

    # ===== 状态管理 =====

    def get_state(self) -> dict:
        """保存完整状态（spec §16 持续演化，永不归零）。"""
        state = {
            "encoder": self.encoder.state_dict(),
            "decoder": self.decoder.state_dict(),
            "optimizer": self.optimizer.state_dict(),
        }
        if self._neg_optimizer is not None:
            state["neg_optimizer"] = self._neg_optimizer.state_dict()
        return state

    def load_state(self, state: dict) -> None:
        """加载状态。"""
        self.encoder.load_state_dict(state["encoder"])
        self.decoder.load_state_dict(state["decoder"])
        self.optimizer.load_state_dict(state["optimizer"])
        if self._neg_optimizer is not None and "neg_optimizer" in state:
            self._neg_optimizer.load_state_dict(state["neg_optimizer"])

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self._all_params())

    @property
    def activation_count(self) -> int:
        return self._last_activation_count

    @property
    def depth(self) -> int:
        """链深度（母体 + 子代数量）。"""
        return 1 + len(self.children)

    @property
    def latest_fm(self) -> float:
        if not self.fm_history:
            return 0.0
        return self.fm_history[-1]

    @property
    def latest_error(self) -> float:
        if not self.error_history:
            return 0.0
        return self.error_history[-1]

    # ===== 私有方法 =====

    def _update_fm(self, error: float) -> None:
        """更新 FM 值（spec §9.1）。FM = ΔAccuracy / Energy。"""
        energy = self.param_count * self._last_activation_count
        if energy == 0 or len(self.error_history) < 2:
            self.fm_history.append(0.0)
            return
        n = len(self.error_history)
        window_start = max(0, n - self.config.history_window)
        delta = self.error_history[window_start] - error
        fm = delta / energy
        self.fm_history.append(fm)
        self.fm_balance += fm

    def _update_plateau(self, error: float) -> None:
        """更新误差平台期检测（spec §4.1.1）。"""
        if len(self.error_history) < 2:
            self._plateau_count = 0
            return
        prev = self.error_history[-2]
        avg = (abs(error) + abs(prev)) / 2
        if avg < 1e-10:
            avg = 1e-10
        change_rate = abs(error - prev) / avg
        if change_rate < self.config.plateau_alpha:
            self._plateau_count += 1
        else:
            self._plateau_count = 0

    def _update_freeze(self, error: float) -> None:
        """更新冻结条件检测（spec §8.1）。"""
        if self.state != CellState.ACTIVE:
            return
        threshold = self._freeze_threshold()
        if error < threshold:
            self._freeze_count += 1
        else:
            self._freeze_count = 0

    def _update_adaptive_thresholds(self, error: float) -> None:
        """自适应阈值校准：warmup 期收集基线，结束后计算阈值。"""
        warmup_n = self.config.warmup_steps

        # 冻结阈值自适应
        if self._adaptive_freeze_th is None:
            self._warmup_errors.append(error)
            if len(self._warmup_errors) >= warmup_n:
                mean_e = statistics.mean(self._warmup_errors)
                self._adaptive_freeze_th = mean_e * self.config.freeze_ratio

        # 熵阈值自适应
        if (
            self._adaptive_entropy_th is None
            and len(self._pi_buffer) >= self.config.history_window
        ):
            pi_var = self._pi_variance()
            self._warmup_pi_vars.append(pi_var)
            if len(self._warmup_pi_vars) >= warmup_n:
                mean_v = statistics.mean(self._warmup_pi_vars)
                std_v = (
                    statistics.stdev(self._warmup_pi_vars)
                    if len(self._warmup_pi_vars) > 1
                    else 0.0
                )
                self._adaptive_entropy_th = (
                    mean_v + self.config.entropy_z * std_v
                )

    def _freeze_threshold(self) -> float:
        """冻结误差阈值（自适应优先，fallback 绝对值）。"""
        if self._adaptive_freeze_th is not None:
            return self._adaptive_freeze_th
        return 0.05

    def _entropy_threshold(self) -> float:
        """PI 方差阈值（自适应优先，fallback 绝对值）。"""
        if self._adaptive_entropy_th is not None:
            return self._adaptive_entropy_th
        return 0.01

    def _pi_variance(self) -> float:
        """PI 输出时间方差（Phase 1 熵代理，spec §4.1.2）。"""
        if len(self._pi_buffer) < 2:
            return 0.0
        stacked = torch.stack(list(self._pi_buffer))
        return stacked.var(dim=0).mean().item()
