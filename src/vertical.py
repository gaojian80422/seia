"""
纵向连接与纵向链管理。

母体→子代的预测误差交换，同一 Tile 内加深层级。
类比 lateral.py（横向连接），但方向是纵向（同 Tile，加深）。
详见 spec §4.1.1（纵向分裂触发）、§5.1（纵向连接）、§6（家族）。
"""
import torch
import torch.nn as nn

from src.config import SEIAConfig
from src.node import SEIANode
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger


class VerticalConnection:
    """母体→子代的纵向连接。

    母体预测子代的 PI 输出，预测误差驱动融合。
    缩放系数 s 可学习，初始 ~0.01（"几乎不说话"开始）。
    详见 spec §5.1 纵向连接数学定义。
    """

    def __init__(self, config: SEIAConfig):
        pi_width = config.prediction_interface_width

        # 母体预测子代 PI 的线性头
        self.prediction_head = nn.Linear(pi_width, pi_width, bias=False)

        # 缩放系数 s，可学习，初始 ~0.01
        self.scale = nn.Parameter(
            torch.tensor(config.vertical_scale_init)
        )
        self.scale_max = config.vertical_scale_max

    def forward(
        self,
        z_mother: torch.Tensor,
        z_child: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """纵向预测误差交换与融合。

        母体预测子代 PI → 计算误差 → 缩放融合回母体。

        Args:
            z_mother: 母体 PI 编码，形状 (pi_width,)
            z_child: 子代 PI 编码，形状 (pi_width,)，应已 detach

        Returns:
            z_effective: 融合后的母体 PI 编码
            vertical_pred_error: 纵向预测误差（标量 MSE）
        """
        pred = self.prediction_head(z_mother)
        err = z_child - pred
        s = self.scale.clamp(-self.scale_max, self.scale_max)
        z_effective = z_mother + s * err
        vertical_pred_error = (err ** 2).mean()
        return z_effective, vertical_pred_error

    def parameters(self) -> list[nn.Parameter]:
        """返回所有可学习参数，供 optimizer 使用。"""
        params = list(self.prediction_head.parameters())
        params.append(self.scale)
        return params


class VerticalChain:
    """纵向节点链（家族），管理同一 Tile 内的母体和子代。

    母体处理原始观察帧（obs_width=64），子代在 PI 空间工作（obs_width=pi_width=8）。
    支持多层深度：每个子代编码前一层的 PI 输出。
    详见 spec §6（家族）、architecture.md 分裂章节。
    """

    def __init__(self, mother: SEIANode, config: SEIAConfig):
        """
        Args:
            mother: 母体节点（obs_width=原始观察帧宽度）
            config: 母体的配置（含原始 observation_frame_width）
        """
        self.mother = mother
        self.config = config
        self.children: list[SEIANode] = []
        self.connections: list[VerticalConnection] = []
        self.child_fm_trackers: list[FMTracker] = []
        self.child_bifurcation_triggers: list[BifurcationTrigger] = []

    def _make_child_config(self) -> SEIAConfig:
        """创建子代配置：obs_width = pi_width。"""
        pi_width = self.config.prediction_interface_width
        return SEIAConfig(
            prediction_interface_width=pi_width,
            observation_frame_width=pi_width,  # 子代在 PI 空间工作
            learning_rate=self.config.learning_rate,
            fm_window_size=self.config.fm_window_size,
            vertical_split_alpha=self.config.vertical_split_alpha,
            vertical_split_patience=self.config.vertical_split_patience,
            horizontal_split_beta=self.config.horizontal_split_beta,
            pi_variance_window=self.config.pi_variance_window,
            freeze_error_threshold=self.config.freeze_error_threshold,
            freeze_patience=self.config.freeze_patience,
            challenge_error_threshold=self.config.challenge_error_threshold,
            challenge_patience=self.config.challenge_patience,
            challenge_win_margin=self.config.challenge_win_margin,
            challenge_win_patience=self.config.challenge_win_patience,
            clone_mutation_rate=self.config.clone_mutation_rate,
            clone_noise_std=self.config.clone_noise_std,
            vertical_scale_init=self.config.vertical_scale_init,
            vertical_scale_max=self.config.vertical_scale_max,
            adaptive_threshold_warmup=self.config.adaptive_threshold_warmup,
            freeze_relative_ratio=self.config.freeze_relative_ratio,
            challenge_relative_multiplier=self.config.challenge_relative_multiplier,
        )

    def add_child(self) -> SEIANode:
        """添加一个新的子代节点。

        子代 obs_width = pi_width，工作在 PI 空间。
        同时创建纵向连接。

        Returns:
            child: 新创建的子代节点
        """
        child_config = self._make_child_config()
        child = SEIANode(child_config)
        conn = VerticalConnection(self.config)
        fm_tracker = FMTracker(window_size=self.config.fm_window_size)
        bif_trigger = BifurcationTrigger(child_config)

        self.children.append(child)
        self.connections.append(conn)
        self.child_fm_trackers.append(fm_tracker)
        self.child_bifurcation_triggers.append(bif_trigger)
        return child

    @property
    def depth(self) -> int:
        """链深度（母体 + 子代数量）。"""
        return 1 + len(self.children)

    def forward_chain(
        self, observation: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]:
        """链式前向传播。

        1. 母体编码观察帧 → PI 表示 z
        2. 每层子代编码 z（detach），纵向连接融合
        3. 母体解码最终 z → 预测

        Args:
            observation: 观察帧，形状 (obs_width,)

        Returns:
            prediction: 预测输出，形状 (obs_width,)
            z_effective: 最终融合后的 PI 编码
            vertical_errors: 每层纵向连接的预测误差列表
        """
        z = self.mother.encode(observation)
        vertical_errors = []

        for child, conn in zip(self.children, self.connections):
            z_child = child.encode(z.detach())
            z, v_err = conn.forward(z, z_child.detach())
            vertical_errors.append(v_err)

        prediction = self.mother.decode(z)
        return prediction, z, vertical_errors