"""
冻结与原地挑战机制。

逐层冻结：预测误差持续低于阈值 → 冻结参数 + 快照特征身份码（spec §8.1-8.2）。
原地挑战：冻结节点误差持续偏高 → 克隆变异挑战者分时比较（spec §8.3）。
"""
import torch
from collections import deque
from enum import Enum, auto

from src.config import SEIAConfig
from src.node import SEIANode


class NodeState(Enum):
    """节点生命周期状态。"""
    ACTIVE = auto()     # 活跃训练中
    FROZEN = auto()     # 冻结（参数不更新，仍产生预测）
    CHALLENGED = auto()  # 正在被挑战


class FreezingTracker:
    """单节点的冻结状态追踪器。

    监控预测误差，判定是否满足冻结或挑战条件。
    详见 spec §8.1（冻结）、§8.3（挑战）。
    """

    def __init__(self, config: SEIAConfig):
        self.config = config
        self.state = NodeState.ACTIVE

        # 冻结条件：误差连续低于阈值的步数
        self._low_error_count: int = 0

        # 冻结时的特征身份码快照（spec §8.2）
        self.feature_identity_code: torch.Tensor | None = None

        # 挑战条件：冻结后误差连续高于阈值的步数
        self._high_error_count: int = 0

        # 挑战状态
        self.challenger: SEIANode | None = None
        self._challenger_win_count: int = 0

    def record_step(self, prediction_error: float) -> None:
        """记录每步预测误差，更新内部计数器。

        Args:
            prediction_error: 当前步预测误差
        """
        if self.state == NodeState.ACTIVE:
            self._check_freeze_condition(prediction_error)
        elif self.state == NodeState.FROZEN:
            self._check_challenge_condition(prediction_error)

    def _check_freeze_condition(self, error: float) -> None:
        """活跃节点：检查是否满足冻结条件。"""
        if error < self.config.freeze_error_threshold:
            self._low_error_count += 1
        else:
            self._low_error_count = 0

    def _check_challenge_condition(self, error: float) -> None:
        """冻结节点：检查是否满足挑战触发条件。"""
        if error > self.config.challenge_error_threshold:
            self._high_error_count += 1
        else:
            self._high_error_count = 0

    def should_freeze(self) -> bool:
        """是否应该冻结。

        条件：预测误差持续低于阈值达到 freeze_patience 步（spec §8.1）。
        """
        return (
            self.state == NodeState.ACTIVE
            and self._low_error_count >= self.config.freeze_patience
        )

    def should_challenge(self) -> bool:
        """是否应该触发挑战。

        条件：冻结后预测误差持续高于阈值达到 challenge_patience 步（spec §8.3.1）。
        """
        return (
            self.state == NodeState.FROZEN
            and self._high_error_count >= self.config.challenge_patience
        )

    def freeze(self, node: SEIANode, pi_snapshot: torch.Tensor) -> None:
        """执行冻结。

        冻结参数，快照特征身份码（spec §8.2）。
        冻结节点仍然产生预测，只是不再更新参数（spec §2.1.2）。

        Args:
            node: 要冻结的节点
            pi_snapshot: 预测接口的稳态输出模式，作为特征身份码
        """
        self.state = NodeState.FROZEN
        self.feature_identity_code = pi_snapshot.detach().clone()
        self._low_error_count = 0
        self._high_error_count = 0

        # 冻结参数：设置 requires_grad=False
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = False

    def start_challenge(self, frozen_node: SEIANode, config: SEIAConfig) -> SEIANode:
        """启动挑战过程。

        从冻结节点克隆+变异创建挑战者（spec §8.3.4）。

        Args:
            frozen_node: 被挑战的冻结节点
            config: 配置

        Returns:
            challenger: 挑战者节点
        """
        self.state = NodeState.CHALLENGED
        self._challenger_win_count = 0

        # 克隆 + 变异（spec §8.3.4 误差轻微上升 → 克隆变异）
        challenger = SEIANode(config)
        parent_state = frozen_node.get_state()

        # 先解冻以加载状态（临时）
        for module in [challenger.encoder, challenger.decoder]:
            for param in module.parameters():
                param.requires_grad = True

        challenger.load_state(parent_state)

        # 确保挑战者参数可训练
        for module in [challenger.encoder, challenger.decoder]:
            for param in module.parameters():
                param.requires_grad = True

        # 重建 optimizer（因为 load_state 覆盖了 optimizer 的状态）
        all_params = list(challenger.encoder.parameters()) + list(
            challenger.decoder.parameters()
        )
        challenger.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

        # 施加变异
        mu = config.clone_mutation_rate
        sigma = config.clone_noise_std
        for module in [challenger.encoder, challenger.decoder]:
            for param in module.parameters():
                noise = torch.randn_like(param.data) * sigma
                param.data = param.data * (1 - mu) + noise * mu

        self.challenger = challenger
        return challenger

    def record_challenge_step(
        self, frozen_error: float, challenger_error: float
    ) -> None:
        """记录挑战过程中的误差比较。

        Args:
            frozen_error: 冻结节点的预测误差
            challenger_error: 挑战者的预测误差
        """
        # 挑战者误差低于冻结节点一定比例 → 计数+1
        if challenger_error < frozen_error * (1 - self.config.challenge_win_margin):
            self._challenger_win_count += 1
        else:
            self._challenger_win_count = 0

    def challenger_wins(self) -> bool:
        """挑战者是否胜出。

        条件：挑战者持续优于冻结节点达到 challenge_win_patience 步（spec §8.3.2）。
        """
        return (
            self.state == NodeState.CHALLENGED
            and self._challenger_win_count >= self.config.challenge_win_patience
        )

    def complete_challenge(self, success: bool, node: SEIANode) -> SEIANode | None:
        """完成挑战过程。

        Args:
            success: 挑战是否成功
            node: 原冻结节点

        Returns:
            如果成功，返回挑战者节点（替代原节点）；失败返回 None。
        """
        if success and self.challenger is not None:
            # 挑战成功：挑战者取代冻结节点（spec §8.3.3）
            winner = self.challenger
            self.challenger = None
            # 重置为活跃状态（新节点需要继续训练直到自己也冻结）
            self.state = NodeState.ACTIVE
            self._low_error_count = 0
            self._high_error_count = 0
            self._challenger_win_count = 0
            return winner
        else:
            # 挑战失败：回到冻结状态
            self.challenger = None
            self.state = NodeState.FROZEN
            self._challenger_win_count = 0
            self._high_error_count = 0
            return None
