"""
冻结与原地挑战机制。

逐层冻结：预测误差持续低于阈值 → 冻结参数 + 快照特征身份码（spec §8.1-8.2）。
原地挑战：冻结节点误差持续偏高 → 克隆变异挑战者分时比较（spec §8.3）。
挑战者来源选择（spec §8.3.4，methodology/05）：
  - 误差轻微上升 → 克隆+变异
  - 误差剧烈飙升 → 从算子库检索
"""
from __future__ import annotations

import statistics
import torch
from collections import deque
from enum import Enum, auto
from typing import TYPE_CHECKING

from src.config import SEIAConfig
from src.node import SEIANode

if TYPE_CHECKING:
    from src.operator_library import OperatorLibrary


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

        # 冻结时的预测误差快照（用于挑战来源决策，spec §8.3.4）
        self.frozen_snapshot_error: float | None = None

        # 挑战状态
        self.challenger: SEIANode | None = None
        self._challenger_win_count: int = 0
        # 挑战者来源记录（"clone_mutate" 或 "library:op_XXXX"）
        self.challenger_source: str | None = None

        # 冻结阈值自适应（methodology/07，跟随 bifurcation.py 模式）
        self._freeze_error_warmup: list[float] = []
        self._adaptive_freeze_threshold: float | None = None

    def record_step(self, prediction_error: float) -> None:
        """记录每步预测误差，更新内部计数器。

        Args:
            prediction_error: 当前步预测误差
        """
        if self.state == NodeState.ACTIVE:
            self._update_adaptive_freeze_threshold(prediction_error)
            self._check_freeze_condition(prediction_error)
        elif self.state == NodeState.FROZEN:
            # 彻底冻结模式：跳过挑战检测，参数永久只读
            if not self.config.freeze_permanent:
                self._check_challenge_condition(prediction_error)

    def _update_adaptive_freeze_threshold(self, error: float) -> None:
        """每步收集误差 warmup 数据，warmup 完成后计算自适应冻结阈值。

        跟随 bifurcation.py 的自适应模式（methodology/07）。
        """
        if self._adaptive_freeze_threshold is not None:
            return  # 已计算完毕
        warmup_n = self.config.adaptive_threshold_warmup
        if len(self._freeze_error_warmup) < warmup_n:
            self._freeze_error_warmup.append(error)
            if len(self._freeze_error_warmup) >= warmup_n:
                mean_e = statistics.mean(self._freeze_error_warmup)
                self._adaptive_freeze_threshold = (
                    mean_e * self.config.freeze_relative_ratio
                )

    def _get_freeze_threshold(self) -> float:
        """获取冻结阈值（methodology/07）。

        warmup 完成前使用绝对值 fallback，完成后使用自适应阈值。
        """
        if self._adaptive_freeze_threshold is not None:
            return self._adaptive_freeze_threshold
        return self.config.freeze_error_threshold

    def _get_challenge_threshold(self) -> float:
        """获取挑战阈值（methodology/07）。

        有 frozen_snapshot_error 时使用 snapshot × multiplier，否则用绝对值 fallback。
        """
        if (self.frozen_snapshot_error is not None
                and self.frozen_snapshot_error > 0):
            return (self.frozen_snapshot_error
                    * self.config.challenge_relative_multiplier)
        return self.config.challenge_error_threshold

    def _check_freeze_condition(self, error: float) -> None:
        """活跃节点：检查是否满足冻结条件。"""
        if error < self._get_freeze_threshold():
            self._low_error_count += 1
        else:
            self._low_error_count = 0

    def _check_challenge_condition(self, error: float) -> None:
        """冻结节点：检查是否满足挑战触发条件。"""
        if error > self._get_challenge_threshold():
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
        彻底冻结模式下始终返回 False。
        """
        if self.config.freeze_permanent:
            return False
        return (
            self.state == NodeState.FROZEN
            and self._high_error_count >= self.config.challenge_patience
        )

    def freeze(
        self,
        node: SEIANode,
        pi_snapshot: torch.Tensor,
        frozen_error: float = 0.0,
        operator_library: OperatorLibrary | None = None,
        fm_value: float = 0.0,
        environment_tag: str = "",
    ) -> str | None:
        """执行冻结。

        冻结参数，快照特征身份码（spec §8.2）。
        冻结节点仍然产生预测，只是不再更新参数（spec §2.1.2）。
        可选自动入库（spec §12.1）。

        Args:
            node: 要冻结的节点
            pi_snapshot: 预测接口的稳态输出模式，作为特征身份码
            frozen_error: 冻结时的预测误差（用于挑战来源决策）
            operator_library: 可选算子库，非 None 则自动入库
            fm_value: 冻结时的累积 FM
            environment_tag: 环境标签

        Returns:
            operator_id: 如果入库则返回 ID，否则 None
        """
        self.state = NodeState.FROZEN
        self.feature_identity_code = pi_snapshot.detach().clone()
        self.frozen_snapshot_error = frozen_error
        self._low_error_count = 0
        self._high_error_count = 0

        # 冻结参数：设置 requires_grad=False
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = False

        # 可选自动入库
        op_id = None
        if operator_library is not None:
            op_id = operator_library.register(
                node=node,
                feature_identity_code=pi_snapshot,
                fm_value=fm_value,
                frozen_error=frozen_error,
                environment_tag=environment_tag,
            )
        return op_id

    def start_challenge(
        self,
        frozen_node: SEIANode,
        config: SEIAConfig,
        current_error: float | None = None,
        operator_library: OperatorLibrary | None = None,
    ) -> SEIANode:
        """启动挑战过程（spec §8.3.4，methodology/05）。

        挑战者来源选择：
        - 误差剧烈飙升（> frozen_error × dramatic_multiplier）且库中有相似算子 → 从库检索
        - 否则 → 克隆+变异（现有逻辑）
        - 库中无足够相似算子 → 退回克隆+变异

        Args:
            frozen_node: 被挑战的冻结节点
            config: 配置
            current_error: 当前误差（可选，用于来源决策）
            operator_library: 算子库（可选，用于库检索）

        Returns:
            challenger: 挑战者节点
        """
        self.state = NodeState.CHALLENGED
        self._challenger_win_count = 0

        # 来源决策（spec §8.3.4 + methodology/05）
        challenger = self._try_library_challenger(
            frozen_node, config, current_error, operator_library
        )

        if challenger is None:
            # 退回克隆+变异
            challenger = self._clone_mutate_challenger(frozen_node, config)
            self.challenger_source = "clone_mutate"

        self.challenger = challenger
        return challenger

    def _try_library_challenger(
        self,
        frozen_node: SEIANode,
        config: SEIAConfig,
        current_error: float | None,
        operator_library: OperatorLibrary | None,
    ) -> SEIANode | None:
        """尝试从库检索挑战者（spec §8.3.4）。

        策略由 config.challenge_source_strategy 控制：
        - "error_ratio"（默认）：仅当误差剧烈飙升时从库检索，适用于连续值域
        - "library_first"：有库就用库，适用于离散域（GoL 规则切换无"轻微"漂移）
        - "clone_only"：禁用库挑战，始终返回 None

        Returns:
            从库恢复的节点，或 None（不满足条件 / 策略为 clone_only）
        """
        strategy = config.challenge_source_strategy

        # clone_only 策略：直接退出
        if strategy == "clone_only":
            return None

        if operator_library is None:
            return None

        # error_ratio 策略：需要误差比判定
        if strategy == "error_ratio":
            if current_error is None:
                return None
            if self.frozen_snapshot_error is None or self.frozen_snapshot_error == 0:
                return None
            dramatic_ratio = current_error / self.frozen_snapshot_error
            if dramatic_ratio <= config.challenge_dramatic_multiplier:
                return None

        # library_first 策略：跳过误差比判定，直接检索

        # 用当前特征身份码检索
        if self.feature_identity_code is None:
            return None

        results = operator_library.retrieve(
            query_code=self.feature_identity_code,
            top_k=1,
            similarity_threshold=config.library_similarity_threshold,
            include_superseded=True,  # 环境回切时 SUPERSEDED 算子也可用
        )
        if not results:
            return None

        best_op_id, best_sim = results[0]
        challenger = operator_library.instantiate_node(best_op_id, config)
        if challenger is None:
            return None

        # 施加轻微变异（从库恢复后也需要适应性扰动）
        mu = config.clone_mutation_rate
        sigma = config.clone_noise_std
        for module in [challenger.encoder, challenger.decoder]:
            for param in module.parameters():
                noise = torch.randn_like(param.data) * sigma
                param.data = param.data * (1 - mu) + noise * mu

        self.challenger_source = f"library:{best_op_id}"
        return challenger

    def _clone_mutate_challenger(
        self, frozen_node: SEIANode, config: SEIAConfig
    ) -> SEIANode:
        """克隆+变异创建挑战者（原有逻辑，spec §8.3.4 误差轻微上升）。"""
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

    def complete_challenge(
        self,
        success: bool,
        node: SEIANode,
        operator_library: OperatorLibrary | None = None,
        frozen_operator_id: str | None = None,
    ) -> SEIANode | None:
        """完成挑战过程。

        Args:
            success: 挑战是否成功
            node: 原冻结节点
            operator_library: 可选算子库（成功时标记旧算子为 SUPERSEDED）
            frozen_operator_id: 被挑战的算子 ID

        Returns:
            如果成功，返回挑战者节点（替代原节点）；失败返回 None。
        """
        if success and self.challenger is not None:
            # 挑战成功：挑战者取代冻结节点（spec §8.3.3）
            winner = self.challenger
            self.challenger = None
            # 标记旧算子为 SUPERSEDED（spec §12.3）
            if operator_library is not None and frozen_operator_id is not None:
                operator_library.mark_superseded(frozen_operator_id)
            # 重置为活跃状态（新节点需要继续训练直到自己也冻结）
            self.state = NodeState.ACTIVE
            self._low_error_count = 0
            self._high_error_count = 0
            self._challenger_win_count = 0
            self.challenger_source = None
            self.frozen_snapshot_error = None
            return winner
        else:
            # 挑战失败：回到冻结状态
            self.challenger = None
            self.state = NodeState.FROZEN
            self._challenger_win_count = 0
            self._high_error_count = 0
            self.challenger_source = None
            return None
