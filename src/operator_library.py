"""
算子库——冻结节点入库 + 特征身份码检索 + 实例化。

冻结节点快照存入算子库（spec §8.2），通过 PI 输出模式（特征身份码）
进行余弦相似度检索（spec §12），支持从库恢复可训练节点作为挑战者来源（spec §8.3.4）。

存储策略：deepcopy encoder/decoder（与 mutation.py:snapshot_node 一致），
因为节点可能经过 Deepen/Widen 变异导致结构不同，state_dict 无法跨结构加载。
"""
import copy
from dataclasses import dataclass, field
from enum import Enum, auto

import torch
import torch.nn as nn

from src.config import SEIAConfig
from src.node import SEIANode


class OperatorStatus(Enum):
    """算子状态（详见 spec §12.3）。"""
    ACTIVE = auto()      # 可用于检索和实例化
    SUPERSEDED = auto()   # 已被挑战者取代，保留但不参与检索


@dataclass
class OperatorEntry:
    """算子库条目（详见 spec §12.1）。

    Attributes:
        operator_id: 唯一标识符
        feature_identity_code: PI 层稳态输出模式快照（特征身份码，spec §8.2）
        encoder: deepcopy 的编码器模块
        decoder: deepcopy 的解码器模块
        fm_value: 冻结时的累积 FM 值
        frozen_error: 冻结时的预测误差（用于挑战来源决策）
        environment_tag: 环境标签（用于实验追踪）
        status: 算子状态
    """
    operator_id: str
    feature_identity_code: torch.Tensor
    encoder: nn.Module
    decoder: nn.Module
    fm_value: float = 0.0
    frozen_error: float = 0.0
    environment_tag: str = ""
    status: OperatorStatus = OperatorStatus.ACTIVE


class OperatorLibrary:
    """算子库——冻结算子的存储、检索与实例化（详见 spec §12）。

    职责：
    1. register(): 冻结节点入库（deepcopy 存储）
    2. retrieve(): 余弦相似度检索 ACTIVE 算子
    3. instantiate_node(): 从库恢复为可训练节点
    4. mark_superseded(): 挑战成功后标记旧算子
    """

    def __init__(self):
        self._entries: dict[str, OperatorEntry] = {}
        self._next_id: int = 0

    def __len__(self) -> int:
        """库中总算子数（含 SUPERSEDED）。"""
        return len(self._entries)

    @property
    def active_count(self) -> int:
        """ACTIVE 算子数。"""
        return sum(
            1 for e in self._entries.values()
            if e.status == OperatorStatus.ACTIVE
        )

    def register(
        self,
        node: SEIANode,
        feature_identity_code: torch.Tensor,
        fm_value: float = 0.0,
        frozen_error: float = 0.0,
        environment_tag: str = "",
    ) -> str:
        """冻结节点入库（spec §8.2 + §12.1）。

        存储 encoder/decoder 的 deepcopy，避免后续修改污染库中数据。

        Args:
            node: 冻结的节点
            feature_identity_code: PI 快照（特征身份码）
            fm_value: 冻结时的累积 FM
            frozen_error: 冻结时的预测误差
            environment_tag: 环境标签

        Returns:
            operator_id: 分配的唯一 ID
        """
        op_id = f"op_{self._next_id:04d}"
        self._next_id += 1

        entry = OperatorEntry(
            operator_id=op_id,
            feature_identity_code=feature_identity_code.detach().clone(),
            encoder=copy.deepcopy(node.encoder),
            decoder=copy.deepcopy(node.decoder),
            fm_value=fm_value,
            frozen_error=frozen_error,
            environment_tag=environment_tag,
            status=OperatorStatus.ACTIVE,
        )
        self._entries[op_id] = entry
        return op_id

    def retrieve(
        self,
        query_code: torch.Tensor,
        top_k: int = 1,
        similarity_threshold: float = 0.0,
        include_superseded: bool = False,
        superseded_penalty: float = 0.8,
        environment_tag: str | None = None,
    ) -> list[tuple[str, float]]:
        """余弦相似度检索算子（spec §12.2）。

        默认只检索 ACTIVE 算子。设置 include_superseded=True 可同时检索
        SUPERSEDED 算子（相似度乘以惩罚因子），用于"剧烈飙升"场景——
        宁可用旧版本也比从零开始好。

        注意：余弦相似度仅适用于同源节点（同一训练路径产生的 PI 编码）。
        不同随机种子训练的节点 PI 编码方向完全不同，跨源检索无意义（methodology/14）。

        Args:
            query_code: 查询用的特征身份码
            top_k: 返回前 k 个最相似的
            similarity_threshold: 最低相似度阈值，低于此值不返回
            include_superseded: 是否包含 SUPERSEDED 算子（相似度乘以惩罚因子）
            superseded_penalty: SUPERSEDED 算子的相似度惩罚因子（默认 0.8）
            environment_tag: 可选环境标签过滤，优先返回同标签算子

        Returns:
            [(operator_id, similarity), ...] 按相似度降序
        """
        query = query_code.detach().float()
        if query.norm() < 1e-10:
            return []

        results: list[tuple[str, float]] = []
        for entry in self._entries.values():
            if entry.status == OperatorStatus.SUPERSEDED and not include_superseded:
                continue
            stored = entry.feature_identity_code.float()
            if stored.norm() < 1e-10:
                continue
            # 余弦相似度
            sim = torch.nn.functional.cosine_similarity(
                query.unsqueeze(0), stored.unsqueeze(0)
            ).item()
            # SUPERSEDED 算子施加惩罚
            if entry.status == OperatorStatus.SUPERSEDED:
                sim *= superseded_penalty
            if sim >= similarity_threshold:
                results.append((entry.operator_id, sim))

        # 环境标签过滤：同标签优先（相同相似度时排在前面）
        if environment_tag is not None:
            results.sort(
                key=lambda x: (
                    x[1],
                    1 if self._entries[x[0]].environment_tag == environment_tag else 0,
                ),
                reverse=True,
            )
        else:
            results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def get_entry(self, operator_id: str) -> OperatorEntry | None:
        """获取指定算子条目。"""
        return self._entries.get(operator_id)

    def instantiate_node(
        self,
        operator_id: str,
        config: SEIAConfig,
    ) -> SEIANode | None:
        """从库恢复为可训练节点（spec §12.3）。

        deepcopy 库中 encoder/decoder 到新节点，确保参数可训练。

        Args:
            operator_id: 算子 ID
            config: 节点配置

        Returns:
            可训练的新节点，或 None（算子不存在）
        """
        entry = self._entries.get(operator_id)
        if entry is None:
            return None

        node = SEIANode(config)
        # deepcopy 库中模块到节点（避免污染库）
        node.encoder = copy.deepcopy(entry.encoder)
        node.decoder = copy.deepcopy(entry.decoder)

        # 确保参数可训练
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = True

        # 重建 optimizer（结构可能不同于默认节点）
        all_params = list(node.encoder.parameters()) + list(
            node.decoder.parameters()
        )
        node.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

        return node

    def mark_superseded(self, operator_id: str) -> bool:
        """标记算子为 SUPERSEDED（挑战成功后，spec §12.3）。

        Args:
            operator_id: 算子 ID

        Returns:
            True 如果成功标记，False 如果算子不存在
        """
        entry = self._entries.get(operator_id)
        if entry is None:
            return False
        entry.status = OperatorStatus.SUPERSEDED
        return True

    def reactivate(self, operator_id: str) -> bool:
        """恢复 SUPERSEDED 算子为 ACTIVE（环境回切时旧算子"复活"）。

        当 SUPERSEDED 算子被成功实例化并赢得挑战时调用。
        语义：被淘汰不是永久的，环境回切时旧算子可以复活。

        Args:
            operator_id: 算子 ID

        Returns:
            True 如果成功恢复，False 如果算子不存在或已是 ACTIVE
        """
        entry = self._entries.get(operator_id)
        if entry is None:
            return False
        if entry.status == OperatorStatus.ACTIVE:
            return False
        entry.status = OperatorStatus.ACTIVE
        return True

    def get_all_entries(self) -> list[OperatorEntry]:
        """返回所有算子条目（调试用）。"""
        return list(self._entries.values())

    def get_active_entries(self) -> list[OperatorEntry]:
        """返回所有 ACTIVE 算子条目。"""
        return [
            e for e in self._entries.values()
            if e.status == OperatorStatus.ACTIVE
        ]
