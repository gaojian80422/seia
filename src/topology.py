"""
多节点拓扑管理。

管理节点的空间位置、邻居关系、横向连接。
详见 spec §6（家族）、§14.6.1（固定视野与不重叠切分）。
"""
from typing import Optional

from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.fm import FMTracker


class NodeSlot:
    """拓扑中的一个节点槽位。

    包含节点、FM 追踪器、以及与右邻的横向连接。
    """

    def __init__(
        self,
        position: int,
        node: SEIANode,
        fm_tracker: FMTracker,
    ):
        self.position = position
        self.node = node
        self.fm_tracker = fm_tracker
        # 与右邻的横向连接（如有）
        self.lateral_right: Optional[LateralConnection] = None


class Topology:
    """一维拓扑管理器。

    管理节点在一维空间上的位置和邻居关系。
    每个节点负责输入空间的一个不重叠区域（详见 spec §14.6.1）。
    """

    def __init__(self, config: SEIAConfig, total_width: int):
        """
        Args:
            config: 全局配置
            total_width: 输入空间总宽度（如 Rule 110 的细胞数量）
        """
        self.config = config
        self.total_width = total_width
        self.view_width = config.observation_frame_width  # 每节点视野宽度
        self.max_positions = total_width // self.view_width  # 最大节点数

        # 位置 → 节点槽位
        self.slots: dict[int, NodeSlot] = {}

    def add_node(self, position: int) -> NodeSlot:
        """在指定位置创建并添加节点。

        Args:
            position: 节点位置索引（0-based）

        Returns:
            创建的 NodeSlot
        """
        assert 0 <= position < self.max_positions, (
            f"位置 {position} 超出范围 [0, {self.max_positions})"
        )
        assert position not in self.slots, f"位置 {position} 已有节点"

        node = SEIANode(self.config)
        fm_tracker = FMTracker(window_size=self.config.fm_window_size)
        slot = NodeSlot(position=position, node=node, fm_tracker=fm_tracker)
        self.slots[position] = slot
        return slot

    def add_node_from_parent(self, position: int, parent: SEIANode) -> NodeSlot:
        """从母体克隆+变异创建子代节点（详见 mutation rules）。

        W_child = W_parent × (1 - μ) + N(0, σ²) × μ

        Args:
            position: 子代位置
            parent: 母体节点

        Returns:
            创建的 NodeSlot
        """
        import torch

        slot = self.add_node(position)
        child = slot.node
        mu = self.config.clone_mutation_rate
        sigma = self.config.clone_noise_std

        # 克隆 + 变异
        parent_state = parent.get_state()
        child.load_state(parent_state)

        # 对所有参数施加变异
        for module in [child.encoder, child.decoder]:
            for param in module.parameters():
                noise = torch.randn_like(param.data) * sigma
                param.data = param.data * (1 - mu) + noise * mu

        return slot

    def connect_lateral(self, pos_a: int, pos_b: int) -> LateralConnection:
        """建立两个位置间的横向连接。

        按位置顺序存储：较小位置的 lateral_right 指向连接。

        Args:
            pos_a: 位置 A
            pos_b: 位置 B

        Returns:
            创建的 LateralConnection
        """
        assert pos_a in self.slots, f"位置 {pos_a} 无节点"
        assert pos_b in self.slots, f"位置 {pos_b} 无节点"
        left, right = min(pos_a, pos_b), max(pos_a, pos_b)

        conn = LateralConnection(self.config)
        self.slots[left].lateral_right = conn
        return conn

    def get_neighbors(self, position: int) -> list[int]:
        """获取指定位置的已有邻居位置列表。"""
        neighbors = []
        if position - 1 in self.slots:
            neighbors.append(position - 1)
        if position + 1 in self.slots:
            neighbors.append(position + 1)
        return neighbors

    def get_empty_neighbors(self, position: int) -> list[int]:
        """获取指定位置旁边的空位置列表（可用于横向分裂）。"""
        candidates = []
        if position - 1 >= 0 and position - 1 not in self.slots:
            candidates.append(position - 1)
        if position + 1 < self.max_positions and position + 1 not in self.slots:
            candidates.append(position + 1)
        return candidates

    @property
    def node_count(self) -> int:
        """当前节点数量。"""
        return len(self.slots)

    @property
    def positions(self) -> list[int]:
        """所有已占用位置（排序）。"""
        return sorted(self.slots.keys())
