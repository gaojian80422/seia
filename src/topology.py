"""
多节点拓扑管理。

管理节点的空间位置、邻居关系、横向连接。
1D 拓扑用于 Step 0-1，2D 拓扑用于 Step 2+。
详见 spec §6（家族）、§14.6.1（固定视野与不重叠切分）。
"""
from dataclasses import replace
from typing import Optional

from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.fm import FMTracker
from src.freezing import FreezingTracker
from src.vertical import VerticalChain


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

    def add_node_from_parent(
        self,
        position: int,
        parent: SEIANode,
        parent_fm_tracker: FMTracker | None = None,
    ) -> NodeSlot | None:
        """从母体克隆+变异创建子代节点（详见 mutation rules）。

        W_child = W_parent × (1 - μ) + N(0, σ²) × μ

        Args:
            position: 子代位置
            parent: 母体节点
            parent_fm_tracker: 可选母体 FM 追踪器，传入且 spawn_cost>0 时检查余额

        Returns:
            创建的 NodeSlot，余额不足时返回 None
        """
        import torch

        # 可选 FM 成本检查（详见 spec §4.4）
        if parent_fm_tracker is not None and self.config.spawn_cost > 0:
            if not parent_fm_tracker.try_spend(self.config.spawn_cost):
                return None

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

        # 子代初始信用
        if self.config.initial_fm_balance > 0:
            slot.fm_tracker.fm_balance = self.config.initial_fm_balance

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


class NodeSlot2D:
    """2D 拓扑中的节点槽位。

    包含节点、FM 追踪器、冻结追踪器、以及与邻居的横向连接。
    Phase 2 新增：可选的纵向链（VerticalChain）。
    """

    def __init__(
        self,
        position: tuple[int, int],
        node: SEIANode,
        fm_tracker: FMTracker,
        freezing_tracker: FreezingTracker,
    ):
        self.position = position
        self.node = node
        self.fm_tracker = fm_tracker
        self.freezing_tracker = freezing_tracker
        # Phase 2：纵向链（同一 Tile 内的纵向节点族，详见 spec §6）
        self.vertical_chain: VerticalChain | None = None


class Topology2D:
    """2D 拓扑管理器。

    管理节点在二维网格上的位置和邻居关系。
    每个节点负责输入空间的一个不重叠 2D 区域（详见 spec §14.6.1）。
    用于 Step 2（Game of Life）。
    """

    def __init__(
        self,
        config: SEIAConfig,
        grid_height: int,
        grid_width: int,
        patch_h: int,
        patch_w: int,
    ):
        """
        Args:
            config: 全局配置
            grid_height: 输入空间总高度
            grid_width: 输入空间总宽度
            patch_h: 每个节点的视野高度
            patch_w: 每个节点的视野宽度
        """
        self.config = config
        self.grid_height = grid_height
        self.grid_width = grid_width
        self.patch_h = patch_h
        self.patch_w = patch_w
        self.max_rows = grid_height // patch_h
        self.max_cols = grid_width // patch_w

        # 位置 (row, col) → 节点槽位
        self.slots: dict[tuple[int, int], NodeSlot2D] = {}
        # 连接 (pos_a, pos_b) → LateralConnection，pos_a < pos_b 字典序
        self.connections: dict[tuple[tuple[int, int], tuple[int, int]], LateralConnection] = {}

    def add_node(self, row: int, col: int) -> NodeSlot2D:
        """在指定 2D 位置创建并添加节点。

        observation_frame_width = patch_h * patch_w（展平后的 2D 视野）。
        """
        pos = (row, col)
        assert 0 <= row < self.max_rows and 0 <= col < self.max_cols, (
            f"位置 {pos} 超出范围 ({self.max_rows}, {self.max_cols})"
        )
        assert pos not in self.slots, f"位置 {pos} 已有节点"

        # 继承父 config 全部字段，仅覆盖 observation_frame_width
        frame_width = self.patch_h * self.patch_w
        node_config = replace(self.config, observation_frame_width=frame_width)

        node = SEIANode(node_config)
        fm_tracker = FMTracker(window_size=self.config.fm_window_size)
        freezing_tracker = FreezingTracker(self.config)
        slot = NodeSlot2D(
            position=pos,
            node=node,
            fm_tracker=fm_tracker,
            freezing_tracker=freezing_tracker,
        )
        self.slots[pos] = slot
        return slot

    def add_node_from_parent(
        self,
        row: int,
        col: int,
        parent: SEIANode,
        parent_fm_tracker: FMTracker | None = None,
    ) -> NodeSlot2D | None:
        """从母体克隆+变异创建子代节点。

        Args:
            row: 子代行索引
            col: 子代列索引
            parent: 母体节点
            parent_fm_tracker: 可选母体 FM 追踪器，传入且 spawn_cost>0 时检查余额

        Returns:
            创建的 NodeSlot2D，余额不足时返回 None
        """
        import torch

        # 可选 FM 成本检查（详见 spec §4.4）
        if parent_fm_tracker is not None and self.config.spawn_cost > 0:
            if not parent_fm_tracker.try_spend(self.config.spawn_cost):
                return None

        slot = self.add_node(row, col)
        child = slot.node
        mu = self.config.clone_mutation_rate
        sigma = self.config.clone_noise_std

        parent_state = parent.get_state()
        child.load_state(parent_state)

        for module in [child.encoder, child.decoder]:
            for param in module.parameters():
                noise = torch.randn_like(param.data) * sigma
                param.data = param.data * (1 - mu) + noise * mu

        # 子代初始信用
        if self.config.initial_fm_balance > 0:
            slot.fm_tracker.fm_balance = self.config.initial_fm_balance

        return slot

    def _conn_key(
        self, pos_a: tuple[int, int], pos_b: tuple[int, int]
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """返回标准化的连接键（字典序较小的在前）。"""
        return (pos_a, pos_b) if pos_a < pos_b else (pos_b, pos_a)

    def connect_lateral(
        self, pos_a: tuple[int, int], pos_b: tuple[int, int]
    ) -> LateralConnection:
        """建立两个位置间的横向连接。"""
        assert pos_a in self.slots, f"位置 {pos_a} 无节点"
        assert pos_b in self.slots, f"位置 {pos_b} 无节点"
        key = self._conn_key(pos_a, pos_b)
        if key in self.connections:
            return self.connections[key]

        # 继承父 config 全部字段
        conn = LateralConnection(self.config)
        self.connections[key] = conn
        return conn

    def get_connection(
        self, pos_a: tuple[int, int], pos_b: tuple[int, int]
    ) -> LateralConnection | None:
        """获取两个位置间的横向连接（如有）。"""
        key = self._conn_key(pos_a, pos_b)
        return self.connections.get(key)

    def get_neighbors(self, row: int, col: int) -> list[tuple[int, int]]:
        """获取指定位置的已有邻居列表（4 方向）。"""
        pos = (row, col)
        neighbors = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = row + dr, col + dc
            if (nr, nc) in self.slots:
                neighbors.append((nr, nc))
        return neighbors

    def get_empty_neighbors(self, row: int, col: int) -> list[tuple[int, int]]:
        """获取指定位置旁边的空位置列表（可用于横向分裂）。"""
        candidates = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = row + dr, col + dc
            if (
                0 <= nr < self.max_rows
                and 0 <= nc < self.max_cols
                and (nr, nc) not in self.slots
            ):
                candidates.append((nr, nc))
        return candidates

    def spawn_vertical(
        self,
        row: int,
        col: int,
        fm_tracker: FMTracker | None = None,
    ) -> SEIANode | None:
        """在指定位置触发纵向分裂，添加一个子代到纵向链。

        首次调用时创建 VerticalChain。
        详见 spec §4.1.1（纵向分裂）、§6（家族）。

        Args:
            row: 节点行索引
            col: 节点列索引
            fm_tracker: 可选 FM 追踪器，传入且 spawn_cost>0 时检查余额

        Returns:
            child: 新创建的子代节点，余额不足时返回 None
        """
        pos = (row, col)
        assert pos in self.slots, f"位置 {pos} 无节点"
        slot = self.slots[pos]

        # 可选 FM 成本检查（详见 spec §4.4）
        if fm_tracker is not None and self.config.spawn_cost > 0:
            if not fm_tracker.try_spend(self.config.spawn_cost):
                return None

        if slot.vertical_chain is None:
            slot.vertical_chain = VerticalChain(
                mother=slot.node, config=slot.node.config
            )

        return slot.vertical_chain.add_child()

    @property
    def node_count(self) -> int:
        """当前节点数量（含纵向子代）。"""
        count = len(self.slots)
        for slot in self.slots.values():
            if slot.vertical_chain is not None:
                count += len(slot.vertical_chain.children)
        return count

    @property
    def positions(self) -> list[tuple[int, int]]:
        """所有已占用位置（排序）。"""
        return sorted(self.slots.keys())
