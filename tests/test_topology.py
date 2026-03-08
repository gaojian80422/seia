"""
拓扑管理器测试。

验证节点位置管理、邻居关系、横向连接建立。
详见 spec §6、§14.6.1。
"""
import torch
import pytest
from src.config import SEIAConfig
from src.topology import Topology, NodeSlot


class TestTopologyBasic:
    """拓扑基本操作。"""

    def setup_method(self):
        self.config = SEIAConfig(observation_frame_width=8)
        # 总宽度 32，每节点看 8 格，最多 4 个节点
        self.topo = Topology(self.config, total_width=32)

    def test_max_positions(self):
        """最大位置数正确。"""
        assert self.topo.max_positions == 4

    def test_add_node(self):
        """添加节点。"""
        slot = self.topo.add_node(0)
        assert slot.position == 0
        assert slot.node is not None
        assert slot.fm_tracker is not None
        assert self.topo.node_count == 1

    def test_add_node_duplicate_fails(self):
        """重复位置添加失败。"""
        self.topo.add_node(0)
        with pytest.raises(AssertionError):
            self.topo.add_node(0)

    def test_add_node_out_of_range_fails(self):
        """超出范围添加失败。"""
        with pytest.raises(AssertionError):
            self.topo.add_node(5)  # max_positions=4

    def test_positions_sorted(self):
        """位置列表有序。"""
        self.topo.add_node(2)
        self.topo.add_node(0)
        self.topo.add_node(3)
        assert self.topo.positions == [0, 2, 3]

    def test_get_neighbors(self):
        """邻居查询正确。"""
        self.topo.add_node(0)
        self.topo.add_node(1)
        self.topo.add_node(3)

        assert self.topo.get_neighbors(0) == [1]
        assert self.topo.get_neighbors(1) == [0]
        assert self.topo.get_neighbors(3) == []  # 2 没有节点

    def test_get_empty_neighbors(self):
        """空邻居位置查询。"""
        self.topo.add_node(1)
        empty = self.topo.get_empty_neighbors(1)
        assert 0 in empty
        assert 2 in empty

    def test_get_empty_neighbors_edge(self):
        """边界节点的空邻居。"""
        self.topo.add_node(0)
        empty = self.topo.get_empty_neighbors(0)
        assert 0 not in [e for e in empty if e < 0]  # 无负数
        assert 1 in empty


class TestTopologyClone:
    """克隆+变异测试。"""

    def test_clone_from_parent(self):
        """从母体克隆创建子代。"""
        config = SEIAConfig(observation_frame_width=8)
        topo = Topology(config, total_width=32)

        parent_slot = topo.add_node(1)
        child_slot = topo.add_node_from_parent(2, parent_slot.node)

        assert child_slot.position == 2
        assert topo.node_count == 2

    def test_clone_has_mutation(self):
        """子代参数与母体不完全相同（有变异）。"""
        config = SEIAConfig(observation_frame_width=8)
        topo = Topology(config, total_width=32)

        parent_slot = topo.add_node(1)
        child_slot = topo.add_node_from_parent(2, parent_slot.node)

        # 至少有一个参数不完全相同
        parent_params = list(parent_slot.node.encoder.parameters())
        child_params = list(child_slot.node.encoder.parameters())

        any_different = False
        for p, c in zip(parent_params, child_params):
            if not torch.equal(p.data, c.data):
                any_different = True
                break
        assert any_different


class TestTopologyLateral:
    """横向连接建立测试。"""

    def test_connect_lateral(self):
        """建立横向连接。"""
        config = SEIAConfig(observation_frame_width=8)
        topo = Topology(config, total_width=32)

        topo.add_node(0)
        topo.add_node(1)
        conn = topo.connect_lateral(0, 1)

        assert conn is not None
        assert topo.slots[0].lateral_right is conn

    def test_connect_without_node_fails(self):
        """无节点位置连接失败。"""
        config = SEIAConfig(observation_frame_width=8)
        topo = Topology(config, total_width=32)

        topo.add_node(0)
        with pytest.raises(AssertionError):
            topo.connect_lateral(0, 1)
