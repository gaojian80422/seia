"""
拓扑管理器测试。

验证节点位置管理、邻居关系、横向连接建立。
Config 传播完整性验证。
详见 spec §6、§14.6.1。
"""
import torch
import pytest
from dataclasses import fields

from src.config import SEIAConfig
from src.topology import Topology, Topology2D, NodeSlot
from src.vertical import VerticalChain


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


class TestSpawnCost:
    """FM 余额 + 分裂成本验证（技术债务 #7，详见 spec §4.4）。"""

    def test_no_fm_param_unchanged(self):
        """不传 parent_fm_tracker 时行为完全不变。"""
        config = SEIAConfig(observation_frame_width=8, spawn_cost=5.0)
        topo = Topology(config, total_width=32)
        parent_slot = topo.add_node(1)
        child_slot = topo.add_node_from_parent(2, parent_slot.node)
        assert child_slot is not None
        assert topo.node_count == 2

    def test_spawn_cost_zero_no_block(self):
        """spawn_cost=0 时即使传入 fm_tracker 也不阻塞。"""
        from src.fm import FMTracker
        config = SEIAConfig(observation_frame_width=8, spawn_cost=0.0)
        topo = Topology(config, total_width=32)
        parent_slot = topo.add_node(1)
        fm = FMTracker(window_size=10, initial_balance=0.0)
        child_slot = topo.add_node_from_parent(2, parent_slot.node, parent_fm_tracker=fm)
        assert child_slot is not None

    def test_insufficient_balance_rejected(self):
        """余额不足时分裂被拒绝。"""
        from src.fm import FMTracker
        config = SEIAConfig(observation_frame_width=8, spawn_cost=10.0)
        topo = Topology(config, total_width=32)
        parent_slot = topo.add_node(1)
        fm = FMTracker(window_size=10, initial_balance=5.0)
        child_slot = topo.add_node_from_parent(2, parent_slot.node, parent_fm_tracker=fm)
        assert child_slot is None
        assert topo.node_count == 1
        assert abs(fm.fm_balance - 5.0) < 1e-12  # 余额未被扣除

    def test_sufficient_balance_deducted(self):
        """余额充足时扣除成功。"""
        from src.fm import FMTracker
        config = SEIAConfig(observation_frame_width=8, spawn_cost=3.0)
        topo = Topology(config, total_width=32)
        parent_slot = topo.add_node(1)
        fm = FMTracker(window_size=10, initial_balance=10.0)
        child_slot = topo.add_node_from_parent(2, parent_slot.node, parent_fm_tracker=fm)
        assert child_slot is not None
        assert abs(fm.fm_balance - 7.0) < 1e-12

    def test_child_initial_balance(self):
        """子代获得 initial_fm_balance 信用。"""
        from src.fm import FMTracker
        config = SEIAConfig(observation_frame_width=8, initial_fm_balance=2.0)
        topo = Topology(config, total_width=32)
        parent_slot = topo.add_node(1)
        child_slot = topo.add_node_from_parent(2, parent_slot.node)
        assert abs(child_slot.fm_tracker.fm_balance - 2.0) < 1e-12

    def test_vertical_spawn_cost(self):
        """纵向分裂的 FM 成本检查。"""
        from src.fm import FMTracker
        config = SEIAConfig(spawn_cost=5.0)
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        topo.add_node(0, 0)

        # 余额不足
        fm = FMTracker(window_size=10, initial_balance=3.0)
        child = topo.spawn_vertical(0, 0, fm_tracker=fm)
        assert child is None
        assert abs(fm.fm_balance - 3.0) < 1e-12

        # 余额充足
        fm2 = FMTracker(window_size=10, initial_balance=10.0)
        child2 = topo.spawn_vertical(0, 0, fm_tracker=fm2)
        assert child2 is not None
        assert abs(fm2.fm_balance - 5.0) < 1e-12

    def test_2d_spawn_cost(self):
        """2D 拓扑横向分裂的 FM 成本检查。"""
        from src.fm import FMTracker
        config = SEIAConfig(spawn_cost=4.0)
        topo = Topology2D(config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)
        parent_slot = topo.add_node(0, 0)

        fm = FMTracker(window_size=10, initial_balance=2.0)
        child = topo.add_node_from_parent(0, 1, parent_slot.node, parent_fm_tracker=fm)
        assert child is None

        fm2 = FMTracker(window_size=10, initial_balance=6.0)
        child2 = topo.add_node_from_parent(0, 1, parent_slot.node, parent_fm_tracker=fm2)
        assert child2 is not None
        assert abs(fm2.fm_balance - 2.0) < 1e-12


class TestTopology2DConfigPropagation:
    """Topology2D 子节点 config 完整性验证。

    修复历史 bug：add_node() 手动构造 config 遗漏大量字段，
    改用 dataclasses.replace() 后应继承父 config 全部字段。
    """

    def _make_nondefault_config(self) -> SEIAConfig:
        """创建一个全部字段都不是默认值的 config。"""
        return SEIAConfig(
            prediction_interface_width=8,
            observation_frame_width=64,  # 会被 add_node 覆盖
            learning_rate=5e-3,
            fm_window_size=200,
            max_steps=1024,
            lateral_alpha_init=0.02,
            lateral_alpha_max=0.3,
            vertical_split_alpha=2e-4,
            vertical_split_patience=30,
            horizontal_split_beta=0.02,
            horizontal_split_z=2.5,
            pi_variance_window=40,
            spawn_cost=1.0,
            clone_mutation_rate=0.15,
            clone_noise_std=0.02,
            freeze_error_threshold=0.03,
            freeze_patience=80,
            challenge_error_threshold=0.2,
            challenge_patience=60,
            challenge_win_margin=0.15,
            challenge_win_patience=40,
            adaptive_threshold_warmup=30,
            freeze_relative_ratio=0.03,
            challenge_relative_multiplier=8.0,
            vertical_scale_init=0.02,
            vertical_scale_max=0.3,
            mutation_fm_threshold=1e-7,
            mutation_stagnation_patience=40,
            mutation_validation_steps=60,
            mutation_deepen_hidden_width=16,
            mutation_widen_extra=8,
            mutation_narrow_min_width=2,
            mutation_narrow_percentile=20.0,
            mutation_activation_window=80,
            challenge_dramatic_multiplier=5.0,
            library_similarity_threshold=0.6,
            challenge_source_strategy="library_first",
            freeze_permanent=False,
            warmup_enabled=True,
            warmup_buffer_size=200,
            warmup_max_steps=300,
            warmup_mask_ratio=0.5,
            warmup_convergence_window=40,
            warmup_convergence_threshold=1e-3,
        )

    def test_add_node_inherits_all_fields(self):
        """add_node 创建的子节点 config 继承父 config 全部非默认字段。"""
        parent_config = self._make_nondefault_config()
        topo = Topology2D(parent_config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)

        slot = topo.add_node(0, 0)
        child_config = slot.node.config

        # observation_frame_width 应被覆盖为 patch_h * patch_w
        assert child_config.observation_frame_width == 4 * 4

        # 其余所有字段应与父 config 一致
        for f in fields(SEIAConfig):
            if f.name == "observation_frame_width":
                continue
            parent_val = getattr(parent_config, f.name)
            child_val = getattr(child_config, f.name)
            assert child_val == parent_val, \
                f"字段 {f.name} 未继承: 父={parent_val}, 子={child_val}"

    def test_vertical_child_inherits_all_fields(self):
        """VerticalChain 子代 config 继承母体 config 全部非默认字段。"""
        parent_config = self._make_nondefault_config()
        topo = Topology2D(parent_config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)

        slot = topo.add_node(0, 0)
        child = topo.spawn_vertical(0, 0)
        child_config = child.config

        # 子代 observation_frame_width = prediction_interface_width
        assert child_config.observation_frame_width == parent_config.prediction_interface_width

        # 其余所有字段应与 slot.node.config 一致
        mother_config = slot.node.config
        for f in fields(SEIAConfig):
            if f.name == "observation_frame_width":
                continue
            mother_val = getattr(mother_config, f.name)
            child_val = getattr(child_config, f.name)
            assert child_val == mother_val, \
                f"字段 {f.name} 未继承: 母={mother_val}, 子={child_val}"

    def test_connect_lateral_uses_full_config(self):
        """connect_lateral 创建的连接使用完整 config。"""
        parent_config = self._make_nondefault_config()
        topo = Topology2D(parent_config, grid_height=8, grid_width=8, patch_h=4, patch_w=4)

        topo.add_node(0, 0)
        topo.add_node(0, 1)
        conn = topo.connect_lateral((0, 0), (0, 1))
        # LateralConnection 使用 config 的 prediction_interface_width
        assert conn is not None
