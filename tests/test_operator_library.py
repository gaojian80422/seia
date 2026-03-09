"""
算子库单元测试。

入库、检索、状态管理、实例化的独立验证。
"""
import pytest
import torch
import torch.nn as nn
import copy

from src.config import SEIAConfig
from src.node import SEIANode
from src.operator_library import OperatorLibrary, OperatorEntry, OperatorStatus


PI_WIDTH = 8
OBS_WIDTH = 16


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=OBS_WIDTH,
        learning_rate=1e-2,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_node(**overrides) -> SEIANode:
    return SEIANode(make_config(**overrides))


# ====== OperatorLibrary 基础 ======

class TestOperatorLibraryBasic:
    """算子库基本操作。"""

    def test_empty_library(self):
        """空库初始状态。"""
        lib = OperatorLibrary()
        assert len(lib) == 0
        assert lib.active_count == 0

    def test_register_single(self):
        """单个算子入库。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.randn(PI_WIDTH)
        op_id = lib.register(node, fic, fm_value=1.0, frozen_error=0.01)

        assert op_id == "op_0000"
        assert len(lib) == 1
        assert lib.active_count == 1

    def test_register_multiple(self):
        """多个算子入库，ID 自增。"""
        lib = OperatorLibrary()
        ids = []
        for i in range(3):
            node = make_node()
            fic = torch.randn(PI_WIDTH)
            ids.append(lib.register(node, fic, fm_value=float(i)))

        assert ids == ["op_0000", "op_0001", "op_0002"]
        assert len(lib) == 3

    def test_register_deepcopy_isolation(self):
        """入库后修改原节点不影响库中数据（deepcopy 隔离）。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.randn(PI_WIDTH)

        # 记录入库前的权重
        original_weight = node.encoder[0].weight.data.clone()
        op_id = lib.register(node, fic)

        # 修改原节点权重
        node.encoder[0].weight.data.fill_(999.0)

        # 库中权重不受影响
        entry = lib.get_entry(op_id)
        assert entry is not None
        lib_weight = list(entry.encoder.parameters())[0].data
        assert not torch.allclose(lib_weight, torch.tensor(999.0))
        assert torch.allclose(lib_weight, original_weight)

    def test_register_with_metadata(self):
        """入库时附带元数据。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.randn(PI_WIDTH)
        op_id = lib.register(
            node, fic,
            fm_value=2.5,
            frozen_error=0.005,
            environment_tag="B3/S23",
        )

        entry = lib.get_entry(op_id)
        assert entry.fm_value == 2.5
        assert entry.frozen_error == 0.005
        assert entry.environment_tag == "B3/S23"
        assert entry.status == OperatorStatus.ACTIVE

    def test_fic_deepcopy_isolation(self):
        """特征身份码入库后修改原 tensor 不影响库。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.randn(PI_WIDTH)
        original_fic = fic.clone()

        op_id = lib.register(node, fic)
        fic.fill_(0.0)  # 修改原 tensor

        entry = lib.get_entry(op_id)
        assert torch.allclose(entry.feature_identity_code, original_fic)


# ====== 检索 ======

class TestOperatorLibraryRetrieve:
    """余弦相似度检索。"""

    def test_retrieve_empty(self):
        """空库检索返回空列表。"""
        lib = OperatorLibrary()
        query = torch.randn(PI_WIDTH)
        results = lib.retrieve(query, top_k=3)
        assert results == []

    def test_retrieve_single_match(self):
        """单个算子的检索。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        lib.register(node, fic)

        # 相同方向的查询
        query = torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        results = lib.retrieve(query, top_k=1)
        assert len(results) == 1
        assert results[0][0] == "op_0000"
        assert results[0][1] == pytest.approx(1.0, abs=1e-5)  # 余弦相似度 = 1

    def test_retrieve_orthogonal(self):
        """正交向量相似度为 0。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        lib.register(node, fic)

        # 正交查询
        query = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        results = lib.retrieve(query, top_k=1, similarity_threshold=0.5)
        assert results == []  # 低于阈值

    def test_retrieve_ranking(self):
        """多个算子的排序。"""
        lib = OperatorLibrary()
        node = make_node()

        # 三个不同方向的算子
        lib.register(node, torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0]))
        lib.register(node, torch.tensor([1.0, 1.0, 0, 0, 0, 0, 0, 0]))
        lib.register(node, torch.tensor([0, 0, 0, 0, 0, 0, 0, 1.0]))

        # 查询接近第一个
        query = torch.tensor([1.0, 0.1, 0, 0, 0, 0, 0, 0])
        results = lib.retrieve(query, top_k=3)

        assert len(results) == 3
        # op_0000 和 op_0001 应排在前面（与查询方向更近）
        ids = [r[0] for r in results]
        assert ids[0] == "op_0000"  # 最相似
        # op_0002 应排在最后
        assert ids[-1] == "op_0002"

    def test_retrieve_top_k(self):
        """top_k 限制返回数量。"""
        lib = OperatorLibrary()
        node = make_node()
        for i in range(5):
            fic = torch.randn(PI_WIDTH)
            lib.register(node, fic)

        query = torch.randn(PI_WIDTH)
        results = lib.retrieve(query, top_k=2)
        assert len(results) <= 2

    def test_retrieve_similarity_threshold(self):
        """相似度阈值过滤。"""
        lib = OperatorLibrary()
        node = make_node()
        lib.register(node, torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0]))

        # 反向查询，相似度为 -1
        query = torch.tensor([-1.0, 0, 0, 0, 0, 0, 0, 0])
        results = lib.retrieve(query, top_k=1, similarity_threshold=0.0)
        assert results == []

    def test_retrieve_skips_superseded(self):
        """检索跳过 SUPERSEDED 算子。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        op_id = lib.register(node, fic)
        lib.mark_superseded(op_id)

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        results = lib.retrieve(query, top_k=1)
        assert results == []

    def test_retrieve_zero_query(self):
        """零向量查询返回空。"""
        lib = OperatorLibrary()
        node = make_node()
        lib.register(node, torch.randn(PI_WIDTH))

        results = lib.retrieve(torch.zeros(PI_WIDTH))
        assert results == []

    def test_retrieve_zero_fic(self):
        """零向量特征身份码的算子不参与检索。"""
        lib = OperatorLibrary()
        node = make_node()
        lib.register(node, torch.zeros(PI_WIDTH))

        results = lib.retrieve(torch.randn(PI_WIDTH))
        assert results == []


# ====== 状态管理 ======

class TestOperatorStatus:
    """算子状态管理。"""

    def test_mark_superseded(self):
        """标记为 SUPERSEDED。"""
        lib = OperatorLibrary()
        node = make_node()
        op_id = lib.register(node, torch.randn(PI_WIDTH))

        assert lib.mark_superseded(op_id) is True
        entry = lib.get_entry(op_id)
        assert entry.status == OperatorStatus.SUPERSEDED
        assert lib.active_count == 0
        assert len(lib) == 1  # 仍在库中

    def test_mark_nonexistent(self):
        """标记不存在的算子返回 False。"""
        lib = OperatorLibrary()
        assert lib.mark_superseded("op_9999") is False

    def test_active_count_after_supersede(self):
        """SUPERSEDED 后 active_count 减少。"""
        lib = OperatorLibrary()
        node = make_node()
        op1 = lib.register(node, torch.randn(PI_WIDTH))
        op2 = lib.register(node, torch.randn(PI_WIDTH))
        assert lib.active_count == 2

        lib.mark_superseded(op1)
        assert lib.active_count == 1

    def test_get_active_entries(self):
        """获取所有 ACTIVE 条目。"""
        lib = OperatorLibrary()
        node = make_node()
        op1 = lib.register(node, torch.randn(PI_WIDTH))
        op2 = lib.register(node, torch.randn(PI_WIDTH))
        lib.mark_superseded(op1)

        active = lib.get_active_entries()
        assert len(active) == 1
        assert active[0].operator_id == op2

    def test_get_all_entries(self):
        """获取全部条目。"""
        lib = OperatorLibrary()
        node = make_node()
        lib.register(node, torch.randn(PI_WIDTH))
        lib.register(node, torch.randn(PI_WIDTH))

        all_entries = lib.get_all_entries()
        assert len(all_entries) == 2


# ====== 实例化 ======

class TestOperatorInstantiate:
    """从库实例化可训练节点。"""

    def test_instantiate_basic(self):
        """基本实例化：从库恢复可训练节点。"""
        lib = OperatorLibrary()
        config = make_config()
        node = make_node()

        # 训练几步让权重变化
        for _ in range(10):
            x = torch.randn(OBS_WIDTH)
            pred = node.forward(x)
            err = node.compute_prediction_error(pred, torch.randn(OBS_WIDTH))
            node.local_update(err)

        fic = torch.randn(PI_WIDTH)
        op_id = lib.register(node, fic)

        # 实例化
        restored = lib.instantiate_node(op_id, config)
        assert restored is not None

        # 参数可训练
        for param in restored.encoder.parameters():
            assert param.requires_grad is True
        for param in restored.decoder.parameters():
            assert param.requires_grad is True

    def test_instantiate_preserves_weights(self):
        """实例化保留库中权重。"""
        lib = OperatorLibrary()
        config = make_config()
        node = make_node()

        # 修改权重到已知值
        with torch.no_grad():
            node.encoder[0].weight.data.fill_(0.42)

        fic = torch.randn(PI_WIDTH)
        op_id = lib.register(node, fic)
        restored = lib.instantiate_node(op_id, config)

        # 检查权重一致
        restored_weight = list(restored.encoder.parameters())[0].data
        assert torch.allclose(restored_weight, torch.tensor(0.42))

    def test_instantiate_deepcopy_isolation(self):
        """实例化后修改恢复节点不影响库。"""
        lib = OperatorLibrary()
        config = make_config()
        node = make_node()
        fic = torch.randn(PI_WIDTH)

        op_id = lib.register(node, fic)
        restored = lib.instantiate_node(op_id, config)

        # 修改恢复节点
        with torch.no_grad():
            list(restored.encoder.parameters())[0].data.fill_(999.0)

        # 库中不受影响
        entry = lib.get_entry(op_id)
        lib_weight = list(entry.encoder.parameters())[0].data
        assert not torch.allclose(lib_weight, torch.tensor(999.0))

    def test_instantiate_can_train(self):
        """实例化的节点可以正常训练。"""
        lib = OperatorLibrary()
        config = make_config()
        node = make_node()
        fic = torch.randn(PI_WIDTH)

        op_id = lib.register(node, fic)
        restored = lib.instantiate_node(op_id, config)

        # 训练不报错
        x = torch.randn(OBS_WIDTH)
        pred = restored.forward(x)
        err = restored.compute_prediction_error(pred, torch.randn(OBS_WIDTH))
        loss = restored.local_update(err)
        assert isinstance(loss, float)
        assert loss > 0

    def test_instantiate_nonexistent(self):
        """实例化不存在的算子返回 None。"""
        lib = OperatorLibrary()
        config = make_config()
        result = lib.instantiate_node("op_9999", config)
        assert result is None

    def test_instantiate_with_mutated_structure(self):
        """变异后节点入库，实例化保留结构。"""
        from src.mutation import mutate_deepen

        lib = OperatorLibrary()
        config = make_config()
        node = make_node()

        # 对节点加深
        mutate_deepen(node, "encoder", hidden_width=PI_WIDTH)
        assert isinstance(node.encoder, nn.Sequential)
        # 记录结构
        n_params_before = node.param_count

        fic = torch.randn(PI_WIDTH)
        op_id = lib.register(node, fic)

        # 实例化
        restored = lib.instantiate_node(op_id, config)
        assert restored is not None
        assert isinstance(restored.encoder, nn.Sequential)
        assert restored.param_count == n_params_before

        # 可以训练
        x = torch.randn(OBS_WIDTH)
        pred = restored.forward(x)
        err = restored.compute_prediction_error(pred, torch.randn(OBS_WIDTH))
        restored.local_update(err)


# ====== P4：SUPERSEDED 检索与复活 ======

class TestRetrieveIncludeSuperseded:
    """retrieve(include_superseded=True) 行为验证。"""

    def test_include_superseded_returns_superseded(self):
        """include_superseded=True 返回 SUPERSEDED 算子。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        op_id = lib.register(node, fic)
        lib.mark_superseded(op_id)

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        # 默认不返回
        assert lib.retrieve(query, top_k=1) == []
        # include_superseded 返回
        results = lib.retrieve(query, top_k=1, include_superseded=True)
        assert len(results) == 1
        assert results[0][0] == op_id

    def test_superseded_penalty_applied(self):
        """SUPERSEDED 算子相似度被惩罚。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        op_id = lib.register(node, fic)
        lib.mark_superseded(op_id)

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        results = lib.retrieve(
            query, top_k=1, include_superseded=True, superseded_penalty=0.8
        )
        assert len(results) == 1
        # 原始余弦相似度为 1.0，惩罚后为 0.8
        assert results[0][1] == pytest.approx(0.8, abs=1e-5)

    def test_active_ranks_above_superseded(self):
        """ACTIVE 算子排在 SUPERSEDED 之前（相同方向）。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])

        op_old = lib.register(node, fic, environment_tag="env_A")
        lib.mark_superseded(op_old)
        op_new = lib.register(node, fic, environment_tag="env_B")

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        results = lib.retrieve(query, top_k=2, include_superseded=True)
        assert len(results) == 2
        assert results[0][0] == op_new   # ACTIVE 排第一
        assert results[1][0] == op_old   # SUPERSEDED 排第二

    def test_superseded_below_threshold_excluded(self):
        """惩罚后低于阈值的 SUPERSEDED 算子不返回。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 1.0, 0, 0, 0, 0, 0, 0])
        op_id = lib.register(node, fic)
        lib.mark_superseded(op_id)

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 1.0])
        # 原始相似度约 0.5，惩罚后 0.4，低于 0.5 阈值
        results = lib.retrieve(
            query, top_k=1,
            similarity_threshold=0.5,
            include_superseded=True,
            superseded_penalty=0.8,
        )
        assert results == []


class TestReactivate:
    """reactivate() 行为验证。"""

    def test_reactivate_superseded(self):
        """恢复 SUPERSEDED 算子为 ACTIVE。"""
        lib = OperatorLibrary()
        node = make_node()
        op_id = lib.register(node, torch.randn(PI_WIDTH))
        lib.mark_superseded(op_id)
        assert lib.active_count == 0

        assert lib.reactivate(op_id) is True
        assert lib.get_entry(op_id).status == OperatorStatus.ACTIVE
        assert lib.active_count == 1

    def test_reactivate_already_active(self):
        """已经是 ACTIVE 的算子返回 False。"""
        lib = OperatorLibrary()
        node = make_node()
        op_id = lib.register(node, torch.randn(PI_WIDTH))
        assert lib.reactivate(op_id) is False

    def test_reactivate_nonexistent(self):
        """不存在的算子返回 False。"""
        lib = OperatorLibrary()
        assert lib.reactivate("op_9999") is False

    def test_reactivated_appears_in_normal_retrieve(self):
        """复活后的算子在默认检索中可见。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        op_id = lib.register(node, fic)
        lib.mark_superseded(op_id)

        # SUPERSEDED 不出现
        assert lib.retrieve(fic, top_k=1) == []

        # 复活后出现
        lib.reactivate(op_id)
        results = lib.retrieve(fic, top_k=1)
        assert len(results) == 1
        assert results[0][0] == op_id


class TestEnvironmentTagFilter:
    """环境标签过滤验证。"""

    def test_environment_tag_priority(self):
        """同标签算子优先返回（相似度相同时）。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])

        op_a = lib.register(node, fic, environment_tag="env_A")
        op_b = lib.register(node, fic, environment_tag="env_B")

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        # 不指定标签
        results_no_tag = lib.retrieve(query, top_k=2)
        assert len(results_no_tag) == 2

        # 指定 env_B，env_B 应排第一
        results_b = lib.retrieve(query, top_k=2, environment_tag="env_B")
        assert results_b[0][0] == op_b

        # 指定 env_A，env_A 应排第一
        results_a = lib.retrieve(query, top_k=2, environment_tag="env_A")
        assert results_a[0][0] == op_a

    def test_environment_tag_does_not_exclude(self):
        """环境标签只影响排序，不排除其他标签。"""
        lib = OperatorLibrary()
        node = make_node()
        fic = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        lib.register(node, fic, environment_tag="env_A")

        query = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        results = lib.retrieve(query, top_k=1, environment_tag="env_B")
        assert len(results) == 1  # 仍然返回 env_A 的算子


# ====== P4 集成：环境回切 A→B→A ======

class TestEnvironmentSwitchIntegration:
    """环境回切场景验证。"""

    def test_a_b_a_switch_library_available(self):
        """A→B→A 切换后，原环境 A 的算子可通过 include_superseded 检索。"""
        lib = OperatorLibrary()
        node = make_node()
        fic_a = torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0])
        fic_b = torch.tensor([0, 1.0, 0, 0, 0, 0, 0, 0])

        # 环境 A：注册算子
        op_a = lib.register(node, fic_a, environment_tag="env_A")
        assert lib.active_count == 1

        # 环境 B：注册新算子，旧算子 SUPERSEDED
        op_b = lib.register(node, fic_b, environment_tag="env_B")
        lib.mark_superseded(op_a)
        assert lib.active_count == 1

        # 回切环境 A：默认检索只有 env_B
        results_default = lib.retrieve(fic_a, top_k=2)
        ids_default = [r[0] for r in results_default]
        assert op_a not in ids_default

        # 用 include_superseded 可以找到 env_A
        results_incl = lib.retrieve(
            fic_a, top_k=2, include_superseded=True,
            environment_tag="env_A",
        )
        ids_incl = [r[0] for r in results_incl]
        assert op_a in ids_incl

        # 复活后正常检索可见
        lib.reactivate(op_a)
        results_after = lib.retrieve(fic_a, top_k=2)
        ids_after = [r[0] for r in results_after]
        assert op_a in ids_after
