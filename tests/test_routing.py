"""
路由模块测试（spec §10.1）。

Quick 测试（<5s，合成数据）：结构验证、选择逻辑、成本计算。
Functional 测试（<30s）：合成特化节点路由正确性、策略对比。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.routing import (
    RoutingResult,
    PredictionErrorRouter,
    ConfidenceRouter,
    RandomRouter,
)


# === 常量 ===
PERCEPTION_WIDTH = 784
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 794
PI_WIDTH = 8


def make_config(**overrides) -> SEIAConfig:
    """创建路由测试配置。"""
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=1e-3,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_nodes(n: int = 3, seed: int = 42) -> list[SEIANode]:
    """创建 n 个不同随机种子的节点。"""
    nodes = []
    for i in range(n):
        torch.manual_seed(seed + i)
        nodes.append(SEIANode(make_config()))
    return nodes


def make_frame(cls: int = 0, seed: int = 0) -> torch.Tensor:
    """构造推理用观察帧（语义区域=0）。"""
    torch.manual_seed(seed)
    frame = torch.zeros(FRAME_WIDTH)
    frame[:PERCEPTION_WIDTH] = torch.rand(PERCEPTION_WIDTH)
    # 推理模式：语义区域=0
    return frame


# ===== Quick 测试（<5s）=====

class TestRoutingResult:
    """RoutingResult 结构验证。"""

    def test_fields(self):
        """RoutingResult 有正确的字段。"""
        result = RoutingResult(
            selected_index=0,
            selected_error=0.1,
            all_errors=[0.1, 0.2, 0.3],
            route_cost=1000.0,
            semantic_prediction=torch.zeros(10),
        )
        assert result.selected_index == 0
        assert result.selected_error == 0.1
        assert len(result.all_errors) == 3
        assert result.route_cost == 1000.0
        assert result.semantic_prediction is not None

    def test_none_semantic(self):
        """无语义区域时 semantic_prediction 可为 None。"""
        result = RoutingResult(
            selected_index=0,
            selected_error=0.1,
            all_errors=[0.1],
            route_cost=0.0,
            semantic_prediction=None,
        )
        assert result.semantic_prediction is None


class TestPredictionErrorRouterInit:
    """PredictionErrorRouter 初始化验证。"""

    def test_empty_nodes_raises(self):
        """空节点列表应报错。"""
        with pytest.raises(ValueError, match="不能为空"):
            PredictionErrorRouter([], PERCEPTION_WIDTH, SEMANTIC_WIDTH)

    def test_basic_init(self):
        """正常初始化。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        assert len(router.nodes) == 3
        assert router.perception_width == PERCEPTION_WIDTH
        assert router.semantic_width == SEMANTIC_WIDTH


class TestPredictionErrorRouterRoute:
    """PredictionErrorRouter 核心路由逻辑。"""

    def test_selects_lowest_error(self):
        """应选择感知误差最低的节点。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        frame = make_frame()
        result = router.route(frame)

        # 验证选中的确实是误差最低的
        assert result.selected_index == result.all_errors.index(min(result.all_errors))
        assert result.selected_error == min(result.all_errors)

    def test_all_errors_length(self):
        """all_errors 长度 = 节点数。"""
        nodes = make_nodes(5)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        result = router.route(make_frame())
        assert len(result.all_errors) == 5

    def test_semantic_prediction_shape(self):
        """语义预测形状 = semantic_width。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        result = router.route(make_frame())
        assert result.semantic_prediction is not None
        assert result.semantic_prediction.shape == (SEMANTIC_WIDTH,)

    def test_no_semantic_when_zero_width(self):
        """semantic_width=0 时无语义预测。"""
        config = SEIAConfig(
            prediction_interface_width=PI_WIDTH,
            observation_frame_width=PERCEPTION_WIDTH,  # 无语义区域
        )
        nodes = [SEIANode(config) for _ in range(3)]
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, semantic_width=0)
        frame = torch.rand(PERCEPTION_WIDTH)
        result = router.route(frame)
        assert result.semantic_prediction is None

    def test_no_grad(self):
        """路由过程不应产生梯度。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        frame = make_frame()
        result = router.route(frame)
        # 如果有梯度泄漏，后续 backward 会报错
        assert result.semantic_prediction is not None
        assert not result.semantic_prediction.requires_grad

    def test_route_cost_positive(self):
        """路由成本应为正数。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        result = router.route(make_frame())
        assert result.route_cost > 0

    def test_route_cost_scales_with_nodes(self):
        """路由成本应随节点数线性增长。"""
        nodes3 = make_nodes(3)
        nodes6 = make_nodes(6)
        router3 = PredictionErrorRouter(nodes3, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        router6 = PredictionErrorRouter(nodes6, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        # 6 节点成本应约为 3 节点的 2 倍
        cost3 = router3.route_cost_per_query
        cost6 = router6.route_cost_per_query
        assert cost6 == pytest.approx(cost3 * 2, rel=0.01)

    def test_batch_route(self):
        """batch 路由返回正确数量的结果。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        frames = [make_frame(seed=i) for i in range(5)]
        results = router.route_batch(frames)
        assert len(results) == 5
        for r in results:
            assert isinstance(r, RoutingResult)

    def test_routing_stats(self):
        """路由统计信息正确。"""
        nodes = make_nodes(3)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        # 查询 2 次
        router.route(make_frame(seed=0))
        router.route(make_frame(seed=1))
        stats = router.get_routing_stats()
        assert stats["n_nodes"] == 3
        assert stats["query_count"] == 2
        assert stats["route_cost_per_query"] > 0


class TestConfidenceRouter:
    """ConfidenceRouter 验证。"""

    def test_empty_nodes_raises(self):
        with pytest.raises(ValueError, match="不能为空"):
            ConfidenceRouter([], PERCEPTION_WIDTH, SEMANTIC_WIDTH)

    def test_returns_result(self):
        nodes = make_nodes(3)
        router = ConfidenceRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        result = router.route(make_frame())
        assert isinstance(result, RoutingResult)
        assert result.semantic_prediction is not None


class TestRandomRouter:
    """RandomRouter 验证。"""

    def test_empty_nodes_raises(self):
        with pytest.raises(ValueError, match="不能为空"):
            RandomRouter([], PERCEPTION_WIDTH, SEMANTIC_WIDTH)

    def test_returns_result(self):
        nodes = make_nodes(3)
        router = RandomRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        result = router.route(make_frame())
        assert isinstance(result, RoutingResult)
        assert 0 <= result.selected_index < 3

    def test_random_distribution(self):
        """多次路由应覆盖多个节点。"""
        nodes = make_nodes(5)
        router = RandomRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        selected = set()
        for i in range(50):
            result = router.route(make_frame(seed=i))
            selected.add(result.selected_index)
        # 50 次查询覆盖至少 2 个节点
        assert len(selected) >= 2


# ===== Functional 测试（<30s）=====

class TestSpecializedNodeRouting:
    """合成特化节点路由正确性验证。

    创建节点，各自在不同类的数据上训练，验证路由能正确匹配。
    """

    def _train_specialized_nodes(
        self, n_classes: int = 5, n_steps: int = 100,
    ) -> tuple[list[SEIANode], list[torch.Tensor]]:
        """训练 n_classes 个特化节点（合成数据，每个专精一类）。"""
        # 合成数据：每类有独特模式
        class_patterns = []
        torch.manual_seed(42)
        for c in range(n_classes):
            # 每类基底：固定位置的亮条纹
            pattern = torch.zeros(PERCEPTION_WIDTH)
            start = c * (PERCEPTION_WIDTH // n_classes)
            end = start + PERCEPTION_WIDTH // n_classes
            pattern[start:end] = 0.8
            class_patterns.append(pattern)

        nodes = []
        for c in range(n_classes):
            torch.manual_seed(100 + c)
            config = make_config(learning_rate=5e-3)
            node = SEIANode(config)

            # 单类特化训练
            for _ in range(n_steps):
                # 输入帧：基底 + 噪声，语义区域=0（推理模式）
                noise = torch.rand(PERCEPTION_WIDTH) * 0.1
                frame = torch.zeros(FRAME_WIDTH)
                frame[:PERCEPTION_WIDTH] = class_patterns[c] + noise

                # 目标帧：相同像素 + one-hot 标签
                target = frame.clone()
                target[PERCEPTION_WIDTH + c] = 1.0

                pred = node.forward(frame)
                err = node.compute_prediction_error(pred, target)
                node.local_update(err)

            # 冻结（设置 requires_grad=False）
            for p in node.encoder.parameters():
                p.requires_grad_(False)
            for p in node.decoder.parameters():
                p.requires_grad_(False)

            nodes.append(node)

        return nodes, class_patterns

    def test_error_router_selects_correct_expert(self):
        """预测误差路由应选择对应类的专家。"""
        nodes, patterns = self._train_specialized_nodes(n_classes=5, n_steps=150)
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        correct = 0
        total = 0
        for c in range(5):
            for trial in range(10):
                torch.manual_seed(1000 + c * 10 + trial)
                frame = torch.zeros(FRAME_WIDTH)
                frame[:PERCEPTION_WIDTH] = patterns[c] + torch.rand(PERCEPTION_WIDTH) * 0.1
                result = router.route(frame)
                if result.selected_index == c:
                    correct += 1
                total += 1

        accuracy = correct / total
        # 5 类合成数据，特化后应大部分正确
        assert accuracy >= 0.5, f"路由准确率 {accuracy:.0%} 过低，期望 >=50%"

    def test_error_router_beats_random(self):
        """预测误差路由应优于随机路由。"""
        nodes, patterns = self._train_specialized_nodes(n_classes=5, n_steps=150)
        error_router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        random_router = RandomRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        error_correct = 0
        random_correct = 0
        total = 0
        for c in range(5):
            for trial in range(10):
                torch.manual_seed(2000 + c * 10 + trial)
                frame = torch.zeros(FRAME_WIDTH)
                frame[:PERCEPTION_WIDTH] = patterns[c] + torch.rand(PERCEPTION_WIDTH) * 0.1

                er = error_router.route(frame)
                rr = random_router.route(frame)
                if er.selected_index == c:
                    error_correct += 1
                if rr.selected_index == c:
                    random_correct += 1
                total += 1

        assert error_correct > random_correct, (
            f"误差路由 ({error_correct}/{total}) 应优于随机 ({random_correct}/{total})"
        )

    def test_error_router_beats_confidence(self):
        """预测误差路由应优于置信度投票。"""
        nodes, patterns = self._train_specialized_nodes(n_classes=5, n_steps=150)
        error_router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        conf_router = ConfidenceRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        error_correct = 0
        conf_correct = 0
        total = 0
        for c in range(5):
            for trial in range(10):
                torch.manual_seed(3000 + c * 10 + trial)
                frame = torch.zeros(FRAME_WIDTH)
                frame[:PERCEPTION_WIDTH] = patterns[c] + torch.rand(PERCEPTION_WIDTH) * 0.1

                er = error_router.route(frame)
                cr = conf_router.route(frame)
                if er.selected_index == c:
                    error_correct += 1
                if cr.selected_index == c:
                    conf_correct += 1
                total += 1

        # 误差路由至少不差于置信度投票
        assert error_correct >= conf_correct, (
            f"误差路由 ({error_correct}/{total}) 应不差于置信度 ({conf_correct}/{total})"
        )
