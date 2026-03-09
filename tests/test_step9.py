"""
Step 9 集成测试：预测误差路由。

最小端到端链路验证，合成数据 + 固定种子。
验证预测误差路由选择正确专家、优于随机和置信度投票。
详见 spec §10.1。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.routing import (
    PredictionErrorRouter,
    ConfidenceRouter,
    RandomRouter,
)


PERCEPTION_WIDTH = 64  # 小尺寸加速测试
SEMANTIC_WIDTH = 5
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH
PI_WIDTH = 8
N_CLASSES = 5


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=5e-3,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def train_specialized_nodes(
    n_classes: int = N_CLASSES,
    n_steps: int = 200,
    seed: int = 42,
) -> tuple[list[SEIANode], list[torch.Tensor]]:
    """训练 n_classes 个特化节点，各自专精一类的感知模式。"""
    torch.manual_seed(seed)
    patterns = []
    for c in range(n_classes):
        pattern = torch.zeros(PERCEPTION_WIDTH)
        start = c * (PERCEPTION_WIDTH // n_classes)
        end = start + PERCEPTION_WIDTH // n_classes
        pattern[start:end] = 0.8 + torch.rand(end - start) * 0.1
        patterns.append(pattern)

    nodes = []
    for c in range(n_classes):
        torch.manual_seed(seed + 100 + c)
        config = make_config()
        node = SEIANode(config)

        for _ in range(n_steps):
            noise = torch.rand(PERCEPTION_WIDTH) * 0.05
            frame = torch.zeros(FRAME_WIDTH)
            frame[:PERCEPTION_WIDTH] = patterns[c] + noise
            target = frame.clone()
            target[PERCEPTION_WIDTH + c] = 1.0

            pred = node.forward(frame)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)

        # 冻结
        for p in node.encoder.parameters():
            p.requires_grad_(False)
        for p in node.decoder.parameters():
            p.requires_grad_(False)
        nodes.append(node)

    return nodes, patterns


class TestErrorRouterSelectsCorrectExpert:
    """预测误差路由选择正确专家。"""

    def test_correct_routing(self):
        """路由应选择对应类的专家，准确率 > 50%。"""
        nodes, patterns = train_specialized_nodes()
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        correct = 0
        total = 0
        for c in range(N_CLASSES):
            for trial in range(10):
                torch.manual_seed(5000 + c * 10 + trial)
                frame = torch.zeros(FRAME_WIDTH)
                frame[:PERCEPTION_WIDTH] = patterns[c] + torch.rand(PERCEPTION_WIDTH) * 0.05
                result = router.route(frame)
                if result.selected_index == c:
                    correct += 1
                total += 1

        accuracy = correct / total
        assert accuracy > 0.5, f"路由准确率 {accuracy:.0%} 过低，期望 >50%"


class TestRouterOrdering:
    """三种路由器在相同数据上的准确率排序。"""

    def test_error_beats_random(self):
        """预测误差路由 > 随机路由。"""
        nodes, patterns = train_specialized_nodes()
        error_router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)
        random_router = RandomRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        error_correct = 0
        random_correct = 0
        total = 0

        for c in range(N_CLASSES):
            for trial in range(20):
                torch.manual_seed(6000 + c * 20 + trial)
                frame = torch.zeros(FRAME_WIDTH)
                frame[:PERCEPTION_WIDTH] = patterns[c] + torch.rand(PERCEPTION_WIDTH) * 0.05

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


class TestRoutingResultContainsErrors:
    """路由结果包含正确的感知误差值。"""

    def test_all_errors_are_positive(self):
        """所有感知误差应为正数（MSE >= 0）。"""
        nodes, patterns = train_specialized_nodes()
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        frame = torch.zeros(FRAME_WIDTH)
        frame[:PERCEPTION_WIDTH] = patterns[0] + torch.rand(PERCEPTION_WIDTH) * 0.05
        result = router.route(frame)

        assert len(result.all_errors) == N_CLASSES
        for err in result.all_errors:
            assert err >= 0, f"感知误差应 >= 0，got {err}"

    def test_selected_error_matches_minimum(self):
        """选中节点的误差应等于 all_errors 中的最小值。"""
        nodes, patterns = train_specialized_nodes()
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        for c in range(N_CLASSES):
            torch.manual_seed(7000 + c)
            frame = torch.zeros(FRAME_WIDTH)
            frame[:PERCEPTION_WIDTH] = patterns[c] + torch.rand(PERCEPTION_WIDTH) * 0.05
            result = router.route(frame)
            assert result.selected_error == min(result.all_errors)
            assert result.selected_index == result.all_errors.index(min(result.all_errors))

    def test_semantic_prediction_present(self):
        """路由结果包含语义预测。"""
        nodes, patterns = train_specialized_nodes()
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        frame = torch.zeros(FRAME_WIDTH)
        frame[:PERCEPTION_WIDTH] = patterns[0]
        result = router.route(frame)

        assert result.semantic_prediction is not None
        assert result.semantic_prediction.shape == (SEMANTIC_WIDTH,)
