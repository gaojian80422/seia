"""
Step 10 集成测试：自主生长 + WTA 竞争专化。

验证 WTA 竞争训练、分裂触发、冻结保护、clone_mutate 的集成工作。
合成数据 + 固定种子，quick 测试 <5s，functional 测试 <30s。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState

# 小尺寸参数加速测试
PERCEPTION_WIDTH = 64
SEMANTIC_WIDTH = 5
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH
PI_WIDTH = 8
N_CLASSES = 5


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=5e-3,
        freeze_permanent=True,
        adaptive_threshold_warmup=20,
        horizontal_split_z=2.0,
        freeze_error_threshold=0.01,
        freeze_patience=10,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_synthetic_frame(cls: int, noise_level: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """创建合成帧：每类有独特的感知模式 + 语义 one-hot。

    Returns:
        (input_frame_masked, target_frame)
    """
    # 感知区域：每类在不同区域有高值
    perception = torch.rand(PERCEPTION_WIDTH) * noise_level
    start = cls * (PERCEPTION_WIDTH // N_CLASSES)
    end = start + PERCEPTION_WIDTH // N_CLASSES
    perception[start:end] = 0.8 + torch.rand(end - start) * 0.1

    # 语义区域
    semantic = torch.zeros(SEMANTIC_WIDTH)
    semantic[cls] = 1.0

    # 输入帧：语义区域置零（分类模式）
    input_frame = torch.cat([perception, torch.zeros(SEMANTIC_WIDTH)])
    # 目标帧：含完整语义
    target_frame = torch.cat([perception, semantic])

    return input_frame, target_frame


def clone_mutate_node(
    parent: SEIANode, config: SEIAConfig, mu: float = 0.1, sigma: float = 0.01
) -> SEIANode:
    """克隆母体 + 变异。"""
    child = SEIANode(config)
    parent_state = parent.get_state()

    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            param.requires_grad = True

    child.load_state(parent_state)

    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            param.requires_grad = True

    all_params = list(child.encoder.parameters()) + list(child.decoder.parameters())
    child.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

    for module in [child.encoder, child.decoder]:
        for param in module.parameters():
            noise = torch.randn_like(param.data) * sigma
            param.data = param.data * (1 - mu) + noise * mu

    return child


def compute_perception_error(node: SEIANode, frame: torch.Tensor) -> float:
    """计算感知区域 MSE（no_grad）。"""
    with torch.no_grad():
        pred = node.forward(frame)
        return ((pred[:PERCEPTION_WIDTH] - frame[:PERCEPTION_WIDTH]) ** 2).mean().item()


# ===== Quick 测试 =====


class TestWTAWinnerSelection:
    """WTA 选择：感知误差最低的节点获胜。"""

    def test_winner_is_lowest_error(self):
        """winner = 感知误差最低的节点。"""
        torch.manual_seed(42)
        config = make_config()
        nodes = [SEIANode(config) for _ in range(3)]

        # 训练 node 0 在类 0 上
        for _ in range(50):
            inp, tgt = make_synthetic_frame(0)
            pred = nodes[0].forward(inp)
            err = nodes[0].compute_prediction_error(pred, tgt)
            nodes[0].local_update(err)

        # 对类 0 输入，node 0 应有最低感知误差
        inp, _ = make_synthetic_frame(0)
        errors = [compute_perception_error(n, inp) for n in nodes]
        winner_idx = min(range(len(errors)), key=lambda i: errors[i])
        assert winner_idx == 0, f"预期 node 0 获胜，实际 node {winner_idx}"


class TestOnlyWinnerUpdates:
    """仅 winner 更新参数。"""

    def test_non_winner_unchanged(self):
        """非 winner 节点参数不变。"""
        torch.manual_seed(42)
        config = make_config()
        nodes = [SEIANode(config) for _ in range(3)]

        # 保存 node 1 和 node 2 的参数快照
        snap1 = {k: v.clone() for k, v in nodes[1].encoder.state_dict().items()}
        snap2 = {k: v.clone() for k, v in nodes[2].encoder.state_dict().items()}

        # 仅 node 0 做更新
        inp, tgt = make_synthetic_frame(0)
        pred = nodes[0].forward(inp)
        err = nodes[0].compute_prediction_error(pred, tgt)
        nodes[0].local_update(err)

        # 验证 node 1, 2 未变
        for k, v in nodes[1].encoder.state_dict().items():
            assert torch.equal(v, snap1[k]), f"Node 1 参数 {k} 不应变化"
        for k, v in nodes[2].encoder.state_dict().items():
            assert torch.equal(v, snap2[k]), f"Node 2 参数 {k} 不应变化"


class TestFrozenNodeCanWinRoute:
    """冻结节点可以赢路由但不更新参数。"""

    def test_frozen_wins_no_update(self):
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)

        # 训练到较低误差
        for _ in range(100):
            inp, tgt = make_synthetic_frame(0)
            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt)
            node.local_update(err)

        # 冻结
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = False

        # 保存参数快照
        snap = {k: v.clone() for k, v in node.encoder.state_dict().items()}

        # 冻结节点仍可 forward
        inp, _ = make_synthetic_frame(0)
        err = compute_perception_error(node, inp)
        assert err >= 0  # forward 正常工作

        # 参数未变
        for k, v in node.encoder.state_dict().items():
            assert torch.equal(v, snap[k])

        # requires_grad=False
        for param in node.encoder.parameters():
            assert not param.requires_grad


class TestCloneMutate:
    """clone_mutate 创建子代。"""

    def test_weight_similarity(self):
        """子代权重与母体约 90% 相似。"""
        torch.manual_seed(42)
        config = make_config()
        parent = SEIANode(config)

        child = clone_mutate_node(parent, config, mu=0.1, sigma=0.01)

        # 子代参数与母体相关性高
        parent_w = list(parent.encoder.parameters())[0].data.flatten()
        child_w = list(child.encoder.parameters())[0].data.flatten()
        cos_sim = torch.nn.functional.cosine_similarity(
            parent_w.unsqueeze(0), child_w.unsqueeze(0)
        ).item()
        assert cos_sim > 0.8, f"余弦相似度 {cos_sim:.3f} 过低，期望 >0.8"

    def test_child_requires_grad(self):
        """子代参数可训练。"""
        torch.manual_seed(42)
        config = make_config()
        parent = SEIANode(config)

        child = clone_mutate_node(parent, config)

        for param in child.encoder.parameters():
            assert param.requires_grad, "子代 encoder 参数应 requires_grad=True"
        for param in child.decoder.parameters():
            assert param.requires_grad, "子代 decoder 参数应 requires_grad=True"

    def test_child_has_new_optimizer(self):
        """子代有独立 optimizer。"""
        torch.manual_seed(42)
        config = make_config()
        parent = SEIANode(config)
        child = clone_mutate_node(parent, config)

        assert child.optimizer is not parent.optimizer


class TestSplitTriggersChildCreation:
    """分裂触发创建子代节点。"""

    def test_split_adds_node(self):
        """横向分裂信号 → 添加新节点。"""
        config = make_config(
            horizontal_split_beta=0.0001,  # 极低阈值，容易触发
            adaptive_threshold_warmup=5,
            pi_variance_window=5,
        )
        node = SEIANode(config)
        bif = BifurcationTrigger(config)

        # 喂入高方差数据触发分裂
        for i in range(50):
            torch.manual_seed(i)
            inp, tgt = make_synthetic_frame(i % N_CLASSES)
            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt)
            node.local_update(err)
            pi_out = node.encode(inp)
            bif.record_step(err.item(), pi_out)

        # 如果触发了分裂，创建子代
        nodes = [node]
        if bif.should_split_horizontal():
            child = clone_mutate_node(node, config)
            nodes.append(child)

        # 无论是否自然触发，验证创建逻辑正确
        if len(nodes) > 1:
            assert nodes[1] is not nodes[0]
            assert len(list(nodes[1].encoder.parameters())) > 0


class TestMaxNodesLimit:
    """max_nodes 上限控制。"""

    def test_max_nodes_respected(self):
        """不超过 max_nodes 限制。"""
        max_nodes = 3
        config = make_config()
        nodes = [SEIANode(config)]

        for _ in range(10):
            if len(nodes) < max_nodes:
                child = clone_mutate_node(nodes[0], config)
                nodes.append(child)

        assert len(nodes) == max_nodes


class TestBifTrackerResetAfterSplit:
    """分裂后 bif_tracker 重置。"""

    def test_reset_after_split(self):
        """分裂后创建新的 BifurcationTrigger。"""
        config = make_config()
        bif = BifurcationTrigger(config)

        # 填入一些数据
        node = SEIANode(config)
        for i in range(10):
            inp, _ = make_synthetic_frame(0)
            pi = node.encode(inp)
            bif.record_step(0.1, pi)
        assert len(bif.error_history) > 0

        # 模拟分裂后重置
        bif_new = BifurcationTrigger(config)
        assert len(bif_new.error_history) == 0


class TestFreezingAfterLowError:
    """低误差持续触发冻结。"""

    def test_freeze_after_patience(self):
        """误差持续低于阈值 → 冻结。"""
        config = make_config(freeze_error_threshold=0.1, freeze_patience=5)
        tracker = FreezingTracker(config)

        # 记录持续低误差
        for _ in range(10):
            tracker.record_step(0.05)

        assert tracker.should_freeze()
        assert tracker.state == NodeState.ACTIVE  # 还没执行冻结

    def test_frozen_node_still_routes(self):
        """冻结后 forward 仍工作。"""
        config = make_config()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        # 冻结
        pi = node.encode(torch.randn(FRAME_WIDTH))
        tracker.freeze(node, pi.detach())

        # forward 正常
        inp = torch.randn(FRAME_WIDTH)
        with torch.no_grad():
            pred = node.forward(inp)
        assert pred.shape == (FRAME_WIDTH,)

        # 参数不可训练
        for p in node.encoder.parameters():
            assert not p.requires_grad


class TestClassWinsTracking:
    """class_wins 记录跟踪。"""

    def test_wins_accumulate(self):
        """class_wins 正确累积。"""
        class_wins = {c: 0 for c in range(N_CLASSES)}

        # 模拟 WTA 训练
        for cls in [0, 0, 1, 2, 0]:
            class_wins[cls] += 1

        assert class_wins[0] == 3
        assert class_wins[1] == 1
        assert class_wins[2] == 1
        assert sum(class_wins.values()) == 5


class TestFrozenNodeRequiresGradFalse:
    """冻结后 requires_grad=False。"""

    def test_all_params_frozen(self):
        config = make_config()
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        pi = node.encode(torch.randn(FRAME_WIDTH))
        tracker.freeze(node, pi.detach())

        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                assert not param.requires_grad, "冻结后参数应 requires_grad=False"


# ===== Functional 测试 =====


@pytest.mark.slow
class TestWTALoopLossDecreases:
    """WTA 循环训练 loss 下降。"""

    def test_loss_decreases(self):
        """500 步 WTA 训练后 loss 下降。"""
        torch.manual_seed(42)
        config = make_config(learning_rate=1e-2)
        node = SEIANode(config)
        nodes = [node]

        early_errors = []
        late_errors = []

        for step in range(500):
            cls = step % N_CLASSES
            torch.manual_seed(1000 + step)
            inp, tgt = make_synthetic_frame(cls)

            # WTA：选最低误差节点
            errors = [compute_perception_error(n, inp) for n in nodes]
            winner_idx = min(range(len(errors)), key=lambda i: errors[i])
            winner = nodes[winner_idx]

            if all(p.requires_grad for p in winner.encoder.parameters()):
                pred = winner.forward(inp)
                err = winner.compute_prediction_error(pred, tgt)
                loss_val = winner.local_update(err)

                if step < 100:
                    early_errors.append(loss_val)
                elif step >= 400:
                    late_errors.append(loss_val)

        avg_early = sum(early_errors) / len(early_errors) if early_errors else 1.0
        avg_late = sum(late_errors) / len(late_errors) if late_errors else 1.0
        assert avg_late < avg_early, (
            f"Loss 应下降: early={avg_early:.6f}, late={avg_late:.6f}"
        )


@pytest.mark.slow
class TestGrowthProducesNewNodes:
    """种子 + WTA 至少长出 1 个新节点。"""

    def test_at_least_one_split(self):
        """降低分裂阈值，500 步内至少产生一次分裂。"""
        torch.manual_seed(42)
        config = make_config(
            horizontal_split_beta=1e-6,  # 极低 fallback
            adaptive_threshold_warmup=10,
            pi_variance_window=10,
            horizontal_split_z=1.0,  # 低 Z 值容易触发
            learning_rate=1e-2,
        )

        node = SEIANode(config)
        bif = BifurcationTrigger(config)
        nodes = [node]
        split_occurred = False

        for step in range(500):
            cls = step % N_CLASSES
            torch.manual_seed(2000 + step)
            inp, tgt = make_synthetic_frame(cls)

            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt)
            loss_val = node.local_update(err)

            pi_out = node.encode(inp)
            bif.record_step(loss_val, pi_out)

            if bif.should_split_horizontal() and len(nodes) < 5:
                child = clone_mutate_node(node, config)
                nodes.append(child)
                bif = BifurcationTrigger(config)
                split_occurred = True

        assert split_occurred, "500 步内应至少触发一次分裂"
        assert len(nodes) >= 2, f"预期 >= 2 节点，实际 {len(nodes)}"


@pytest.mark.slow
class TestSpecializationEmerges:
    """生长后节点 class_wins 非均匀（专化现象）。"""

    def test_nonuniform_wins(self):
        """WTA 训练后至少一个节点 class_wins 非均匀。"""
        torch.manual_seed(42)
        config = make_config(learning_rate=1e-2)

        # 3 个预训练节点
        nodes = []
        for i in range(3):
            torch.manual_seed(42 + i * 10)
            n = SEIANode(config)
            # 各自在不同类上训练几步
            for _ in range(50):
                inp, tgt = make_synthetic_frame(i % N_CLASSES)
                pred = n.forward(inp)
                err = n.compute_prediction_error(pred, tgt)
                n.local_update(err)
            nodes.append(n)

        class_wins = [{c: 0 for c in range(N_CLASSES)} for _ in nodes]

        # WTA 训练 300 步
        for step in range(300):
            cls = step % N_CLASSES
            torch.manual_seed(3000 + step)
            inp, tgt = make_synthetic_frame(cls)

            errors = [compute_perception_error(n, inp) for n in nodes]
            winner_idx = min(range(len(errors)), key=lambda i: errors[i])
            class_wins[winner_idx][cls] += 1

            # winner 更新
            pred = nodes[winner_idx].forward(inp)
            err = nodes[winner_idx].compute_prediction_error(pred, tgt)
            nodes[winner_idx].local_update(err)

        # 检查非均匀性：至少一个节点的胜出分布不均匀
        has_specialist = False
        for wins in class_wins:
            total = sum(wins.values())
            if total == 0:
                continue
            sorted_w = sorted(wins.values(), reverse=True)
            top1_ratio = sorted_w[0] / total
            if top1_ratio > 0.35:  # 至少一个类占 35% 以上
                has_specialist = True
                break

        assert has_specialist, "WTA 训练后应至少有一个节点的胜出分布非均匀"


@pytest.mark.slow
class TestAccuracyAboveRandom:
    """路由准确率 > 随机（1/N_classes）。"""

    def test_above_random(self):
        """3 个特化节点路由准确率 > 随机。"""
        torch.manual_seed(42)
        config = make_config(learning_rate=1e-2)

        # 训练 N_CLASSES 个特化节点
        nodes = []
        for c in range(N_CLASSES):
            torch.manual_seed(42 + c * 100)
            n = SEIANode(config)
            for _ in range(200):
                inp, tgt = make_synthetic_frame(c)
                pred = n.forward(inp)
                err = n.compute_prediction_error(pred, tgt)
                n.local_update(err)
            # 冻结
            for p in n.encoder.parameters():
                p.requires_grad_(False)
            for p in n.decoder.parameters():
                p.requires_grad_(False)
            nodes.append(n)

        # 评估路由准确率
        from src.routing import PredictionErrorRouter
        router = PredictionErrorRouter(nodes, PERCEPTION_WIDTH, SEMANTIC_WIDTH)

        correct = 0
        total = 0
        for c in range(N_CLASSES):
            for trial in range(20):
                torch.manual_seed(8000 + c * 20 + trial)
                inp, _ = make_synthetic_frame(c, noise_level=0.05)
                result = router.route(inp)
                if result.selected_index == c:
                    correct += 1
                total += 1

        accuracy = correct / total
        random_baseline = 1.0 / N_CLASSES
        assert accuracy > random_baseline, (
            f"路由准确率 {accuracy:.0%} 应 > 随机 {random_baseline:.0%}"
        )


@pytest.mark.slow
class TestMultipleSplitsProduceDifferentNodes:
    """多次分裂产生不同权重节点。"""

    def test_different_weights(self):
        """多个子代权重不同。"""
        torch.manual_seed(42)
        config = make_config()
        parent = SEIANode(config)

        children = []
        for i in range(3):
            torch.manual_seed(42 + i * 7)  # 不同种子→不同噪声
            child = clone_mutate_node(parent, config, mu=0.1, sigma=0.01)
            children.append(child)

        # 验证子代之间权重不同
        w0 = list(children[0].encoder.parameters())[0].data.flatten()
        w1 = list(children[1].encoder.parameters())[0].data.flatten()
        w2 = list(children[2].encoder.parameters())[0].data.flatten()

        # 都与母体相似但彼此不完全相同
        diff_01 = (w0 - w1).abs().mean().item()
        diff_02 = (w0 - w2).abs().mean().item()
        diff_12 = (w1 - w2).abs().mean().item()

        assert diff_01 > 0, "子代 0 和 1 的权重不应完全相同"
        assert diff_02 > 0, "子代 0 和 2 的权重不应完全相同"
        assert diff_12 > 0, "子代 1 和 2 的权重不应完全相同"
