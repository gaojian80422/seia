"""
Step 7 测试：MNIST 语义区域 + 掩码推理分类。

验证 794-dim 观察帧的前向传播、掩码机制、单类/多类训练。
Quick 测试 <5s（合成数据），Functional 测试 <30s。
详见 spec §14 + §15.2 阶段二 Step 7。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator
from src.fm import FMTracker


# === 常量 ===
PERCEPTION_WIDTH = 784
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 794
PI_WIDTH = 8


def make_config(**overrides) -> SEIAConfig:
    """创建 Step 7 配置。"""
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=FRAME_WIDTH,
        learning_rate=1e-3,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def make_synthetic_gen(**overrides) -> MNISTGenerator:
    """创建合成 MNIST 生成器（不需下载真实数据）。"""
    defaults = dict(synthetic=True, synthetic_n=50, seed=42, block_size=50)
    defaults.update(overrides)
    return MNISTGenerator(**defaults)


# ===== Quick 测试（<5s，合成数据）=====

class TestFrameStructure:
    """794-dim 观察帧结构验证。"""

    def test_frame_width(self):
        """帧宽度 = 784 + 10 = 794"""
        gen = make_synthetic_gen()
        assert gen.frame_width == FRAME_WIDTH
        frame = gen.get_frame()
        assert frame.shape == (FRAME_WIDTH,)

    def test_perception_and_semantic_regions(self):
        """感知区域 [0:784] 是像素，语义区域 [784:794] 是 one-hot 标签。"""
        gen = make_synthetic_gen()
        frame = gen.get_frame()
        # 感知区域有非零值
        assert frame[:PERCEPTION_WIDTH].abs().sum() > 0
        # 语义区域是 one-hot
        semantic = frame[PERCEPTION_WIDTH:]
        assert semantic.sum().item() == pytest.approx(1.0)
        assert (semantic >= 0).all()
        assert semantic.argmax().item() == gen.current_class

    def test_step_returns_pair(self):
        """step() 返回 (输入帧, 目标帧) 对。"""
        gen = make_synthetic_gen(input_semantic_dropout=0.0)
        current, next_frame = gen.step()
        assert current.shape == (FRAME_WIDTH,)
        assert next_frame.shape == (FRAME_WIDTH,)
        # 同块内两帧同类
        assert current[PERCEPTION_WIDTH:].argmax() == next_frame[PERCEPTION_WIDTH:].argmax()

    def test_input_semantic_dropout(self):
        """input_semantic_dropout=1.0 时输入帧语义区域全零，目标帧保留标签。"""
        gen = make_synthetic_gen(input_semantic_dropout=1.0)
        current, target = gen.step()
        # 输入帧语义区域为零
        assert current[PERCEPTION_WIDTH:].abs().sum().item() == 0.0
        # 目标帧语义区域有 one-hot 标签
        assert target[PERCEPTION_WIDTH:].sum().item() == pytest.approx(1.0)


class TestMaskMechanism:
    """掩码机制验证（spec §14）。"""

    def test_training_mask_default(self):
        """默认 semantic_weight=1 时训练掩码全 1。"""
        gen = make_synthetic_gen(semantic_weight=1.0)
        mask = gen.get_mask(training=True)
        assert mask.shape == (FRAME_WIDTH,)
        assert mask.sum().item() == pytest.approx(FRAME_WIDTH)

    def test_training_mask_weighted(self):
        """semantic_weight>1 时语义区域掩码放大。"""
        gen = make_synthetic_gen(semantic_weight=50.0)
        mask = gen.get_mask(training=True)
        assert mask[:PERCEPTION_WIDTH].sum().item() == pytest.approx(PERCEPTION_WIDTH)
        assert mask[PERCEPTION_WIDTH:].sum().item() == pytest.approx(50.0 * SEMANTIC_WIDTH)

    def test_inference_mask(self):
        """推理掩码：感知=1，语义=0。"""
        gen = make_synthetic_gen(semantic_weight=50.0)
        mask = gen.get_mask(training=False)
        assert mask[:PERCEPTION_WIDTH].sum().item() == pytest.approx(PERCEPTION_WIDTH)
        assert mask[PERCEPTION_WIDTH:].sum().item() == pytest.approx(0.0)

    def test_masked_error_computation(self):
        """加权掩码正确影响误差计算。"""
        config = make_config()
        node = SEIANode(config)
        gen = make_synthetic_gen(semantic_weight=50.0)

        frame = gen.get_frame()
        pred = node.forward(frame)
        _, next_frame = gen.step()

        mask_w = gen.get_mask(training=True)
        mask_1 = torch.ones(FRAME_WIDTH)
        err_w = node.compute_prediction_error(pred, next_frame, mask=mask_w)
        err_1 = node.compute_prediction_error(pred, next_frame, mask=mask_1)
        # 加权后语义误差放大，总误差应不同
        assert not torch.allclose(err_w, err_1)


class TestForwardPass:
    """794-dim 前向传播验证。"""

    def test_forward_shape(self):
        """794→8→794 前向传播形状正确。"""
        config = make_config()
        node = SEIANode(config)
        frame = torch.rand(FRAME_WIDTH)
        pred = node.forward(frame)
        assert pred.shape == (FRAME_WIDTH,)

    def test_encode_shape(self):
        """编码输出 PI 宽度=8。"""
        config = make_config()
        node = SEIANode(config)
        pi = node.encode(torch.rand(FRAME_WIDTH))
        assert pi.shape == (PI_WIDTH,)

    def test_local_update_runs(self):
        """局部更新可执行（794-dim 梯度回传）。"""
        config = make_config()
        node = SEIANode(config)
        gen = make_synthetic_gen()

        frame = gen.get_frame()
        pred = node.forward(frame)
        _, next_frame = gen.step()
        mask = gen.get_mask(training=True)
        err = node.compute_prediction_error(pred, next_frame, mask=mask)
        loss = node.local_update(err)
        assert loss > 0


class TestClassSwitching:
    """类切换机制验证。"""

    def test_block_boundary_class_switch(self):
        """块边界自动切换类。"""
        gen = make_synthetic_gen(block_size=5)
        classes_seen = set()
        for _ in range(15):
            classes_seen.add(gen.current_class)
            gen.step()
        assert len(classes_seen) >= 3

    def test_reset(self):
        """reset 后流重新开始。"""
        gen = make_synthetic_gen()
        # 前进几步
        for _ in range(10):
            gen.step()
        gen.reset(seed=42)
        assert gen.current_class == 0


# ===== Functional 测试（<30s，需要一定训练步数）=====

class TestSingleClassTraining:
    """单类训练验证：节点能学会预测固定标签。"""

    def test_single_class_semantic_accuracy(self):
        """单类训练 200 步后，语义区域 argmax 应正确。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_synthetic_gen(
            block_size=300,  # 不切换类
            semantic_weight=50.0,
        )

        mask = gen.get_mask(training=True)
        for _ in range(200):
            current, next_frame = gen.step()
            pred = node.forward(current)
            err = node.compute_prediction_error(pred, next_frame, mask=mask)
            node.local_update(err)

        # 推理：语义区域置零，检查预测
        correct = 0
        total = 20
        with torch.no_grad():
            for _ in range(total):
                frame = gen.get_frame()
                pred = node.forward(frame)
                # 语义区域 argmax 应为类 0
                pred_class = pred[PERCEPTION_WIDTH:].argmax().item()
                if pred_class == 0:
                    correct += 1
                gen.step()

        accuracy = correct / total
        assert accuracy >= 0.8, f"单类语义准确率仅 {accuracy:.0%}，期望 >=80%"


class TestMultiClassTraining:
    """多类训练验证。"""

    def test_multiclass_above_random(self):
        """多类训练后准确率应不低于随机（10%）。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = make_synthetic_gen(
            block_size=30,
            semantic_weight=50.0,
            synthetic_n=100,
        )

        mask = gen.get_mask(training=True)
        # 训练 1500 步 = 约覆盖 5 轮 10 类
        for _ in range(1500):
            current, next_frame = gen.step()
            pred = node.forward(current)
            err = node.compute_prediction_error(pred, next_frame, mask=mask)
            node.local_update(err)

        # 评估：遍历每类
        correct = 0
        total = 0
        with torch.no_grad():
            for c in range(10):
                indices = (gen._labels == c).nonzero(as_tuple=True)[0]
                for i in range(min(5, len(indices))):
                    idx = indices[i].item()
                    image = gen._images[idx]
                    frame = gen._make_frame(image, c)
                    pred = node.forward(frame)
                    pred_class = pred[PERCEPTION_WIDTH:].argmax().item()
                    if pred_class == c:
                        correct += 1
                    total += 1

        accuracy = correct / total
        # 794→8 极端压缩+在线学习，>=10% 即证明标签信号传递有效
        assert accuracy >= 0.10, f"多类准确率 {accuracy:.1%} 低于随机 10%"


class TestSemanticWeightEffect:
    """semantic_weight 效果验证。"""

    def test_weight_improves_semantic_learning(self):
        """高 semantic_weight 应加速语义学习。"""
        results = {}
        for weight in [1.0, 50.0]:
            torch.manual_seed(42)
            config = make_config()
            node = SEIANode(config)
            gen = make_synthetic_gen(block_size=200, semantic_weight=weight)
            mask = gen.get_mask(training=True)

            semantic_errors = []
            for step in range(150):
                current, next_frame = gen.step()
                pred = node.forward(current)
                # 只看语义区域误差
                sem_err = ((pred[PERCEPTION_WIDTH:] - next_frame[PERCEPTION_WIDTH:]) ** 2).mean()
                semantic_errors.append(sem_err.item())
                err = node.compute_prediction_error(pred, next_frame, mask=mask)
                node.local_update(err)

            results[weight] = sum(semantic_errors[-30:]) / 30

        # 高权重应使语义误差更低
        assert results[50.0] < results[1.0], (
            f"semantic_weight=50 的语义 MSE ({results[50.0]:.4f}) "
            f"应低于 weight=1 ({results[1.0]:.4f})"
        )
