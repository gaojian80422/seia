"""
观察帧语义区域测试（详见 spec §14）。

验证：在 1D 位移基础上增加语义区域（象限标签），
掩码机制正确工作，节点能同时学会预测感知区域和语义区域。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import ShiftSequenceGenerator
from src.fm import FMTracker


# 语义区域宽度：4 象限
SEMANTIC_WIDTH = 4
# 感知 16 + 语义 4 = 20
FRAME_WIDTH = 16 + SEMANTIC_WIDTH


class TestFrameAndMask:
    """观察帧结构与掩码机制基础测试。"""

    def setup_method(self):
        self.gen = ShiftSequenceGenerator(width=16, semantic_width=SEMANTIC_WIDTH)

    def test_semantic_frame_shape(self):
        """帧宽度 = 感知 16 + 语义 4 = 20"""
        frame = self.gen.get_frame(0)
        assert frame.shape == (FRAME_WIDTH,)
        assert self.gen.frame_width == FRAME_WIDTH

    def test_mask_training_mode(self):
        """训练掩码全 1"""
        mask = self.gen.get_mask(training=True)
        assert mask.shape == (FRAME_WIDTH,)
        assert mask.sum().item() == FRAME_WIDTH

    def test_mask_inference_mode(self):
        """推理掩码：感知区域 1，语义区域 0"""
        mask = self.gen.get_mask(training=False)
        assert mask[:16].sum().item() == 16.0  # 感知区域全 1
        assert mask[16:].sum().item() == 0.0   # 语义区域全 0

    def test_masked_error_excludes_semantic(self):
        """推理掩码下误差只计算感知区域"""
        config = SEIAConfig(observation_frame_width=FRAME_WIDTH)
        node = SEIANode(config)

        frame_t = self.gen.get_frame(0)
        prediction = node.forward(frame_t)
        frame_t1 = self.gen.get_frame(1)

        # 推理掩码：语义区域不参与误差
        mask = self.gen.get_mask(training=False)
        masked_error = node.compute_prediction_error(prediction, frame_t1, mask=mask)

        # 手动计算：只取感知区域的 MSE
        sensory_error = torch.mean((prediction[:16] - frame_t1[:16]) ** 2)
        assert torch.allclose(masked_error, sensory_error, atol=1e-6)


def run_semantic_training(seed: int = 42, max_steps: int = 512) -> dict:
    """带语义区域的 Step 0 训练。"""
    torch.manual_seed(seed)

    config = SEIAConfig(observation_frame_width=FRAME_WIDTH)
    node = SEIANode(config)
    data = ShiftSequenceGenerator(width=16, semantic_width=SEMANTIC_WIDTH)
    fm_tracker = FMTracker(window_size=config.fm_window_size)

    errors = []
    train_mask = data.get_mask(training=True)

    for t in range(max_steps):
        frame_t = data.get_frame(t)
        prediction = node.forward(frame_t)
        frame_t1 = data.get_frame(t + 1)
        pred_error = node.compute_prediction_error(prediction, frame_t1, mask=train_mask)
        loss = node.local_update(pred_error)
        fm_tracker.record_step(loss, node.param_count, node.activation_count)
        errors.append(loss)

    return {
        "node": node,
        "data": data,
        "errors": errors,
        "final_fm": fm_tracker.latest_fm,
    }


class TestSemanticPrediction:
    """训练后预测能力验证。"""

    def test_prediction_with_semantic(self):
        """训练后感知区域 argmax 正确率 100%"""
        result = run_semantic_training(seed=42)
        node, data = result["node"], result["data"]

        correct = 0
        with torch.no_grad():
            for i in range(16):
                frame = data.get_frame(i)
                pred = node.forward(frame)
                target = data.get_frame(i + 1)
                # 感知区域 argmax
                if pred[:16].argmax().item() == target[:16].argmax().item():
                    correct += 1

        accuracy = correct / 16
        assert accuracy == 1.0, f"感知区域预测准确率: {accuracy:.2%}"

    def test_semantic_prediction(self):
        """训练后语义区域 argmax 也能预测正确（从感知数据推断象限标签）"""
        result = run_semantic_training(seed=42)
        node, data = result["node"], result["data"]

        correct = 0
        with torch.no_grad():
            for i in range(16):
                frame = data.get_frame(i)
                pred = node.forward(frame)
                target = data.get_frame(i + 1)
                # 语义区域 argmax
                if pred[16:].argmax().item() == target[16:].argmax().item():
                    correct += 1

        accuracy = correct / 16
        assert accuracy == 1.0, f"语义区域预测准确率: {accuracy:.2%}"

    def test_fm_positive(self):
        """训练后 FM 为正值"""
        result = run_semantic_training(seed=42)
        assert result["final_fm"] > 0, f"FM 为负: {result['final_fm']}"

    def test_error_decreasing(self):
        """误差呈下降趋势"""
        result = run_semantic_training(seed=42)
        errors = result["errors"]
        early_avg = sum(errors[:50]) / 50
        late_avg = sum(errors[-50:]) / 50
        assert late_avg < early_avg * 0.5, "误差未呈下降趋势"
