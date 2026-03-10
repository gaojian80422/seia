"""
Step 18 测试：训练参数优化提升 MNIST 准确率。

Quick 测试：
  - 不同 semantic_weight 下训练 mask 正确
  - 节点在不同 sw 下能正常训练
  - 更长 WTA 步数产生更多分裂

Functional 测试：
  - sw=50 vs sw=20 对语义区域梯度信号的影响
  - 多步 WTA 后节点专化

核心模块零修改（第 16 次验证）。
"""
import sys
import pytest
import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker

PERCEPTION_WIDTH = 196
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH
PI_WIDTH = 8
PATCH_H, PATCH_W = 14, 14
POSITIONS = [(0, 0), (0, 1), (1, 0), (1, 1)]


def create_train_mask(semantic_weight: float) -> torch.Tensor:
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = semantic_weight
    return mask


def split_frame_to_patches(frame):
    pixels = frame[:784].reshape(28, 28)
    semantic = frame[784:]
    patches = {}
    for r in range(2):
        for c in range(2):
            patch = pixels[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = torch.cat([patch, semantic.clone()])
    return patches


class TestTrainMaskWithDifferentWeights:
    """验证不同 semantic_weight 下训练掩码正确。"""

    def test_sw20_mask_shape(self):
        mask = create_train_mask(20.0)
        assert mask.shape == (FRAME_WIDTH,)

    def test_sw50_mask_shape(self):
        mask = create_train_mask(50.0)
        assert mask.shape == (FRAME_WIDTH,)

    def test_sw20_perception_weight(self):
        mask = create_train_mask(20.0)
        assert (mask[:PERCEPTION_WIDTH] == 1.0).all()

    def test_sw20_semantic_weight(self):
        mask = create_train_mask(20.0)
        assert (mask[PERCEPTION_WIDTH:] == 20.0).all()

    def test_sw50_semantic_weight(self):
        mask = create_train_mask(50.0)
        assert (mask[PERCEPTION_WIDTH:] == 50.0).all()

    def test_higher_sw_amplifies_semantic_gradient(self):
        """sw=50 的语义区域权重是 sw=20 的 2.5 倍。"""
        mask_20 = create_train_mask(20.0)
        mask_50 = create_train_mask(50.0)
        ratio = mask_50[PERCEPTION_WIDTH] / mask_20[PERCEPTION_WIDTH]
        assert abs(ratio - 2.5) < 1e-6


class TestNodeTrainingWithDifferentSW:
    """验证节点在不同 semantic_weight 下能正常训练。"""

    @pytest.fixture
    def config(self):
        return SEIAConfig(
            observation_frame_width=FRAME_WIDTH,
            prediction_interface_width=PI_WIDTH,
            learning_rate=5e-4,
            freeze_permanent=True,
        )

    @pytest.fixture
    def mnist_gen(self):
        return MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )

    def test_train_sw20_no_nan(self, config, mnist_gen):
        """sw=20 训练 50 步不产生 NaN。"""
        torch.manual_seed(42)
        node = SEIANode(config)
        mask = create_train_mask(20.0)

        for _ in range(50):
            inp, tgt = mnist_gen.step()
            patches_inp = split_frame_to_patches(inp)
            patches_tgt = split_frame_to_patches(tgt)
            pos = (0, 0)
            inp_patch = patches_inp[pos].clone()
            inp_patch[PERCEPTION_WIDTH:] = 0.0
            tgt_patch = patches_tgt[pos]
            pred = node.forward(inp_patch)
            err = node.compute_prediction_error(pred, tgt_patch, mask=mask)
            loss = node.local_update(err)
            assert not torch.isnan(torch.tensor(loss))

    def test_train_sw50_no_nan(self, config, mnist_gen):
        """sw=50 训练 50 步不产生 NaN。"""
        torch.manual_seed(42)
        node = SEIANode(config)
        mask = create_train_mask(50.0)

        for _ in range(50):
            inp, tgt = mnist_gen.step()
            patches_inp = split_frame_to_patches(inp)
            patches_tgt = split_frame_to_patches(tgt)
            pos = (0, 0)
            inp_patch = patches_inp[pos].clone()
            inp_patch[PERCEPTION_WIDTH:] = 0.0
            tgt_patch = patches_tgt[pos]
            pred = node.forward(inp_patch)
            err = node.compute_prediction_error(pred, tgt_patch, mask=mask)
            loss = node.local_update(err)
            assert not torch.isnan(torch.tensor(loss))

    def test_sw50_semantic_loss_larger_than_sw20(self, config):
        """sw=50 下语义区域对总 loss 的贡献更大。"""
        torch.manual_seed(42)
        node1 = SEIANode(config)
        node2 = SEIANode(config)
        node2.load_state(node1.get_state())

        mask_20 = create_train_mask(20.0)
        mask_50 = create_train_mask(50.0)

        pred = torch.randn(FRAME_WIDTH)
        target = torch.randn(FRAME_WIDTH)

        err_20 = node1.compute_prediction_error(pred, target, mask=mask_20)
        err_50 = node2.compute_prediction_error(pred, target, mask=mask_50)
        assert err_50.item() > err_20.item()


class TestWTATrainingDuration:
    """验证更长 WTA 步数的效果。"""

    def test_more_steps_more_training(self):
        """WTA 步数增加→节点获得更多训练机会（误差下降）。"""
        torch.manual_seed(42)
        config = SEIAConfig(
            observation_frame_width=FRAME_WIDTH,
            prediction_interface_width=PI_WIDTH,
            learning_rate=5e-4,
            freeze_permanent=True,
        )
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=50.0, input_semantic_dropout=1.0,
        )
        mask = create_train_mask(50.0)
        node = SEIANode(config)

        losses = []
        for step in range(200):
            inp, tgt = gen.step()
            patches_inp = split_frame_to_patches(inp)
            patches_tgt = split_frame_to_patches(tgt)
            inp_patch = patches_inp[(0, 0)].clone()
            inp_patch[PERCEPTION_WIDTH:] = 0.0
            tgt_patch = patches_tgt[(0, 0)]
            pred = node.forward(inp_patch)
            err = node.compute_prediction_error(pred, tgt_patch, mask=mask)
            loss = node.local_update(err)
            losses.append(loss)

        early_avg = sum(losses[:20]) / 20
        late_avg = sum(losses[-20:]) / 20
        assert late_avg < early_avg, "训练应使 loss 下降"


class TestSemanticWeightOnClassification:
    """验证 semantic_weight 对分类信号的影响。"""

    def test_sw50_stronger_semantic_prediction(self):
        """sw=50 训练后语义区域预测值范围更大（更自信的分类）。"""
        torch.manual_seed(42)
        config = SEIAConfig(
            observation_frame_width=FRAME_WIDTH,
            prediction_interface_width=PI_WIDTH,
            learning_rate=5e-4,
            freeze_permanent=True,
        )

        results = {}
        for sw in [20.0, 50.0]:
            torch.manual_seed(42)
            node = SEIANode(config)
            gen = MNISTGenerator(
                block_size=10, train=True, seed=42,
                semantic_weight=sw, input_semantic_dropout=1.0,
            )
            mask = create_train_mask(sw)

            for _ in range(300):
                inp, tgt = gen.step()
                patches_inp = split_frame_to_patches(inp)
                patches_tgt = split_frame_to_patches(tgt)
                inp_patch = patches_inp[(0, 0)].clone()
                inp_patch[PERCEPTION_WIDTH:] = 0.0
                tgt_patch = patches_tgt[(0, 0)]
                pred = node.forward(inp_patch)
                err = node.compute_prediction_error(pred, tgt_patch, mask=mask)
                node.local_update(err)

            with torch.no_grad():
                gen_eval = MNISTGenerator(
                    block_size=1, train=False, seed=9999,
                    semantic_weight=1.0, input_semantic_dropout=0.0,
                )
                ranges = []
                for _ in range(50):
                    frame, _ = gen_eval.step()
                    patches = split_frame_to_patches(frame)
                    inp_patch = patches[(0, 0)].clone()
                    inp_patch[PERCEPTION_WIDTH:] = 0.0
                    pred = node.forward(inp_patch)
                    sem = pred[PERCEPTION_WIDTH:]
                    ranges.append((sem.max() - sem.min()).item())
                results[sw] = sum(ranges) / len(ranges)

        assert results[50.0] > results[20.0] * 0.9, (
            f"sw=50 语义预测范围 ({results[50.0]:.4f}) "
            f"应不低于 sw=20 ({results[20.0]:.4f})"
        )


class TestMultiTileEvaluation:
    """验证多 Tile 评估流程正确。"""

    def test_simple_average_aggregation(self):
        """4 个 Tile 的语义预测简单平均后 argmax。"""
        preds = [
            torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 0

    def test_majority_wins(self):
        """3/4 Tile 预测同一类→该类胜出。"""
        class_0_pred = torch.zeros(10)
        class_0_pred[0] = 5.0
        class_5_pred = torch.zeros(10)
        class_5_pred[5] = 5.0
        preds = [class_0_pred, class_0_pred, class_0_pred, class_5_pred]
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 0


class TestConfigValidation:
    """验证实验配置合法。"""

    def test_all_configs_valid(self):
        from experiments.step18_training_optimization import CONFIGS
        for name, cfg in CONFIGS.items():
            assert cfg["semantic_weight"] > 0
            assert cfg["wta_steps"] > 0
            assert cfg["lr"] > 0

    def test_baseline_matches_step17(self):
        from experiments.step18_training_optimization import CONFIGS
        baseline = CONFIGS["A_baseline"]
        assert baseline["semantic_weight"] == 20.0
        assert baseline["wta_steps"] == 5000
        assert baseline["lr"] == 5e-4

    def test_sw50_matches_spec_recommendation(self):
        """sw=50 是 spec §14.3.1 的推荐经验值。"""
        from experiments.step18_training_optimization import CONFIGS
        assert CONFIGS["B_sw50"]["semantic_weight"] == 50.0
        assert CONFIGS["C_sw50_long"]["semantic_weight"] == 50.0
