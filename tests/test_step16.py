"""
Step 16 测试：PI 宽度扩展 + 跨 Tile 置信度加权聚合。

Quick 测试（单元级）：
  - PI=16 节点创建与训练
  - 聚合函数（简单平均、置信度加权）
  - 帧分割与掩码
  - WTA 选择在不同 PI 宽度下工作
  - 置信度加权的数学正确性

Functional 测试：
  - PI=16 训练 loss 下降
  - PI=16 WTA 分裂
  - PI=16 准确率高于随机
  - 加权聚合 vs 简单平均
  - PI=16 弱类改善

核心模块零修改（第 14 次验证）。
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

# ============================================================
# 常量
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 206
POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]


# ============================================================
# 辅助函数
# ============================================================
def make_tile_config(pi_width=8, lr=1e-3):
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=pi_width,
        learning_rate=lr,
        horizontal_split_z=2.5,
        adaptive_threshold_warmup=100,
        freeze_error_threshold=0.06,
        freeze_patience=80,
        freeze_permanent=True,
    )


def make_node(pi_width=8, lr=1e-3):
    config = make_tile_config(pi_width=pi_width, lr=lr)
    return SEIANode(config), config


def split_frame(frame):
    pixels = frame[:784].reshape(28, 28)
    semantic = frame[784:]
    patches = {}
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            patch = pixels[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = torch.cat([patch, semantic.clone()])
    return patches


def apply_dropout(frame):
    out = frame.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def train_mask():
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = 20.0
    return mask


def aggregate_simple(semantic_preds, tile_errors):
    return torch.stack(semantic_preds).mean(dim=0)


def aggregate_weighted(semantic_preds, tile_errors, eps=1e-8):
    weights = torch.tensor([1.0 / (e + eps) for e in tile_errors])
    weights = weights / weights.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1)).sum(dim=0)


# ============================================================
# Quick 测试
# ============================================================
class TestPI16NodeCreation:
    """PI=16 节点创建。"""

    def test_pi16_config_valid(self):
        config = make_tile_config(pi_width=16)
        assert config.prediction_interface_width == 16
        assert config.observation_frame_width == FRAME_WIDTH

    def test_pi16_node_forward(self):
        node, _ = make_node(pi_width=16)
        inp = torch.randn(FRAME_WIDTH)
        pred = node.forward(inp)
        assert pred.shape == (FRAME_WIDTH,)

    def test_pi16_encoder_output_width(self):
        node, _ = make_node(pi_width=16)
        inp = torch.randn(FRAME_WIDTH)
        pi = node.encode(inp)
        assert pi.shape == (16,)

    def test_pi16_param_count_larger_than_pi8(self):
        node8, _ = make_node(pi_width=8)
        node16, _ = make_node(pi_width=16)
        assert node16.param_count > node8.param_count

    def test_pi16_param_count_ratio(self):
        """PI=16 参数约为 PI=8 的 2 倍。"""
        node8, _ = make_node(pi_width=8)
        node16, _ = make_node(pi_width=16)
        ratio = node16.param_count / node8.param_count
        assert 1.5 < ratio < 2.5

    def test_pi16_local_update(self):
        node, _ = make_node(pi_width=16)
        inp = torch.randn(FRAME_WIDTH)
        tgt = torch.randn(FRAME_WIDTH)
        pred = node.forward(inp)
        err = node.compute_prediction_error(pred, tgt)
        loss = node.local_update(err)
        assert loss > 0


class TestAggregation:
    """聚合函数测试。"""

    def test_simple_average_equal_inputs(self):
        preds = [torch.ones(10) * i for i in range(4)]
        errs = [0.1, 0.1, 0.1, 0.1]
        result = aggregate_simple(preds, errs)
        expected = torch.tensor([0.0 + 1.0 + 2.0 + 3.0]) / 4
        assert torch.allclose(result[0:1], expected, atol=1e-6)

    def test_weighted_high_confidence_dominates(self):
        """低误差 Tile 的预测应主导结果。"""
        pred_low_err = torch.ones(10) * 5.0
        pred_high_err = torch.ones(10) * 0.0
        preds = [pred_low_err, pred_high_err, pred_high_err, pred_high_err]
        errs = [0.001, 1.0, 1.0, 1.0]
        result = aggregate_weighted(preds, errs)
        assert result[0].item() > 3.0

    def test_weighted_equal_errors_equals_simple(self):
        """误差相同时加权 = 简单平均。"""
        preds = [torch.randn(10) for _ in range(4)]
        errs = [0.5, 0.5, 0.5, 0.5]
        simple = aggregate_simple(preds, errs)
        weighted = aggregate_weighted(preds, errs)
        assert torch.allclose(simple, weighted, atol=1e-5)

    def test_weighted_output_shape(self):
        preds = [torch.randn(SEMANTIC_WIDTH) for _ in range(4)]
        errs = [0.1, 0.2, 0.3, 0.4]
        result = aggregate_weighted(preds, errs)
        assert result.shape == (SEMANTIC_WIDTH,)

    def test_weighted_zero_error_handled(self):
        """误差为零不导致除零。"""
        preds = [torch.randn(10) for _ in range(4)]
        errs = [0.0, 0.1, 0.2, 0.3]
        result = aggregate_weighted(preds, errs)
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

    def test_weighted_single_tile_dominant(self):
        """单 Tile 误差极低时几乎独占权重。"""
        target = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        noise = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        preds = [target, noise, noise, noise]
        errs = [1e-6, 1.0, 1.0, 1.0]
        result = aggregate_weighted(preds, errs)
        assert result.argmax().item() == 0


class TestFrameSplitting:
    """帧分割测试。"""

    def test_split_preserves_semantic(self):
        gen = MNISTGenerator(block_size=10, train=True, seed=42,
                             semantic_weight=1.0, input_semantic_dropout=0.0)
        frame, _ = gen.step()
        patches = split_frame(frame)
        semantic_orig = frame[784:]
        for pos in POSITIONS:
            semantic_patch = patches[pos][PERCEPTION_WIDTH:]
            assert torch.allclose(semantic_patch, semantic_orig, atol=1e-6)

    def test_split_pixel_coverage(self):
        """4 Tile 覆盖所有 784 像素。"""
        frame = torch.arange(784, dtype=torch.float32)
        frame = torch.cat([frame, torch.zeros(10)])
        patches = split_frame(frame)
        reconstructed = torch.zeros(28, 28)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                patch_pixels = patches[(r, c)][:PERCEPTION_WIDTH].reshape(PATCH_H, PATCH_W)
                reconstructed[r * PATCH_H:(r + 1) * PATCH_H,
                              c * PATCH_W:(c + 1) * PATCH_W] = patch_pixels
        assert torch.allclose(reconstructed.reshape(-1), frame[:784])


class TestWTADifferentPI:
    """WTA 在不同 PI 宽度下工作。"""

    def test_wta_selection_pi8(self):
        config = make_tile_config(pi_width=8)
        nodes = [SEIANode(config) for _ in range(3)]
        inp = torch.randn(FRAME_WIDTH)

        errors = []
        for n in nodes:
            with torch.no_grad():
                pred = n.forward(inp)
                err = ((pred[:PERCEPTION_WIDTH] - inp[:PERCEPTION_WIDTH]) ** 2).mean().item()
            errors.append(err)
        winner = min(range(len(errors)), key=lambda i: errors[i])
        assert 0 <= winner < 3

    def test_wta_selection_pi16(self):
        config = make_tile_config(pi_width=16)
        nodes = [SEIANode(config) for _ in range(3)]
        inp = torch.randn(FRAME_WIDTH)

        errors = []
        for n in nodes:
            with torch.no_grad():
                pred = n.forward(inp)
                err = ((pred[:PERCEPTION_WIDTH] - inp[:PERCEPTION_WIDTH]) ** 2).mean().item()
            errors.append(err)
        winner = min(range(len(errors)), key=lambda i: errors[i])
        assert 0 <= winner < 3

    def test_pi16_pi_variance_computable(self):
        """PI=16 的 PI 方差可正常计算。"""
        node, _ = make_node(pi_width=16)
        inp = torch.randn(FRAME_WIDTH)
        with torch.no_grad():
            pi = node.encode(inp)
        var = pi.var().item()
        assert var >= 0

    def test_bifurcation_works_with_pi16(self):
        config = make_tile_config(pi_width=16)
        bif = BifurcationTrigger(config)
        node = SEIANode(config)
        for _ in range(200):
            inp = torch.randn(FRAME_WIDTH)
            with torch.no_grad():
                pi = node.encode(inp)
            bif.record_step(0.1, pi)
        # 不需要触发分裂，只需不崩溃
        _ = bif.should_split_horizontal()

    def test_freezing_works_with_pi16(self):
        config = make_tile_config(pi_width=16)
        ft = FreezingTracker(config)
        for _ in range(200):
            ft.record_step(0.001)
        # 可以检查冻结（不一定触发）
        _ = ft.should_freeze()


class TestCloneMutatePI16:
    """PI=16 克隆变异。"""

    def test_clone_mutate_pi16(self):
        node, config = make_node(pi_width=16)
        inp = torch.randn(FRAME_WIDTH)
        tgt = torch.randn(FRAME_WIDTH)
        for _ in range(10):
            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt)
            node.local_update(err)

        child = SEIANode(config)
        parent_state = node.get_state()
        child.load_state(parent_state)

        for module in [child.encoder, child.decoder]:
            for param in module.parameters():
                param.requires_grad = True
        all_params = list(child.encoder.parameters()) + list(child.decoder.parameters())
        child.optimizer = torch.optim.Adam(all_params, lr=config.learning_rate)

        for module in [child.encoder, child.decoder]:
            for param in module.parameters():
                noise = torch.randn_like(param.data) * 0.01
                param.data = param.data * 0.9 + noise * 0.1

        child_pred = child.forward(inp)
        assert child_pred.shape == (FRAME_WIDTH,)

    def test_clone_preserves_pi_width(self):
        node, config = make_node(pi_width=16)
        child = SEIANode(config)
        child.load_state(node.get_state())
        pi = child.encode(torch.randn(FRAME_WIDTH))
        assert pi.shape == (16,)


# ============================================================
# Functional 测试
# ============================================================
class TestPI16Training:
    """PI=16 训练功能测试。"""

    @pytest.mark.functional
    def test_pi16_loss_decreases(self):
        """PI=16 节点训练 200 步，loss 应下降。"""
        torch.manual_seed(42)
        node, config = make_node(pi_width=16, lr=5e-4)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        losses_early = []
        losses_late = []
        for step in range(200):
            inp_frame, tgt_frame = gen.step()
            patches_inp = split_frame(inp_frame)
            patches_tgt = split_frame(tgt_frame)
            patch_inp = apply_dropout(patches_inp[(0, 0)])
            patch_tgt = patches_tgt[(0, 0)]

            pred = node.forward(patch_inp)
            err = node.compute_prediction_error(pred, patch_tgt, mask=mask)
            loss = node.local_update(err)

            if step < 50:
                losses_early.append(loss)
            if step >= 150:
                losses_late.append(loss)

        avg_early = sum(losses_early) / len(losses_early)
        avg_late = sum(losses_late) / len(losses_late)
        assert avg_late < avg_early, (
            f"PI=16 loss 未下降: early={avg_early:.6f}, late={avg_late:.6f}"
        )

    @pytest.mark.functional
    def test_pi16_wta_produces_splits(self):
        """PI=16 WTA 训练应产生分裂（在 MNIST 多样数据上）。"""
        torch.manual_seed(42)
        config = make_tile_config(pi_width=16, lr=5e-4)
        node = SEIANode(config)
        bif = BifurcationTrigger(config)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        split_detected = False
        for step in range(2000):
            inp_frame, tgt_frame = gen.step()
            patches_inp = split_frame(inp_frame)
            patches_tgt = split_frame(tgt_frame)
            patch_inp = apply_dropout(patches_inp[(0, 0)])
            patch_tgt = patches_tgt[(0, 0)]

            pred = node.forward(patch_inp)
            err = node.compute_prediction_error(pred, patch_tgt, mask=mask)
            loss = node.local_update(err)

            with torch.no_grad():
                pi = node.encode(patch_inp)
            bif.record_step(loss, pi)

            if bif.should_split_horizontal():
                split_detected = True
                break

        assert split_detected, "PI=16 在 2000 步内未触发分裂"

    @pytest.mark.functional
    def test_pi16_accuracy_above_random(self):
        """PI=16 单 Tile 单节点准确率应高于随机 (>10%)。"""
        torch.manual_seed(42)
        node, config = make_node(pi_width=16, lr=5e-4)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        for _ in range(500):
            inp_frame, tgt_frame = gen.step()
            patches_inp = split_frame(inp_frame)
            patches_tgt = split_frame(tgt_frame)
            patch_inp = apply_dropout(patches_inp[(0, 0)])
            patch_tgt = patches_tgt[(0, 0)]
            pred = node.forward(patch_inp)
            err = node.compute_prediction_error(pred, patch_tgt, mask=mask)
            node.local_update(err)

        gen_eval = MNISTGenerator(
            block_size=1, train=False, seed=9999,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )
        correct = 0
        total = 0
        with torch.no_grad():
            for _ in range(200):
                frame, _ = gen_eval.step()
                patches = split_frame(frame)
                true_label = frame[784:].argmax().item()
                patch = apply_dropout(patches[(0, 0)])
                pred = node.forward(patch)
                predicted = pred[PERCEPTION_WIDTH:].argmax().item()
                if predicted == true_label:
                    correct += 1
                total += 1

        accuracy = correct / total
        assert accuracy > 0.15, f"PI=16 单 Tile 准确率仅 {accuracy:.1%}，应 > 15%"

    @pytest.mark.functional
    def test_weighted_aggregation_not_worse(self):
        """加权聚合在多 Tile 场景不劣于简单平均（小规模验证）。"""
        torch.manual_seed(42)
        config = make_tile_config(pi_width=8, lr=5e-4)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        tile_nodes = {}
        for pos in POSITIONS:
            node = SEIANode(config)
            tile_nodes[pos] = node

        for _ in range(300):
            inp_frame, tgt_frame = gen.step()
            patches_inp = split_frame(inp_frame)
            patches_tgt = split_frame(tgt_frame)
            for pos in POSITIONS:
                patch_inp = apply_dropout(patches_inp[pos])
                patch_tgt = patches_tgt[pos]
                pred = tile_nodes[pos].forward(patch_inp)
                err = tile_nodes[pos].compute_prediction_error(pred, patch_tgt, mask=mask)
                tile_nodes[pos].local_update(err)

        gen_eval = MNISTGenerator(
            block_size=1, train=False, seed=9999,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )

        correct_simple = 0
        correct_weighted = 0
        total = 0

        with torch.no_grad():
            for _ in range(100):
                frame, _ = gen_eval.step()
                patches = split_frame(frame)
                true_label = frame[784:].argmax().item()

                sem_preds = []
                tile_errs = []
                for pos in POSITIONS:
                    patch = apply_dropout(patches[pos])
                    pred = tile_nodes[pos].forward(patch)
                    err = ((pred[:PERCEPTION_WIDTH] - patch[:PERCEPTION_WIDTH]) ** 2).mean().item()
                    sem_preds.append(pred[PERCEPTION_WIDTH:])
                    tile_errs.append(err)

                pred_s = aggregate_simple(sem_preds, tile_errs).argmax().item()
                pred_w = aggregate_weighted(sem_preds, tile_errs).argmax().item()

                if pred_s == true_label:
                    correct_simple += 1
                if pred_w == true_label:
                    correct_weighted += 1
                total += 1

        acc_simple = correct_simple / total
        acc_weighted = correct_weighted / total
        assert acc_weighted >= acc_simple - 0.05, (
            f"加权({acc_weighted:.1%})显著劣于简单({acc_simple:.1%})"
        )
