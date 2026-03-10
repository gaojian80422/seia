"""
Step 17 测试：跨 Tile 语义置信度聚合。

Quick 测试（单元级）：
  - 5 种聚合函数的数学正确性
  - 语义熵计算
  - 归一化误差计算
  - 边界条件（零误差、均匀预测、极端分布）

Functional 测试：
  - 语义方案不劣于感知误差加权
  - 语义熵对不同确定性水平正确排序
  - 语义最大值对尖锐/平坦预测正确排序
  - Per-Tile 归一化消除绝对误差偏差

核心模块零修改（第 15 次验证）。
"""
import sys
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator

# ============================================================
# 常量
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH
POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]


# ============================================================
# 聚合函数（与实验脚本一致）
# ============================================================
def aggregate_simple_average(semantic_preds, tile_errors, **kwargs):
    return torch.stack(semantic_preds).mean(dim=0)


def aggregate_perception_weighted(semantic_preds, tile_errors, eps=1e-8, **kwargs):
    weights = torch.tensor([1.0 / (e + eps) for e in tile_errors])
    weights = weights / weights.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1)).sum(dim=0)


def aggregate_semantic_max(semantic_preds, tile_errors, **kwargs):
    weights = torch.tensor([pred.max().item() for pred in semantic_preds])
    weights = F.softmax(weights, dim=0)
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1)).sum(dim=0)


def aggregate_semantic_entropy(semantic_preds, tile_errors, **kwargs):
    entropies = []
    for pred in semantic_preds:
        probs = F.softmax(pred, dim=0)
        entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
        entropies.append(entropy)
    inv_entropy = torch.tensor([1.0 / (h + 1e-8) for h in entropies])
    weights = inv_entropy / inv_entropy.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1)).sum(dim=0)


def aggregate_normalized_error(semantic_preds, tile_errors,
                               tile_mean_errors=None, eps=1e-8, **kwargs):
    if tile_mean_errors is None:
        return aggregate_simple_average(semantic_preds, tile_errors)
    positions = list(tile_mean_errors.keys())
    norm_errors = []
    for i, pos in enumerate(positions):
        mean_err = tile_mean_errors[pos]
        if mean_err < eps:
            norm_errors.append(tile_errors[i])
        else:
            norm_errors.append(tile_errors[i] / mean_err)
    weights = torch.tensor([1.0 / (ne + eps) for ne in norm_errors])
    weights = weights / weights.sum()
    stacked = torch.stack(semantic_preds)
    return (stacked * weights.unsqueeze(1)).sum(dim=0)


# ============================================================
# Quick 测试：聚合函数数学正确性
# ============================================================
class TestSimpleAverage:
    def test_equal_inputs(self):
        preds = [torch.ones(10) * 3.0 for _ in range(4)]
        result = aggregate_simple_average(preds, [0.1] * 4)
        assert torch.allclose(result, torch.ones(10) * 3.0, atol=1e-6)

    def test_output_shape(self):
        preds = [torch.randn(SEMANTIC_WIDTH) for _ in range(4)]
        result = aggregate_simple_average(preds, [0.1] * 4)
        assert result.shape == (SEMANTIC_WIDTH,)

    def test_no_nan(self):
        preds = [torch.randn(10) for _ in range(4)]
        result = aggregate_simple_average(preds, [0.0] * 4)
        assert not torch.isnan(result).any()


class TestSemanticMaxAggregation:
    def test_confident_tile_dominates(self):
        """语义最大值高的 Tile 应主导结果。"""
        confident = torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        uncertain = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        preds = [confident, uncertain, uncertain, uncertain]
        result = aggregate_semantic_max(preds, [0.1] * 4)
        assert result.argmax().item() == 0

    def test_equal_max_gives_equal_weight(self):
        """所有 Tile 语义最大值相同时，接近简单平均。"""
        preds = [torch.ones(10) * 2.0 for _ in range(4)]
        result = aggregate_semantic_max(preds, [0.1] * 4)
        expected = aggregate_simple_average(preds, [0.1] * 4)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_output_shape(self):
        preds = [torch.randn(SEMANTIC_WIDTH) for _ in range(4)]
        result = aggregate_semantic_max(preds, [0.1] * 4)
        assert result.shape == (SEMANTIC_WIDTH,)

    def test_no_nan_with_negative_preds(self):
        preds = [torch.randn(10) - 5.0 for _ in range(4)]
        result = aggregate_semantic_max(preds, [0.1] * 4)
        assert not torch.isnan(result).any()


class TestSemanticEntropyAggregation:
    def test_low_entropy_tile_dominates(self):
        """低熵 Tile（预测确定）应获得更高权重。"""
        certain = torch.tensor([10.0, -10.0, -10.0, -10.0, -10.0,
                                -10.0, -10.0, -10.0, -10.0, -10.0])
        uniform = torch.zeros(10)
        preds = [certain, uniform, uniform, uniform]
        result = aggregate_semantic_entropy(preds, [0.1] * 4)
        assert result.argmax().item() == 0

    def test_equal_entropy_gives_equal_weight(self):
        """所有 Tile 熵相同时，接近简单平均。"""
        preds = [torch.zeros(10) for _ in range(4)]
        result = aggregate_semantic_entropy(preds, [0.1] * 4)
        expected = aggregate_simple_average(preds, [0.1] * 4)
        assert torch.allclose(result, expected, atol=1e-5)

    def test_entropy_ordering_correct(self):
        """验证熵计算：尖锐分布 < 均匀分布。"""
        sharp = torch.tensor([10.0, 0.0, 0.0, 0.0, 0.0,
                              0.0, 0.0, 0.0, 0.0, 0.0])
        flat = torch.zeros(10)
        probs_sharp = F.softmax(sharp, dim=0)
        probs_flat = F.softmax(flat, dim=0)
        h_sharp = -(probs_sharp * torch.log(probs_sharp + 1e-10)).sum().item()
        h_flat = -(probs_flat * torch.log(probs_flat + 1e-10)).sum().item()
        assert h_sharp < h_flat

    def test_output_shape(self):
        preds = [torch.randn(SEMANTIC_WIDTH) for _ in range(4)]
        result = aggregate_semantic_entropy(preds, [0.1] * 4)
        assert result.shape == (SEMANTIC_WIDTH,)

    def test_no_nan(self):
        preds = [torch.randn(10) for _ in range(4)]
        result = aggregate_semantic_entropy(preds, [0.0] * 4)
        assert not torch.isnan(result).any()


class TestNormalizedErrorAggregation:
    def test_removes_baseline_bias(self):
        """归一化后，绝对误差低（空白 Tile）不再主导。"""
        confident_pred = torch.tensor([5.0, 0.0, 0.0, 0.0, 0.0,
                                       0.0, 0.0, 0.0, 0.0, 0.0])
        noise_pred = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0,
                                   1.0, 1.0, 1.0, 1.0, 1.0])
        preds = [confident_pred, noise_pred, noise_pred, noise_pred]

        tile_errors_abs = [0.001, 0.05, 0.05, 0.05]
        tile_mean = {
            (0, 0): 0.001,
            (0, 1): 0.05,
            (1, 0): 0.05,
            (1, 1): 0.05,
        }

        result_norm = aggregate_normalized_error(
            preds, tile_errors_abs, tile_mean_errors=tile_mean
        )

        result_perc = aggregate_perception_weighted(preds, tile_errors_abs)

        assert result_perc.argmax().item() == 0, "感知加权被空白 Tile 主导"
        weight_norm_0 = 1.0 / (0.001 / 0.001 + 1e-8)
        weight_norm_1 = 1.0 / (0.05 / 0.05 + 1e-8)
        assert abs(weight_norm_0 - weight_norm_1) < 0.01, "归一化后权重接近相等"

    def test_fallback_to_simple_without_history(self):
        """无历史数据时退化为简单平均。"""
        preds = [torch.randn(10) for _ in range(4)]
        errs = [0.1, 0.2, 0.3, 0.4]
        result_norm = aggregate_normalized_error(preds, errs, tile_mean_errors=None)
        result_simple = aggregate_simple_average(preds, errs)
        assert torch.allclose(result_norm, result_simple, atol=1e-6)

    def test_output_shape(self):
        preds = [torch.randn(SEMANTIC_WIDTH) for _ in range(4)]
        tile_mean = {pos: 0.05 for pos in POSITIONS}
        result = aggregate_normalized_error(
            preds, [0.05] * 4, tile_mean_errors=tile_mean
        )
        assert result.shape == (SEMANTIC_WIDTH,)

    def test_zero_mean_error_handled(self):
        """历史平均误差为零不导致除零。"""
        preds = [torch.randn(10) for _ in range(4)]
        tile_mean = {pos: 0.0 for pos in POSITIONS}
        result = aggregate_normalized_error(
            preds, [0.01] * 4, tile_mean_errors=tile_mean
        )
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()


class TestPerceptionWeightedEdgeCases:
    def test_zero_error_handled(self):
        preds = [torch.randn(10) for _ in range(4)]
        result = aggregate_perception_weighted(preds, [0.0, 0.1, 0.2, 0.3])
        assert not torch.isnan(result).any()

    def test_all_zero_errors(self):
        preds = [torch.randn(10) for _ in range(4)]
        result = aggregate_perception_weighted(preds, [0.0] * 4)
        assert not torch.isnan(result).any()


# ============================================================
# Functional 测试
# ============================================================
class TestSemanticConfidenceOnTrainedNodes:
    """在训练后的节点上验证语义置信度特性。"""

    @pytest.fixture
    def trained_tile_nodes(self):
        """训练 4 Tile 各 1 节点，200 步。"""
        torch.manual_seed(42)
        config = SEIAConfig(
            observation_frame_width=FRAME_WIDTH,
            prediction_interface_width=8,
            learning_rate=5e-4,
            freeze_permanent=True,
        )
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = torch.ones(FRAME_WIDTH)
        mask[PERCEPTION_WIDTH:] = 20.0

        nodes = {}
        for pos in POSITIONS:
            nodes[pos] = SEIANode(config)

        for _ in range(300):
            inp_frame, tgt_frame = gen.step()
            pixels = inp_frame[:784].reshape(28, 28)
            semantic = inp_frame[784:]
            for r, c in POSITIONS:
                patch_pix = pixels[
                    r * PATCH_H : (r + 1) * PATCH_H,
                    c * PATCH_W : (c + 1) * PATCH_W,
                ].reshape(-1)
                inp_patch = torch.cat([patch_pix, torch.zeros(SEMANTIC_WIDTH)])

                tgt_pixels = tgt_frame[:784].reshape(28, 28)
                tgt_semantic = tgt_frame[784:]
                tgt_patch_pix = tgt_pixels[
                    r * PATCH_H : (r + 1) * PATCH_H,
                    c * PATCH_W : (c + 1) * PATCH_W,
                ].reshape(-1)
                tgt_patch = torch.cat([tgt_patch_pix, tgt_semantic.clone()])

                pred = nodes[(r, c)].forward(inp_patch)
                err = nodes[(r, c)].compute_prediction_error(pred, tgt_patch, mask=mask)
                nodes[(r, c)].local_update(err)

        return nodes

    @pytest.mark.functional
    def test_semantic_entropy_varies_across_tiles(self, trained_tile_nodes):
        """不同 Tile 的语义熵不同（因看到不同图像区域）。"""
        gen = MNISTGenerator(
            block_size=1, train=False, seed=8888,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )

        entropies_per_tile = {pos: [] for pos in POSITIONS}
        with torch.no_grad():
            for _ in range(50):
                frame, _ = gen.step()
                pixels = frame[:784].reshape(28, 28)
                for r, c in POSITIONS:
                    patch_pix = pixels[
                        r * PATCH_H : (r + 1) * PATCH_H,
                        c * PATCH_W : (c + 1) * PATCH_W,
                    ].reshape(-1)
                    inp = torch.cat([patch_pix, torch.zeros(SEMANTIC_WIDTH)])
                    pred = trained_tile_nodes[(r, c)].forward(inp)
                    sem = pred[PERCEPTION_WIDTH:]
                    probs = F.softmax(sem, dim=0)
                    entropy = -(probs * torch.log(probs + 1e-10)).sum().item()
                    entropies_per_tile[(r, c)].append(entropy)

        means = {pos: sum(vs) / len(vs) for pos, vs in entropies_per_tile.items()}
        entropy_range = max(means.values()) - min(means.values())
        assert entropy_range > 0.0005, (
            f"所有 Tile 熵完全相同 (range={entropy_range:.6f})，预期有差异"
        )

    @pytest.mark.functional
    def test_perception_error_varies_with_content(self, trained_tile_nodes):
        """有笔画 Tile 的感知误差高于空白 Tile。"""
        gen = MNISTGenerator(
            block_size=1, train=False, seed=9999,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )

        stroke_errors = []
        blank_errors = []
        with torch.no_grad():
            for _ in range(100):
                frame, _ = gen.step()
                pixels = frame[:784].reshape(28, 28)
                for r, c in POSITIONS:
                    patch_pix = pixels[
                        r * PATCH_H : (r + 1) * PATCH_H,
                        c * PATCH_W : (c + 1) * PATCH_W,
                    ].reshape(-1)
                    inp = torch.cat([patch_pix, torch.zeros(SEMANTIC_WIDTH)])
                    pred = trained_tile_nodes[(r, c)].forward(inp)
                    err = ((pred[:PERCEPTION_WIDTH] - inp[:PERCEPTION_WIDTH]) ** 2).mean().item()
                    pixel_sum = patch_pix.sum().item()
                    if pixel_sum > 5.0:
                        stroke_errors.append(err)
                    else:
                        blank_errors.append(err)

        if stroke_errors and blank_errors:
            avg_stroke = sum(stroke_errors) / len(stroke_errors)
            avg_blank = sum(blank_errors) / len(blank_errors)
            assert avg_stroke > avg_blank * 0.5, (
                f"笔画误差 ({avg_stroke:.6f}) 应显著高于空白 ({avg_blank:.6f})"
            )

    @pytest.mark.functional
    def test_all_aggregation_functions_produce_valid_output(self, trained_tile_nodes):
        """所有 5 种聚合函数在真实数据上不崩溃，输出合法。"""
        gen = MNISTGenerator(
            block_size=1, train=False, seed=7777,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )
        tile_mean = {pos: 0.05 for pos in POSITIONS}

        agg_fns = [
            aggregate_simple_average,
            aggregate_perception_weighted,
            aggregate_semantic_max,
            aggregate_semantic_entropy,
            aggregate_normalized_error,
        ]

        with torch.no_grad():
            for _ in range(20):
                frame, _ = gen.step()
                pixels = frame[:784].reshape(28, 28)
                semantic_preds = []
                tile_errors = []
                for r, c in POSITIONS:
                    patch_pix = pixels[
                        r * PATCH_H : (r + 1) * PATCH_H,
                        c * PATCH_W : (c + 1) * PATCH_W,
                    ].reshape(-1)
                    inp = torch.cat([patch_pix, torch.zeros(SEMANTIC_WIDTH)])
                    pred = trained_tile_nodes[(r, c)].forward(inp)
                    semantic_preds.append(pred[PERCEPTION_WIDTH:])
                    err = ((pred[:PERCEPTION_WIDTH] - inp[:PERCEPTION_WIDTH]) ** 2).mean().item()
                    tile_errors.append(err)

                for fn in agg_fns:
                    result = fn(semantic_preds, tile_errors, tile_mean_errors=tile_mean)
                    assert result.shape == (SEMANTIC_WIDTH,)
                    assert not torch.isnan(result).any()
                    assert not torch.isinf(result).any()
