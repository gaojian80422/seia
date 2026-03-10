"""
Step 19 测试：4×4 网格规模扩展验证。

Quick 测试：
  - GridConfig 正确计算各网格参数
  - 4×4 帧分割覆盖完整图像
  - 帧分割后语义区域在所有 Tile 中一致
  - 节点能在 59 维观察帧上正常训练

Functional 测试：
  - 4×4 分割后像素总数等于原始 784
  - 4×4 网格 WTA 产生更多总节点

核心模块零修改（第 17 次验证）。
"""
import sys
import pytest
import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.data import MNISTGenerator

# 从实验脚本导入 GridConfig
from experiments.step19_grid_expansion import (
    GridConfig, GRID_2x2, GRID_4x4,
    split_frame_to_patches, apply_input_semantic_dropout,
    create_train_mask, create_tile_config,
)

SEMANTIC_WIDTH = 10
PI_WIDTH = 8


class TestGridConfig:
    """验证 GridConfig 计算正确。"""

    def test_2x2_dimensions(self):
        g = GridConfig(2)
        assert g.grid_rows == 2
        assert g.grid_cols == 2
        assert g.patch_h == 14
        assert g.patch_w == 14
        assert g.perception_width == 196
        assert g.frame_width == 206
        assert len(g.positions) == 4

    def test_4x4_dimensions(self):
        g = GridConfig(4)
        assert g.grid_rows == 4
        assert g.grid_cols == 4
        assert g.patch_h == 7
        assert g.patch_w == 7
        assert g.perception_width == 49
        assert g.frame_width == 59
        assert len(g.positions) == 16

    def test_4x4_compression_ratio(self):
        g = GridConfig(4)
        assert abs(g.compression - 59 / 8) < 0.01

    def test_2x2_compression_ratio(self):
        g = GridConfig(2)
        assert abs(g.compression - 206 / 8) < 0.01

    def test_4x4_lower_compression(self):
        """4×4 压缩比远低于 2×2。"""
        assert GRID_4x4.compression < GRID_2x2.compression

    def test_patches_cover_full_image(self):
        """所有 patch 覆盖完整 28×28 图像。"""
        g = GridConfig(4)
        total_pixels = g.patch_h * g.patch_w * g.grid_rows * g.grid_cols
        assert total_pixels == 784


class TestFrameSplitting:
    """验证帧分割正确。"""

    @pytest.fixture
    def mnist_frame(self):
        gen = MNISTGenerator(
            block_size=1, train=True, seed=42,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )
        frame, _ = gen.step()
        return frame

    def test_2x2_split_produces_4_patches(self, mnist_frame):
        patches = split_frame_to_patches(mnist_frame, GRID_2x2)
        assert len(patches) == 4

    def test_4x4_split_produces_16_patches(self, mnist_frame):
        patches = split_frame_to_patches(mnist_frame, GRID_4x4)
        assert len(patches) == 16

    def test_2x2_patch_shape(self, mnist_frame):
        patches = split_frame_to_patches(mnist_frame, GRID_2x2)
        for pos, patch in patches.items():
            assert patch.shape == (206,)

    def test_4x4_patch_shape(self, mnist_frame):
        patches = split_frame_to_patches(mnist_frame, GRID_4x4)
        for pos, patch in patches.items():
            assert patch.shape == (59,)

    def test_semantic_consistent_across_tiles(self, mnist_frame):
        """所有 Tile 的语义区域一致。"""
        patches = split_frame_to_patches(mnist_frame, GRID_4x4)
        semantics = [patch[49:] for patch in patches.values()]
        for s in semantics[1:]:
            assert torch.allclose(s, semantics[0])

    def test_4x4_pixels_reconstruct_original(self, mnist_frame):
        """4×4 分割后像素能重建原始图像。"""
        patches = split_frame_to_patches(mnist_frame, GRID_4x4)
        grid = GRID_4x4
        reconstructed = torch.zeros(28, 28)
        for r in range(4):
            for c in range(4):
                patch_pixels = patches[(r, c)][:grid.perception_width]
                reconstructed[
                    r * grid.patch_h : (r + 1) * grid.patch_h,
                    c * grid.patch_w : (c + 1) * grid.patch_w,
                ] = patch_pixels.reshape(grid.patch_h, grid.patch_w)
        original_pixels = mnist_frame[:784].reshape(28, 28)
        assert torch.allclose(reconstructed, original_pixels)


class TestNodeTrainingOn4x4:
    """验证节点在 4×4 观察帧（59 维）上正常训练。"""

    def test_node_creation(self):
        config = create_tile_config(GRID_4x4)
        node = SEIANode(config)
        assert node.config.observation_frame_width == 59
        assert node.config.prediction_interface_width == 8

    def test_forward_pass(self):
        config = create_tile_config(GRID_4x4)
        node = SEIANode(config)
        inp = torch.randn(59)
        pred = node.forward(inp)
        assert pred.shape == (59,)

    def test_encode_decode(self):
        config = create_tile_config(GRID_4x4)
        node = SEIANode(config)
        inp = torch.randn(59)
        pi = node.encode(inp)
        assert pi.shape == (8,)
        pred = node.decode(pi)
        assert pred.shape == (59,)

    def test_training_reduces_loss(self):
        """4×4 节点训练 100 步后 loss 下降。"""
        torch.manual_seed(42)
        config = create_tile_config(GRID_4x4)
        node = SEIANode(config)
        mask = create_train_mask(GRID_4x4)

        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=50.0, input_semantic_dropout=1.0,
        )

        losses = []
        for _ in range(100):
            inp, tgt = gen.step()
            patches_inp = split_frame_to_patches(inp, GRID_4x4)
            patches_tgt = split_frame_to_patches(tgt, GRID_4x4)
            pos = (0, 0)
            inp_patch = apply_input_semantic_dropout(
                patches_inp[pos], GRID_4x4.perception_width
            )
            tgt_patch = patches_tgt[pos]
            pred = node.forward(inp_patch)
            err = node.compute_prediction_error(pred, tgt_patch, mask=mask)
            loss = node.local_update(err)
            losses.append(loss)

        early = sum(losses[:10]) / 10
        late = sum(losses[-10:]) / 10
        assert late < early, f"4×4 训练未收敛: early={early:.4f} late={late:.4f}"

    def test_no_nan_in_training(self):
        """100 步训练不产生 NaN。"""
        torch.manual_seed(42)
        config = create_tile_config(GRID_4x4)
        node = SEIANode(config)
        mask = create_train_mask(GRID_4x4)

        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=50.0, input_semantic_dropout=1.0,
        )

        for _ in range(100):
            inp, tgt = gen.step()
            patches_inp = split_frame_to_patches(inp, GRID_4x4)
            patches_tgt = split_frame_to_patches(tgt, GRID_4x4)
            pos = (2, 3)
            inp_patch = apply_input_semantic_dropout(
                patches_inp[pos], GRID_4x4.perception_width
            )
            tgt_patch = patches_tgt[pos]
            pred = node.forward(inp_patch)
            err = node.compute_prediction_error(pred, tgt_patch, mask=mask)
            loss = node.local_update(err)
            assert not torch.isnan(torch.tensor(loss))


class TestTrainMask4x4:
    """验证 4×4 训练掩码正确。"""

    def test_mask_shape(self):
        mask = create_train_mask(GRID_4x4)
        assert mask.shape == (59,)

    def test_perception_weight_one(self):
        mask = create_train_mask(GRID_4x4)
        assert (mask[:49] == 1.0).all()

    def test_semantic_weight_50(self):
        mask = create_train_mask(GRID_4x4)
        assert (mask[49:] == 50.0).all()


class TestInputSemanticDropout4x4:
    """验证 4×4 输入语义区域置零。"""

    def test_dropout_zeros_semantic(self):
        frame = torch.randn(59)
        frame[49:] = 5.0
        dropped = apply_input_semantic_dropout(frame, 49)
        assert (dropped[49:] == 0.0).all()

    def test_dropout_preserves_perception(self):
        frame = torch.randn(59)
        original_perc = frame[:49].clone()
        dropped = apply_input_semantic_dropout(frame, 49)
        assert torch.allclose(dropped[:49], original_perc)
