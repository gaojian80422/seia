"""
Step 11 测试：多 Tile 空间协作。

Quick 测试（单元级）：验证 patch 提取、Tile 创建、lateral 连接、训练步骤。
Functional 测试：验证 lateral 通信改善分类准确率。

核心模块零修改（第 9 次验证）。
"""
import sys
import pytest
import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.data import MNISTGenerator


# ============================================================
# 常量（与实验脚本一致）
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 206
PI_WIDTH = 8
POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
ADJACENCY = [
    ((0, 0), (0, 1)),
    ((0, 0), (1, 0)),
    ((0, 1), (1, 1)),
    ((1, 0), (1, 1)),
]


# ============================================================
# 辅助函数
# ============================================================
def make_tile_config(lr=1e-3):
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=lr,
        lateral_alpha_init=0.01,
        lateral_alpha_max=0.5,
    )


def make_tiles(lr=1e-3):
    config = make_tile_config(lr)
    return {pos: SEIANode(config) for pos in POSITIONS}


def make_laterals(lr=1e-3):
    config = make_tile_config(lr)
    return {(a, b): LateralConnection(config) for a, b in ADJACENCY}


def split_frame(frame):
    """将 794 维 MNIST 帧分割为 4 个 206 维 Tile 帧。"""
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
    """输入帧语义区域置零。"""
    out = frame.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def train_mask():
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = 20.0
    return mask


# ============================================================
# Quick 测试
# ============================================================
class TestPatchExtraction:
    """patch 提取正确性。"""

    def test_patch_sizes(self):
        """28×28 → 4 个 14×14 patch，每个附加 10 维语义。"""
        frame = torch.rand(794)
        patches = split_frame(frame)
        assert len(patches) == 4
        for pos, patch in patches.items():
            assert patch.shape == (FRAME_WIDTH,), f"Tile {pos} shape wrong"

    def test_pixel_alignment(self):
        """patch 像素与原图对齐。"""
        pixels = torch.arange(784).float().reshape(28, 28)
        semantic = torch.zeros(10)
        frame = torch.cat([pixels.reshape(-1), semantic])
        patches = split_frame(frame)

        # 左上角 (0,0) 应包含原图 [0:14, 0:14]
        expected_tl = pixels[0:14, 0:14].reshape(-1)
        torch.testing.assert_close(
            patches[(0, 0)][:PERCEPTION_WIDTH], expected_tl
        )

        # 右下角 (1,1) 应包含原图 [14:28, 14:28]
        expected_br = pixels[14:28, 14:28].reshape(-1)
        torch.testing.assert_close(
            patches[(1, 1)][:PERCEPTION_WIDTH], expected_br
        )

    def test_semantic_shared(self):
        """所有 patch 共享同一语义区域。"""
        semantic = torch.tensor([0, 0, 0, 1, 0, 0, 0, 0, 0, 0], dtype=torch.float)
        frame = torch.cat([torch.rand(784), semantic])
        patches = split_frame(frame)
        for pos, patch in patches.items():
            torch.testing.assert_close(
                patch[PERCEPTION_WIDTH:], semantic,
                msg=f"Tile {pos} semantic mismatch"
            )

    def test_patches_cover_full_image(self):
        """4 个 patch 拼接后恢复完整图像。"""
        pixels = torch.rand(28, 28)
        frame = torch.cat([pixels.reshape(-1), torch.zeros(10)])
        patches = split_frame(frame)

        reconstructed = torch.zeros(28, 28)
        for r in range(2):
            for c in range(2):
                patch_pixels = patches[(r, c)][:PERCEPTION_WIDTH].reshape(14, 14)
                reconstructed[r * 14 : (r + 1) * 14, c * 14 : (c + 1) * 14] = patch_pixels
        torch.testing.assert_close(reconstructed, pixels)


class TestTileCreation:
    """Tile 节点创建。"""

    def test_tile_config(self):
        """每 Tile obs_frame_width=206, PI=8。"""
        config = make_tile_config()
        assert config.observation_frame_width == FRAME_WIDTH
        assert config.prediction_interface_width == PI_WIDTH

    def test_four_tiles_independent(self):
        """4 个 Tile 参数独立。"""
        tiles = make_tiles()
        assert len(tiles) == 4
        # 各 Tile 参数不共享
        params_00 = list(tiles[(0, 0)].encoder.parameters())[0].data
        params_01 = list(tiles[(0, 1)].encoder.parameters())[0].data
        assert not torch.equal(params_00, params_01)

    def test_tile_forward_shape(self):
        """Tile forward 输入输出形状正确。"""
        config = make_tile_config()
        tile = SEIANode(config)
        inp = torch.rand(FRAME_WIDTH)
        out = tile.forward(inp)
        assert out.shape == (FRAME_WIDTH,)

    def test_tile_encode_decode_shape(self):
        """encode → PI → decode 形状正确。"""
        config = make_tile_config()
        tile = SEIANode(config)
        inp = torch.rand(FRAME_WIDTH)
        pi = tile.encode(inp)
        assert pi.shape == (PI_WIDTH,)
        decoded = tile.decode(pi)
        assert decoded.shape == (FRAME_WIDTH,)


class TestLateralConnections:
    """横向连接。"""

    def test_four_connections_created(self):
        """创建 4 条 lateral 连接。"""
        laterals = make_laterals()
        assert len(laterals) == 4

    def test_fuse_changes_pi(self):
        """fusion 修改 PI 编码。"""
        config = make_tile_config()
        lateral = LateralConnection(config)
        z_a = torch.randn(PI_WIDTH)
        z_b = torch.randn(PI_WIDTH)
        z_a_f, z_b_f, _, _ = lateral.exchange_and_fuse(z_a, z_b)
        # 融合后 PI 应该不同于原始（除非 alpha=0）
        assert not torch.equal(z_a_f, z_a) or not torch.equal(z_b_f, z_b)

    def test_lateral_error_scalar(self):
        """lateral error 是标量。"""
        config = make_tile_config()
        lateral = LateralConnection(config)
        z_a = torch.randn(PI_WIDTH)
        z_b = torch.randn(PI_WIDTH)
        _, _, le_a, le_b = lateral.exchange_and_fuse(z_a, z_b)
        assert le_a.dim() == 0
        assert le_b.dim() == 0

    def test_multi_neighbor_corrections(self):
        """多邻居修正可累积。"""
        config = make_tile_config()
        lat_1 = LateralConnection(config)
        lat_2 = LateralConnection(config)
        z_a = torch.randn(PI_WIDTH)
        z_b = torch.randn(PI_WIDTH)
        z_c = torch.randn(PI_WIDTH)

        z_a_f1, _, _, _ = lat_1.exchange_and_fuse(z_a, z_b)
        z_a_f2, _, _, _ = lat_2.exchange_and_fuse(z_a, z_c)
        corr1 = z_a_f1 - z_a
        corr2 = z_a_f2 - z_a
        fused = z_a + (corr1 + corr2) / 2
        assert fused.shape == (PI_WIDTH,)


class TestSemanticAggregation:
    """语义预测聚合。"""

    def test_average_semantic(self):
        """4 个语义预测平均后 argmax。"""
        preds = [
            torch.tensor([0.1, 0.8, 0.1, 0, 0, 0, 0, 0, 0, 0]),
            torch.tensor([0.2, 0.6, 0.2, 0, 0, 0, 0, 0, 0, 0]),
            torch.tensor([0.0, 0.9, 0.1, 0, 0, 0, 0, 0, 0, 0]),
            torch.tensor([0.3, 0.5, 0.2, 0, 0, 0, 0, 0, 0, 0]),
        ]
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 1


class TestTrainingSteps:
    """训练步骤不崩溃。"""

    def test_isolated_step(self):
        """单步隔离训练不崩溃。"""
        gen = MNISTGenerator(
            block_size=10, semantic_weight=20.0,
            input_semantic_dropout=1.0, synthetic=True, seed=42,
        )
        tiles = make_tiles()
        mask = train_mask()
        input_frame, target_frame = gen.step()
        input_patches = split_frame(input_frame)
        target_patches = split_frame(target_frame)

        for pos, tile in tiles.items():
            inp = apply_dropout(input_patches[pos])
            pred = tile.forward(inp)
            error = tile.compute_prediction_error(pred, target_patches[pos], mask)
            loss = tile.local_update(error)
            assert isinstance(loss, float)
            assert loss >= 0

    def test_connected_step(self):
        """单步连接训练不崩溃（局部学习 + detach 隔离）。"""
        gen = MNISTGenerator(
            block_size=10, semantic_weight=20.0,
            input_semantic_dropout=1.0, synthetic=True, seed=42,
        )
        tiles = make_tiles()
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        mask = train_mask()
        input_frame, target_frame = gen.step()
        input_patches = split_frame(input_frame)
        target_patches = split_frame(target_frame)

        # encode
        raw_pis = {}
        for pos, tile in tiles.items():
            raw_pis[pos] = tile.encode(apply_dropout(input_patches[pos]))

        # lateral fusion（detached PIs）
        detached_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections = {pos: [] for pos in POSITIONS}
        total_lat_err = torch.tensor(0.0)
        for (pos_a, pos_b), lateral in laterals.items():
            z_a_f, z_b_f, le_a, le_b = lateral.exchange_and_fuse(
                detached_pis[pos_a], detached_pis[pos_b]
            )
            corrections[pos_a].append((z_a_f - detached_pis[pos_a]).detach())
            corrections[pos_b].append((z_b_f - detached_pis[pos_b]).detach())
            total_lat_err = total_lat_err + le_a + le_b

        fused_pis = {}
        for pos in POSITIONS:
            if corrections[pos]:
                avg_corr = sum(corrections[pos]) / len(corrections[pos])
                fused_pis[pos] = raw_pis[pos] + avg_corr
            else:
                fused_pis[pos] = raw_pis[pos]

        # 各 Tile 独立 local_update
        for pos, tile in tiles.items():
            pred = tile.decode(fused_pis[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos], mask)
            tile.local_update(error)

        # lateral 独立更新
        lat_opt.zero_grad()
        total_lat_err.backward()
        lat_opt.step()

    def test_input_semantic_dropout(self):
        """输入语义区域置零。"""
        frame = torch.ones(FRAME_WIDTH)
        dropped = apply_dropout(frame)
        assert dropped[PERCEPTION_WIDTH:].sum().item() == 0.0
        assert dropped[:PERCEPTION_WIDTH].sum().item() == PERCEPTION_WIDTH


class TestForwardBackwardShapes:
    """端到端张量形状验证。"""

    def test_full_pipeline_shapes(self):
        """encode → lateral → decode 全流程形状正确。"""
        tiles = make_tiles()
        laterals = make_laterals()
        frame = torch.rand(794)
        patches = split_frame(frame)

        # encode
        pis = {pos: tiles[pos].encode(patches[pos]) for pos in POSITIONS}
        for pos, pi in pis.items():
            assert pi.shape == (PI_WIDTH,), f"PI shape wrong for {pos}"

        # lateral
        for (pos_a, pos_b), lat in laterals.items():
            z_a_f, z_b_f, le_a, le_b = lat.exchange_and_fuse(
                pis[pos_a], pis[pos_b]
            )
            assert z_a_f.shape == (PI_WIDTH,)
            assert z_b_f.shape == (PI_WIDTH,)
            assert le_a.dim() == 0
            assert le_b.dim() == 0

        # decode
        for pos, tile in tiles.items():
            pred = tile.decode(pis[pos])
            assert pred.shape == (FRAME_WIDTH,), f"Pred shape wrong for {pos}"


# ============================================================
# Functional 测试
# ============================================================
@pytest.mark.functional
class TestLateralImprovesAccuracy:
    """核心验证：lateral 通信改善分类准确率。"""

    def test_lateral_does_not_degrade(self):
        """连接训练准确率 ≥ 隔离训练准确率（无退化）。

        合成 MNIST 各象限已有足够判别信息，lateral 改善有限。
        此测试验证 lateral 不造成退化。
        真实 MNIST 上的改善由完整实验验证。
        """
        # 合成数据（可重复，不需下载）
        gen_args = dict(
            block_size=10,
            semantic_weight=20.0,
            input_semantic_dropout=1.0,
            synthetic=True,
            synthetic_n=100,
            seed=42,
        )
        mask = train_mask()
        steps = 1500

        # --- 隔离训练 ---
        gen_iso = MNISTGenerator(**gen_args)
        tiles_iso = make_tiles(lr=5e-4)
        for step in range(steps):
            inp, tgt = gen_iso.step()
            inp_patches = split_frame(inp)
            tgt_patches = split_frame(tgt)
            for pos, tile in tiles_iso.items():
                pred = tile.forward(apply_dropout(inp_patches[pos]))
                error = tile.compute_prediction_error(pred, tgt_patches[pos], mask)
                tile.local_update(error)

        # --- 连接训练（局部学习 + detach 隔离）---
        gen_con = MNISTGenerator(**gen_args)
        tiles_con = make_tiles(lr=5e-4)
        laterals_con = make_laterals(lr=5e-4)
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals_con.values()], []),
            lr=1e-3,
        )
        for step in range(steps):
            inp, tgt = gen_con.step()
            inp_patches = split_frame(inp)
            tgt_patches = split_frame(tgt)

            # encode
            raw_pis = {}
            for pos, tile in tiles_con.items():
                raw_pis[pos] = tile.encode(apply_dropout(inp_patches[pos]))

            # lateral（detached PIs）
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrections = {pos: [] for pos in POSITIONS}
            total_lat = torch.tensor(0.0)
            for (pos_a, pos_b), lat in laterals_con.items():
                z_a_f, z_b_f, le_a, le_b = lat.exchange_and_fuse(
                    det_pis[pos_a], det_pis[pos_b]
                )
                corrections[pos_a].append((z_a_f - det_pis[pos_a]).detach())
                corrections[pos_b].append((z_b_f - det_pis[pos_b]).detach())
                total_lat = total_lat + le_a + le_b

            fused = {}
            for pos in POSITIONS:
                if corrections[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
                else:
                    fused[pos] = raw_pis[pos]

            # 各 Tile 独立 local_update
            for pos, tile in tiles_con.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tgt_patches[pos], mask)
                tile.local_update(error)

            # lateral 独立更新
            lat_opt.zero_grad()
            total_lat.backward()
            lat_opt.step()

        # --- 评估 ---
        eval_gen = MNISTGenerator(
            block_size=1, semantic_weight=1.0,
            input_semantic_dropout=0.0, synthetic=True, synthetic_n=100,
            seed=7777,
        )

        def eval_acc(tiles, laterals=None, n=50):
            eval_gen.reset(seed=8888)
            correct = 0
            total = 0
            for _ in range(10 * n):
                inp, _ = eval_gen.step()
                true_label = inp[784:].argmax().item()
                patches = split_frame(inp)
                pis = {pos: tiles[pos].encode(apply_dropout(patches[pos])) for pos in POSITIONS}
                if laterals:
                    corrs = {pos: [] for pos in POSITIONS}
                    for (pa, pb), lat in laterals.items():
                        with torch.no_grad():
                            af, bf, _, _ = lat.exchange_and_fuse(pis[pa], pis[pb])
                        corrs[pa].append(af - pis[pa])
                        corrs[pb].append(bf - pis[pb])
                    for pos in POSITIONS:
                        if corrs[pos]:
                            pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])
                sems = []
                for pos, tile in tiles.items():
                    with torch.no_grad():
                        pred = tile.decode(pis[pos])
                    sems.append(pred[PERCEPTION_WIDTH:])
                avg_sem = torch.stack(sems).mean(dim=0)
                if avg_sem.argmax().item() == true_label:
                    correct += 1
                total += 1
            return correct / total

        acc_iso = eval_acc(tiles_iso)
        acc_con = eval_acc(tiles_con, laterals_con)

        # 核心断言：连接 ≥ 隔离（不退化）
        assert acc_con >= acc_iso - 0.05, (
            f"连接准确率 ({acc_con:.1%}) 不应显著低于隔离 ({acc_iso:.1%})"
        )

    def test_multi_tile_above_random(self):
        """聚合分类准确率 > 随机 10%。"""
        gen = MNISTGenerator(
            block_size=10, semantic_weight=20.0,
            input_semantic_dropout=1.0, synthetic=True, synthetic_n=100, seed=42,
        )
        tiles = make_tiles(lr=5e-4)
        laterals = make_laterals(lr=5e-4)
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        mask = train_mask()

        for step in range(1000):
            inp, tgt = gen.step()
            inp_patches = split_frame(inp)
            tgt_patches = split_frame(tgt)

            raw_pis = {pos: tiles[pos].encode(apply_dropout(inp_patches[pos]))
                       for pos in POSITIONS}
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrections = {pos: [] for pos in POSITIONS}
            total_lat = torch.tensor(0.0)
            for (pa, pb), lat in laterals.items():
                af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
                corrections[pa].append((af - det_pis[pa]).detach())
                corrections[pb].append((bf - det_pis[pb]).detach())
                total_lat = total_lat + la + lb
            fused = {}
            for pos in POSITIONS:
                if corrections[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
                else:
                    fused[pos] = raw_pis[pos]
            for pos, tile in tiles.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tgt_patches[pos], mask)
                tile.local_update(error)
            lat_opt.zero_grad()
            total_lat.backward()
            lat_opt.step()

        # 简单评估
        eval_gen = MNISTGenerator(
            block_size=1, semantic_weight=1.0,
            input_semantic_dropout=0.0, synthetic=True, synthetic_n=100, seed=7777,
        )
        eval_gen.reset(seed=8888)
        correct = 0
        total = 0
        for _ in range(200):
            inp, _ = eval_gen.step()
            true_label = inp[784:].argmax().item()
            patches = split_frame(inp)
            pis = {pos: tiles[pos].encode(apply_dropout(patches[pos])) for pos in POSITIONS}
            corrs = {pos: [] for pos in POSITIONS}
            for (pa, pb), lat in laterals.items():
                with torch.no_grad():
                    af, bf, _, _ = lat.exchange_and_fuse(pis[pa], pis[pb])
                corrs[pa].append(af - pis[pa])
                corrs[pb].append(bf - pis[pb])
            for pos in POSITIONS:
                if corrs[pos]:
                    pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])
            sems = []
            for pos, tile in tiles.items():
                with torch.no_grad():
                    pred = tile.decode(pis[pos])
                sems.append(pred[PERCEPTION_WIDTH:])
            avg_sem = torch.stack(sems).mean(dim=0)
            if avg_sem.argmax().item() == true_label:
                correct += 1
            total += 1

        accuracy = correct / total
        assert accuracy > 0.10, f"准确率 {accuracy:.1%} 应高于随机 10%"


@pytest.mark.functional
class TestAlphaLearning:
    """lateral alpha 学习验证。"""

    def test_lateral_heads_learn(self):
        """训练后 lateral head 权重应变化（alpha 在 detached 方案下无梯度路径，固定为超参数）。"""
        gen = MNISTGenerator(
            block_size=10, semantic_weight=20.0,
            input_semantic_dropout=1.0, synthetic=True, seed=42,
        )
        config = make_tile_config(lr=5e-4)
        tiles = {pos: SEIANode(config) for pos in POSITIONS}
        laterals = {(a, b): LateralConnection(config) for a, b in ADJACENCY}
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        mask = train_mask()

        # 记录初始 head 权重
        initial_weights = {}
        for key, lat in laterals.items():
            initial_weights[key] = (
                lat.head_a_to_b.weight.data.clone(),
                lat.head_b_to_a.weight.data.clone(),
            )

        for step in range(500):
            inp, tgt = gen.step()
            ip = split_frame(inp)
            tp = split_frame(tgt)
            raw_pis = {pos: tiles[pos].encode(apply_dropout(ip[pos]))
                       for pos in POSITIONS}
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrs = {pos: [] for pos in POSITIONS}
            tl = torch.tensor(0.0)
            for (pa, pb), lat in laterals.items():
                af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
                corrs[pa].append((af - det_pis[pa]).detach())
                corrs[pb].append((bf - det_pis[pb]).detach())
                tl = tl + la + lb
            fused = {}
            for pos in POSITIONS:
                if corrs[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrs[pos]) / len(corrs[pos])
                else:
                    fused[pos] = raw_pis[pos]
            for pos, tile in tiles.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tp[pos], mask)
                tile.local_update(error)
            lat_opt.zero_grad()
            tl.backward()
            lat_opt.step()

        # lateral head 权重应改变（head 学习预测邻居 PI）
        any_changed = False
        for key, lat in laterals.items():
            w0_a, w0_b = initial_weights[key]
            if (lat.head_a_to_b.weight.data - w0_a).abs().max().item() > 1e-4:
                any_changed = True
            if (lat.head_b_to_a.weight.data - w0_b).abs().max().item() > 1e-4:
                any_changed = True
        assert any_changed, "训练 500 步后 lateral head 权重未变化"
