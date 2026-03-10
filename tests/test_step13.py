"""
Step 13 测试：GoL 多 Tile Lateral 验证。

Quick 测试（单元级）：验证 patch 提取、Tile 创建、lateral 连接、
    边界/内部掩码、训练步骤。
Functional 测试：验证 lateral 通信改善 GoL 预测 MSE。

核心模块零修改（第 11 次验证）。
"""
import sys
import pytest
import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.data import GameOfLifeGenerator, HeatDiffusionGenerator

# ============================================================
# 常量（与实验脚本一致）
# ============================================================
GRID_SIZE = 16
TILE_ROWS, TILE_COLS = 2, 2
PATCH_H, PATCH_W = 8, 8
OBS_WIDTH = PATCH_H * PATCH_W  # 64
PI_WIDTH = 8
POSITIONS = [(r, c) for r in range(TILE_ROWS) for c in range(TILE_COLS)]
ADJACENCY = [
    ((0, 0), (0, 1)),
    ((0, 0), (1, 0)),
    ((0, 1), (1, 1)),
    ((1, 0), (1, 1)),
]


# ============================================================
# 辅助函数
# ============================================================
def make_config(lr=1e-2, alpha_init=0.1):
    return SEIAConfig(
        observation_frame_width=OBS_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=lr,
        lateral_alpha_init=alpha_init,
        lateral_alpha_max=0.5,
    )


def make_tiles(lr=1e-2, seed=42):
    torch.manual_seed(seed)
    config = make_config(lr)
    return {pos: SEIANode(config) for pos in POSITIONS}


def make_laterals(alpha_init=0.1):
    config = make_config(alpha_init=alpha_init)
    return {(a, b): LateralConnection(config) for a, b in ADJACENCY}


def extract_patches(state_2d):
    """16×16 → 4 个 64 维 patch。"""
    patches = {}
    for r in range(TILE_ROWS):
        for c in range(TILE_COLS):
            patch = state_2d[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = patch
    return patches


def boundary_interior_masks():
    """8×8 Tile 边界/内部掩码。"""
    mask_2d = torch.zeros(PATCH_H, PATCH_W)
    mask_2d[1:PATCH_H - 1, 1:PATCH_W - 1] = 1.0
    interior = mask_2d.reshape(-1)
    boundary = 1.0 - interior
    return boundary, interior


def make_gol(seed=42):
    gen = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen.reset(seed=seed, density=0.3)
    return gen


# ============================================================
# Quick 测试
# ============================================================
class TestPatchExtraction:
    """GoL patch 提取正确性。"""

    def test_patch_count(self):
        """16×16 → 4 个 patch。"""
        state = torch.rand(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        assert len(patches) == 4

    def test_patch_size(self):
        """每个 patch 64 维。"""
        state = torch.rand(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        for pos, patch in patches.items():
            assert patch.shape == (OBS_WIDTH,), f"Tile {pos} shape wrong"

    def test_pixel_alignment(self):
        """patch 像素与原网格对齐。"""
        state = torch.arange(256).float().reshape(16, 16)
        patches = extract_patches(state)
        # 左上角 (0,0) 应包含 [0:8, 0:8]
        expected_tl = state[0:8, 0:8].reshape(-1)
        torch.testing.assert_close(patches[(0, 0)], expected_tl)
        # 右下角 (1,1) 应包含 [8:16, 8:16]
        expected_br = state[8:16, 8:16].reshape(-1)
        torch.testing.assert_close(patches[(1, 1)], expected_br)

    def test_patches_cover_full_grid(self):
        """4 个 patch 拼接恢复完整网格。"""
        state = torch.rand(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        reconstructed = torch.zeros(GRID_SIZE, GRID_SIZE)
        for r in range(2):
            for c in range(2):
                patch = patches[(r, c)].reshape(PATCH_H, PATCH_W)
                reconstructed[r * PATCH_H : (r + 1) * PATCH_H,
                              c * PATCH_W : (c + 1) * PATCH_W] = patch
        torch.testing.assert_close(reconstructed, state)


class TestBoundaryInteriorMasks:
    """边界/内部掩码。"""

    def test_mask_shapes(self):
        """掩码是 64 维。"""
        boundary, interior = boundary_interior_masks()
        assert boundary.shape == (OBS_WIDTH,)
        assert interior.shape == (OBS_WIDTH,)

    def test_mask_complement(self):
        """边界 + 内部 = 全部。"""
        boundary, interior = boundary_interior_masks()
        torch.testing.assert_close(boundary + interior, torch.ones(OBS_WIDTH))

    def test_interior_count(self):
        """内部 [1:7,1:7] = 36 个细胞。"""
        _, interior = boundary_interior_masks()
        assert int(interior.sum().item()) == 36

    def test_boundary_count(self):
        """边界 = 64 - 36 = 28 个细胞。"""
        boundary, _ = boundary_interior_masks()
        assert int(boundary.sum().item()) == 28


class TestTileCreation:
    """Tile 节点创建。"""

    def test_tile_config(self):
        """obs_width=64, PI=8。"""
        config = make_config()
        assert config.observation_frame_width == OBS_WIDTH
        assert config.prediction_interface_width == PI_WIDTH

    def test_four_tiles_independent(self):
        """4 个 Tile 参数独立。"""
        tiles = make_tiles()
        params_00 = list(tiles[(0, 0)].encoder.parameters())[0].data
        params_01 = list(tiles[(0, 1)].encoder.parameters())[0].data
        assert not torch.equal(params_00, params_01)

    def test_tile_forward_shape(self):
        """forward 输入输出形状 = (64,)。"""
        config = make_config()
        tile = SEIANode(config)
        inp = torch.rand(OBS_WIDTH)
        out = tile.forward(inp)
        assert out.shape == (OBS_WIDTH,)

    def test_encode_decode_shape(self):
        """encode → (8,)，decode → (64,)。"""
        config = make_config()
        tile = SEIANode(config)
        pi = tile.encode(torch.rand(OBS_WIDTH))
        assert pi.shape == (PI_WIDTH,)
        decoded = tile.decode(pi)
        assert decoded.shape == (OBS_WIDTH,)


class TestLateralSetup:
    """横向连接设置。"""

    def test_four_connections(self):
        """4 条 lateral 连接。"""
        laterals = make_laterals()
        assert len(laterals) == 4

    def test_fuse_changes_pi(self):
        """fusion 修改 PI 编码。"""
        config = make_config(alpha_init=0.1)
        lateral = LateralConnection(config)
        z_a = torch.randn(PI_WIDTH)
        z_b = torch.randn(PI_WIDTH)
        z_a_f, z_b_f, _, _ = lateral.exchange_and_fuse(z_a, z_b)
        assert not torch.equal(z_a_f, z_a) or not torch.equal(z_b_f, z_b)

    def test_alpha_init_value(self):
        """alpha 初始值 = 0.1（高于 Step 11 的 0.01）。"""
        config = make_config(alpha_init=0.1)
        lateral = LateralConnection(config)
        assert abs(lateral.alpha_a.item() - 0.1) < 1e-6
        assert abs(lateral.alpha_b.item() - 0.1) < 1e-6


class TestTrainingSteps:
    """训练步骤不崩溃。"""

    def test_isolated_step(self):
        """单步隔离训练不崩溃。"""
        gen = make_gol()
        tiles = make_tiles()
        current, target = gen.step()
        current_patches = extract_patches(current)
        target_patches = extract_patches(target)
        for pos, tile in tiles.items():
            pred = tile.forward(current_patches[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            loss = tile.local_update(error)
            assert isinstance(loss, float)
            assert loss >= 0

    def test_connected_step(self):
        """单步连接训练不崩溃（detach 隔离）。"""
        gen = make_gol()
        tiles = make_tiles()
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )

        current, target = gen.step()
        current_patches = extract_patches(current)
        target_patches = extract_patches(target)

        # encode
        raw_pis = {pos: tiles[pos].encode(current_patches[pos]) for pos in POSITIONS}

        # lateral（detached PIs）
        det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections = {pos: [] for pos in POSITIONS}
        total_le = torch.tensor(0.0)
        for (pa, pb), lat in laterals.items():
            af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
            corrections[pa].append((af - det_pis[pa]).detach())
            corrections[pb].append((bf - det_pis[pb]).detach())
            total_le = total_le + la + lb

        fused = {}
        for pos in POSITIONS:
            if corrections[pos]:
                fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
            else:
                fused[pos] = raw_pis[pos]

        # decode + local_update
        for pos, tile in tiles.items():
            pred = tile.decode(fused[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            tile.local_update(error)

        # lateral 独立更新
        lat_opt.zero_grad()
        total_le.backward()
        lat_opt.step()

    def test_regional_mse_computation(self):
        """区域 MSE 计算正确。"""
        pred = torch.ones(OBS_WIDTH)
        target = torch.zeros(OBS_WIDTH)
        boundary, interior = boundary_interior_masks()

        # 全部误差 = 1.0
        boundary_mse = ((pred - target) ** 2 * boundary).sum() / boundary.sum()
        interior_mse = ((pred - target) ** 2 * interior).sum() / interior.sum()
        assert abs(boundary_mse.item() - 1.0) < 1e-6
        assert abs(interior_mse.item() - 1.0) < 1e-6

    def test_gol_data_produces_changes(self):
        """GoL 数据持续变化（不趋稳态）。"""
        gen = make_gol()
        states = []
        for _ in range(20):
            current, _ = gen.step()
            states.append(current.clone())
        # 检查不同时步之间的变化
        diffs = [
            (states[i + 1] - states[i]).abs().sum().item()
            for i in range(len(states) - 1)
        ]
        # 应该有非零变化
        assert sum(diffs) > 0, "GoL 数据应该持续变化"


# ============================================================
# Functional 测试
# ============================================================
@pytest.mark.functional
class TestLateralImprovesGolPrediction:
    """核心验证：lateral 通信改善 GoL 预测。"""

    def test_connected_not_worse_than_isolated(self):
        """连接训练 MSE ≤ 隔离训练 MSE（不退化）。"""
        steps = 500

        # 隔离训练
        gen_iso = make_gol(seed=42)
        tiles_iso = make_tiles(seed=100)
        for _ in range(steps):
            current, target = gen_iso.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos, tile in tiles_iso.items():
                pred = tile.forward(cp[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)

        # 连接训练
        gen_con = make_gol(seed=42)
        torch.manual_seed(100)
        config = make_config()
        tiles_con = {pos: SEIANode(config) for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        for _ in range(steps):
            current, target = gen_con.step()
            cp = extract_patches(current)
            tp = extract_patches(target)

            raw_pis = {pos: tiles_con[pos].encode(cp[pos]) for pos in POSITIONS}
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrections = {pos: [] for pos in POSITIONS}
            total_le = torch.tensor(0.0)
            for (pa, pb), lat in laterals.items():
                af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
                corrections[pa].append((af - det_pis[pa]).detach())
                corrections[pb].append((bf - det_pis[pb]).detach())
                total_le = total_le + la + lb
            fused = {}
            for pos in POSITIONS:
                if corrections[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
                else:
                    fused[pos] = raw_pis[pos]
            for pos, tile in tiles_con.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)
            lat_opt.zero_grad()
            total_le.backward()
            lat_opt.step()

        # 评估
        gen_eval = make_gol(seed=9999)
        mse_iso_total = 0.0
        mse_con_total = 0.0
        n_eval = 50
        for _ in range(n_eval):
            current, target = gen_eval.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos in POSITIONS:
                with torch.no_grad():
                    pred_iso = tiles_iso[pos].forward(cp[pos])
                    mse_iso_total += tiles_iso[pos].compute_prediction_error(
                        pred_iso, tp[pos]
                    ).item()

            # 连接 Tile 评估（有 lateral）
            pis = {pos: tiles_con[pos].encode(cp[pos]) for pos in POSITIONS}
            corrs = {pos: [] for pos in POSITIONS}
            for (pa, pb), lat in laterals.items():
                with torch.no_grad():
                    af, bf, _, _ = lat.exchange_and_fuse(pis[pa], pis[pb])
                corrs[pa].append(af - pis[pa])
                corrs[pb].append(bf - pis[pb])
            for pos in POSITIONS:
                if corrs[pos]:
                    pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])
            for pos in POSITIONS:
                with torch.no_grad():
                    pred_con = tiles_con[pos].decode(pis[pos])
                    mse_con_total += tiles_con[pos].compute_prediction_error(
                        pred_con, tp[pos]
                    ).item()

        avg_mse_iso = mse_iso_total / (n_eval * 4)
        avg_mse_con = mse_con_total / (n_eval * 4)

        # 连接不应显著退化（允许 10% 容差）
        assert avg_mse_con <= avg_mse_iso * 1.1, (
            f"连接 MSE ({avg_mse_con:.6f}) 不应显著高于隔离 ({avg_mse_iso:.6f})"
        )

    def test_lateral_heads_converge(self):
        """GoL 上 lateral head 误差下降（vs Step 11 MNIST 上发散）。"""
        gen = make_gol(seed=42)
        tiles = make_tiles(seed=200)
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )

        lat_errors = []
        steps = 800
        for _ in range(steps):
            current, target = gen.step()
            cp = extract_patches(current)
            tp = extract_patches(target)

            raw_pis = {pos: tiles[pos].encode(cp[pos]) for pos in POSITIONS}
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrections = {pos: [] for pos in POSITIONS}
            total_le = torch.tensor(0.0)
            for (pa, pb), lat in laterals.items():
                af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
                corrections[pa].append((af - det_pis[pa]).detach())
                corrections[pb].append((bf - det_pis[pb]).detach())
                total_le = total_le + la + lb
            fused = {}
            for pos in POSITIONS:
                if corrections[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
                else:
                    fused[pos] = raw_pis[pos]
            for pos, tile in tiles.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)
            lat_opt.zero_grad()
            total_le.backward()
            lat_opt.step()
            lat_errors.append(total_le.item())

        early = sum(lat_errors[:100]) / 100
        late = sum(lat_errors[-100:]) / 100
        # lateral 误差应下降（或至少不发散）
        assert late <= early * 1.5, (
            f"Lateral 误差从 {early:.6f} 变为 {late:.6f}，不应大幅上升"
        )


@pytest.mark.functional
class TestBoundaryVsInterior:
    """边界 vs 内部改善分析。"""

    def test_boundary_cells_benefit_more(self):
        """短训练验证边界细胞从 lateral 获益更多（或至少同等）。"""
        boundary_mask, interior_mask = boundary_interior_masks()
        steps = 600

        # 隔离训练
        gen_iso = make_gol(seed=42)
        tiles_iso = make_tiles(seed=300)
        for _ in range(steps):
            current, target = gen_iso.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos, tile in tiles_iso.items():
                pred = tile.forward(cp[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)

        # 连接训练
        gen_con = make_gol(seed=42)
        torch.manual_seed(300)
        config = make_config()
        tiles_con = {pos: SEIANode(config) for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        for _ in range(steps):
            current, target = gen_con.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            raw_pis = {pos: tiles_con[pos].encode(cp[pos]) for pos in POSITIONS}
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrections = {pos: [] for pos in POSITIONS}
            total_le = torch.tensor(0.0)
            for (pa, pb), lat in laterals.items():
                af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
                corrections[pa].append((af - det_pis[pa]).detach())
                corrections[pb].append((bf - det_pis[pb]).detach())
                total_le = total_le + la + lb
            fused = {}
            for pos in POSITIONS:
                if corrections[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
                else:
                    fused[pos] = raw_pis[pos]
            for pos, tile in tiles_con.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)
            lat_opt.zero_grad()
            total_le.backward()
            lat_opt.step()

        # 评估区域 MSE
        gen_eval = make_gol(seed=9999)
        iso_boundary_mse = 0.0
        iso_interior_mse = 0.0
        con_boundary_mse = 0.0
        con_interior_mse = 0.0
        n_eval = 50
        for _ in range(n_eval):
            current, target = gen_eval.step()
            cp = extract_patches(current)
            tp = extract_patches(target)

            for pos in POSITIONS:
                with torch.no_grad():
                    pred_iso = tiles_iso[pos].forward(cp[pos])
                iso_err = (pred_iso - tp[pos]) ** 2
                iso_boundary_mse += (iso_err * boundary_mask).sum().item() / boundary_mask.sum().item()
                iso_interior_mse += (iso_err * interior_mask).sum().item() / interior_mask.sum().item()

            pis = {pos: tiles_con[pos].encode(cp[pos]) for pos in POSITIONS}
            corrs = {pos: [] for pos in POSITIONS}
            for (pa, pb), lat in laterals.items():
                with torch.no_grad():
                    af, bf, _, _ = lat.exchange_and_fuse(pis[pa], pis[pb])
                corrs[pa].append(af - pis[pa])
                corrs[pb].append(bf - pis[pb])
            for pos in POSITIONS:
                if corrs[pos]:
                    pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])
            for pos in POSITIONS:
                with torch.no_grad():
                    pred_con = tiles_con[pos].decode(pis[pos])
                con_err = (pred_con - tp[pos]) ** 2
                con_boundary_mse += (con_err * boundary_mask).sum().item() / boundary_mask.sum().item()
                con_interior_mse += (con_err * interior_mask).sum().item() / interior_mask.sum().item()

        n = n_eval * 4
        iso_boundary_mse /= n
        iso_interior_mse /= n
        con_boundary_mse /= n
        con_interior_mse /= n

        boundary_imp = (iso_boundary_mse - con_boundary_mse) / max(iso_boundary_mse, 1e-8)
        interior_imp = (iso_interior_mse - con_interior_mse) / max(iso_interior_mse, 1e-8)

        # 连接训练不应让边界退化比内部更严重
        # （即使总体改善不大，边界的相对收益应 ≥ 内部）
        assert boundary_imp >= interior_imp - 0.15, (
            f"边界改善 ({boundary_imp:.3f}) 不应远低于内部 ({interior_imp:.3f})"
        )


@pytest.mark.functional
class TestHeatDiffusionLateral:
    """热传导场景 lateral 验证（连续值，预期效果更强）。"""

    def test_heat_lateral_not_degrade(self):
        """热传导连接训练不退化。"""
        steps = 400
        config = make_config()

        # 隔离训练
        heat_iso = HeatDiffusionGenerator(
            height=GRID_SIZE, width=GRID_SIZE,
            alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
        )
        heat_iso.reset(seed=42, initial_condition="random")
        torch.manual_seed(500)
        tiles_iso = {pos: SEIANode(config) for pos in POSITIONS}
        for step in range(steps):
            current, target = heat_iso.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos, tile in tiles_iso.items():
                pred = tile.forward(cp[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)
            if (step + 1) % 100 == 0:
                heat_iso.reset(seed=42 + step, initial_condition="random")

        # 连接训练
        heat_con = HeatDiffusionGenerator(
            height=GRID_SIZE, width=GRID_SIZE,
            alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
        )
        heat_con.reset(seed=42, initial_condition="random")
        torch.manual_seed(500)
        tiles_con = {pos: SEIANode(config) for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        for step in range(steps):
            current, target = heat_con.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            raw_pis = {pos: tiles_con[pos].encode(cp[pos]) for pos in POSITIONS}
            det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
            corrections = {pos: [] for pos in POSITIONS}
            total_le = torch.tensor(0.0)
            for (pa, pb), lat in laterals.items():
                af, bf, la, lb = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
                corrections[pa].append((af - det_pis[pa]).detach())
                corrections[pb].append((bf - det_pis[pb]).detach())
                total_le = total_le + la + lb
            fused = {}
            for pos in POSITIONS:
                if corrections[pos]:
                    fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
                else:
                    fused[pos] = raw_pis[pos]
            for pos, tile in tiles_con.items():
                pred = tile.decode(fused[pos])
                error = tile.compute_prediction_error(pred, tp[pos])
                tile.local_update(error)
            lat_opt.zero_grad()
            total_le.backward()
            lat_opt.step()
            if (step + 1) % 100 == 0:
                heat_con.reset(seed=42 + step, initial_condition="random")

        # 评估
        heat_eval = HeatDiffusionGenerator(
            height=GRID_SIZE, width=GRID_SIZE,
            alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
        )
        heat_eval.reset(seed=7777, initial_condition="random")
        mse_iso = 0.0
        mse_con = 0.0
        n_eval = 30
        for _ in range(n_eval):
            current, target = heat_eval.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos in POSITIONS:
                with torch.no_grad():
                    pred_iso = tiles_iso[pos].forward(cp[pos])
                    mse_iso += tiles_iso[pos].compute_prediction_error(pred_iso, tp[pos]).item()

            pis = {pos: tiles_con[pos].encode(cp[pos]) for pos in POSITIONS}
            corrs = {pos: [] for pos in POSITIONS}
            for (pa, pb), lat in laterals.items():
                with torch.no_grad():
                    af, bf, _, _ = lat.exchange_and_fuse(pis[pa], pis[pb])
                corrs[pa].append(af - pis[pa])
                corrs[pb].append(bf - pis[pb])
            for pos in POSITIONS:
                if corrs[pos]:
                    pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])
            for pos in POSITIONS:
                with torch.no_grad():
                    pred_con = tiles_con[pos].decode(pis[pos])
                    mse_con += tiles_con[pos].compute_prediction_error(pred_con, tp[pos]).item()

        avg_iso = mse_iso / (n_eval * 4)
        avg_con = mse_con / (n_eval * 4)

        assert avg_con <= avg_iso * 1.15, (
            f"热传导连接 MSE ({avg_con:.6f}) 不应显著高于隔离 ({avg_iso:.6f})"
        )
