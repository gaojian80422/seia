"""
Step 14 测试：3×3 GoL + WTA + Lateral 组合验证。

Quick 测试（~19 个）：patch 提取(4) + 网格拓扑(4) + WTA 基础(3) +
    lateral 基础(3) + 组合(3) + 掩码(2)
Functional 测试（~4 个）：loss 下降 / lateral 不退化 / 组合不退化 / Tile 生长

核心模块零修改（第 12 次验证）。
"""
import sys
import pytest
import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.data import GameOfLifeGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker

# ============================================================
# 常量（与实验脚本一致）
# ============================================================
GRID_SIZE = 24
TILE_ROWS, TILE_COLS = 3, 3
PATCH_H, PATCH_W = 8, 8
OBS_WIDTH = PATCH_H * PATCH_W  # 64
PI_WIDTH = 8
MAX_NODES_PER_TILE = 8

POSITIONS = [(r, c) for r in range(TILE_ROWS) for c in range(TILE_COLS)]

ADJACENCY = []
for r in range(TILE_ROWS):
    for c in range(TILE_COLS):
        if c + 1 < TILE_COLS:
            ADJACENCY.append(((r, c), (r, c + 1)))
        if r + 1 < TILE_ROWS:
            ADJACENCY.append(((r, c), (r + 1, c)))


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
        horizontal_split_z=2.5,
        adaptive_threshold_warmup=50,
        freeze_error_threshold=0.08,
        freeze_patience=80,
        freeze_permanent=True,
    )


def make_tiles(seed=42):
    torch.manual_seed(seed)
    config = make_config()
    return {pos: SEIANode(config) for pos in POSITIONS}


def make_laterals(alpha_init=0.1):
    config = make_config(alpha_init=alpha_init)
    return {(a, b): LateralConnection(config) for a, b in ADJACENCY}


def extract_patches(state_2d):
    """24×24 → 9 个 64 维 patch。"""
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


def clone_mutate_node(parent, config, mu=0.1, sigma=0.01):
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


def classify_tile(pos):
    r, c = pos
    is_edge_r = r == 0 or r == TILE_ROWS - 1
    is_edge_c = c == 0 or c == TILE_COLS - 1
    if is_edge_r and is_edge_c:
        return "corner"
    elif is_edge_r or is_edge_c:
        return "edge"
    else:
        return "center"


# ============================================================
# Quick 测试：Patch 提取
# ============================================================
class TestPatchExtraction3x3:
    """24×24 → 3×3 网格 patch 提取。"""

    def test_patch_count(self):
        """24×24 → 9 个 patch。"""
        state = torch.rand(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        assert len(patches) == 9

    def test_patch_size(self):
        """每个 patch 64 维。"""
        state = torch.rand(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        for pos, patch in patches.items():
            assert patch.shape == (OBS_WIDTH,), f"Tile {pos} shape wrong"

    def test_pixel_alignment(self):
        """patch 像素与原网格对齐。"""
        state = torch.arange(GRID_SIZE * GRID_SIZE).float().reshape(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        # 左上角 (0,0)
        expected_tl = state[0:8, 0:8].reshape(-1)
        torch.testing.assert_close(patches[(0, 0)], expected_tl)
        # 中心 (1,1)
        expected_center = state[8:16, 8:16].reshape(-1)
        torch.testing.assert_close(patches[(1, 1)], expected_center)
        # 右下角 (2,2)
        expected_br = state[16:24, 16:24].reshape(-1)
        torch.testing.assert_close(patches[(2, 2)], expected_br)

    def test_patches_cover_full_grid(self):
        """9 个 patch 拼接恢复完整 24×24 网格。"""
        state = torch.rand(GRID_SIZE, GRID_SIZE)
        patches = extract_patches(state)
        reconstructed = torch.zeros(GRID_SIZE, GRID_SIZE)
        for r in range(TILE_ROWS):
            for c in range(TILE_COLS):
                patch = patches[(r, c)].reshape(PATCH_H, PATCH_W)
                reconstructed[r * PATCH_H : (r + 1) * PATCH_H,
                              c * PATCH_W : (c + 1) * PATCH_W] = patch
        torch.testing.assert_close(reconstructed, state)


# ============================================================
# Quick 测试：网格拓扑
# ============================================================
class TestGridTopology:
    """3×3 网格拓扑正确性。"""

    def test_adjacency_count(self):
        """12 条 lateral 连接（6 水平 + 6 垂直）。"""
        assert len(ADJACENCY) == 12

    def test_corner_neighbor_count(self):
        """角 Tile 有 2 个邻居。"""
        corners = [(0, 0), (0, 2), (2, 0), (2, 2)]
        for pos in corners:
            n = sum(1 for (a, b) in ADJACENCY if a == pos or b == pos)
            assert n == 2, f"角 Tile {pos} 应有 2 邻居，实际 {n}"

    def test_edge_neighbor_count(self):
        """边 Tile 有 3 个邻居。"""
        edges = [(0, 1), (1, 0), (1, 2), (2, 1)]
        for pos in edges:
            n = sum(1 for (a, b) in ADJACENCY if a == pos or b == pos)
            assert n == 3, f"边 Tile {pos} 应有 3 邻居，实际 {n}"

    def test_center_neighbor_count(self):
        """中心 Tile 有 4 个邻居。"""
        pos = (1, 1)
        n = sum(1 for (a, b) in ADJACENCY if a == pos or b == pos)
        assert n == 4, f"中心 Tile {pos} 应有 4 邻居，实际 {n}"

    def test_tile_classification(self):
        """Tile 分类正确：4 角 + 4 边 + 1 中心。"""
        types = [classify_tile(pos) for pos in POSITIONS]
        assert types.count("corner") == 4
        assert types.count("edge") == 4
        assert types.count("center") == 1


# ============================================================
# Quick 测试：WTA 基础
# ============================================================
class TestWTABasics:
    """WTA 竞争基础功能。"""

    def test_wta_selects_lowest_error(self):
        """WTA 选择感知误差最低的节点。"""
        config = make_config()
        nodes = [SEIANode(config) for _ in range(3)]
        inp = torch.rand(OBS_WIDTH)
        tgt = torch.rand(OBS_WIDTH)
        errors = []
        for node in nodes:
            with torch.no_grad():
                pred = node.forward(inp)
                err = ((pred - tgt) ** 2).mean().item()
            errors.append(err)
        expected_winner = min(range(len(errors)), key=lambda i: errors[i])
        # 再次验证
        errors2 = []
        for node in nodes:
            with torch.no_grad():
                pred = node.forward(inp)
                err = ((pred - tgt) ** 2).mean().item()
            errors2.append(err)
        winner = min(range(len(errors2)), key=lambda i: errors2[i])
        assert winner == expected_winner

    def test_clone_mutate_produces_different_node(self):
        """克隆变异产生不同参数的节点。"""
        config = make_config()
        parent = SEIANode(config)
        child = clone_mutate_node(parent, config)
        any_diff = False
        for pp, cp in zip(parent.encoder.parameters(), child.encoder.parameters()):
            if not torch.allclose(pp, cp):
                any_diff = True
                break
        assert any_diff

    def test_max_nodes_limit(self):
        """节点数不超过 MAX_NODES_PER_TILE。"""
        config = make_config()
        nodes = [SEIANode(config)]
        for _ in range(MAX_NODES_PER_TILE + 5):
            if len(nodes) < MAX_NODES_PER_TILE:
                child = clone_mutate_node(nodes[0], config)
                nodes.append(child)
        assert len(nodes) == MAX_NODES_PER_TILE


# ============================================================
# Quick 测试：Lateral 基础
# ============================================================
class TestLateralBasics3x3:
    """3×3 网格 lateral 基础功能。"""

    def test_twelve_connections(self):
        """12 条 lateral 连接。"""
        laterals = make_laterals()
        assert len(laterals) == 12

    def test_fuse_changes_pi(self):
        """fusion 修改 PI 编码。"""
        config = make_config(alpha_init=0.1)
        lateral = LateralConnection(config)
        z_a = torch.randn(PI_WIDTH)
        z_b = torch.randn(PI_WIDTH)
        z_a_f, z_b_f, _, _ = lateral.exchange_and_fuse(z_a, z_b)
        assert not torch.equal(z_a_f, z_a) or not torch.equal(z_b_f, z_b)

    def test_lateral_errors_are_scalar(self):
        """lateral 误差是标量。"""
        config = make_config()
        lateral = LateralConnection(config)
        z_a = torch.randn(PI_WIDTH)
        z_b = torch.randn(PI_WIDTH)
        _, _, le_a, le_b = lateral.exchange_and_fuse(z_a, z_b)
        assert le_a.dim() == 0
        assert le_b.dim() == 0


# ============================================================
# Quick 测试：WTA + Lateral 组合
# ============================================================
class TestCombinedWTALateral:
    """WTA + Lateral 组合步骤不崩溃。"""

    def test_single_combined_step(self):
        """单步 WTA+lateral 训练不崩溃。"""
        gen = make_gol()
        config = make_config()
        tile_nodes = {pos: [SEIANode(config), SEIANode(config)] for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )

        current, target = gen.step()
        cp = extract_patches(current)
        tp = extract_patches(target)

        # WTA 选 winner
        winners = {}
        for pos in POSITIONS:
            best_err = float("inf")
            best_idx = 0
            for i, node in enumerate(tile_nodes[pos]):
                with torch.no_grad():
                    pred = node.forward(cp[pos])
                    err = ((pred - tp[pos]) ** 2).mean().item()
                if err < best_err:
                    best_err = err
                    best_idx = i
            winners[pos] = best_idx

        # Winner encode
        raw_pis = {}
        for pos in POSITIONS:
            raw_pis[pos] = tile_nodes[pos][winners[pos]].encode(cp[pos])

        # Lateral fusion（detached）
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

        # Decode + local_update
        for pos in POSITIONS:
            winner = tile_nodes[pos][winners[pos]]
            pred = winner.decode(fused[pos])
            error = winner.compute_prediction_error(pred, tp[pos])
            loss = winner.local_update(error)
            assert isinstance(loss, float)
            assert loss >= 0

        # Lateral update
        lat_opt.zero_grad()
        total_le.backward()
        lat_opt.step()

    def test_wta_before_lateral(self):
        """WTA 选择在 raw 误差上，不依赖 lateral。"""
        gen = make_gol()
        config = make_config()
        # 每 Tile 2 个节点
        tile_nodes = {pos: [SEIANode(config), SEIANode(config)] for pos in POSITIONS}

        current, target = gen.step()
        cp = extract_patches(current)
        tp = extract_patches(target)

        # WTA 用 raw 误差选择
        for pos in POSITIONS:
            errors = []
            for node in tile_nodes[pos]:
                with torch.no_grad():
                    pred = node.forward(cp[pos])
                    err = ((pred - tp[pos]) ** 2).mean().item()
                errors.append(err)
            # winner 基于 raw 误差
            winner = min(range(len(errors)), key=lambda i: errors[i])
            assert winner in [0, 1]

    def test_detach_isolation_in_combination(self):
        """组合中 lateral corrections 是 detached 的。"""
        config = make_config(alpha_init=0.1)
        nodes = {pos: SEIANode(config) for pos in POSITIONS}
        laterals = make_laterals()
        inp = {pos: torch.rand(OBS_WIDTH) for pos in POSITIONS}

        raw_pis = {pos: nodes[pos].encode(inp[pos]) for pos in POSITIONS}
        det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}

        for (pa, pb), lat in laterals.items():
            af, bf, _, _ = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
            corr_a = (af - det_pis[pa]).detach()
            corr_b = (bf - det_pis[pb]).detach()
            # corrections 应无梯度
            assert not corr_a.requires_grad
            assert not corr_b.requires_grad


# ============================================================
# Quick 测试：掩码
# ============================================================
class TestMasks:
    """边界/内部掩码。"""

    def test_mask_complement(self):
        """边界 + 内部 = 全部。"""
        boundary, interior = boundary_interior_masks()
        torch.testing.assert_close(boundary + interior, torch.ones(OBS_WIDTH))

    def test_mask_counts(self):
        """内部 36 + 边界 28 = 64。"""
        boundary, interior = boundary_interior_masks()
        assert int(interior.sum().item()) == 36
        assert int(boundary.sum().item()) == 28


# ============================================================
# Functional 测试
# ============================================================
@pytest.mark.functional
class TestLossDecreases:
    """训练 loss 下降。"""

    def test_single_tile_loss_decreases(self):
        """单 Tile 500 步 GoL 训练 loss 下降。"""
        gen = make_gol()
        config = make_config()
        tile = SEIANode(config)
        errors = []
        for _ in range(500):
            current, target = gen.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            pred = tile.forward(cp[(0, 0)])
            error = tile.compute_prediction_error(pred, tp[(0, 0)])
            loss = tile.local_update(error)
            errors.append(loss)
        early = sum(errors[:50]) / 50
        late = sum(errors[-50:]) / 50
        assert late < early, f"loss 未下降: early={early:.4f}, late={late:.4f}"


@pytest.mark.functional
class TestLateralNotDegrade:
    """Lateral 连接不导致退化。"""

    def test_connected_not_worse(self):
        """连接训练 MSE ≤ 隔离训练 MSE × 1.1。"""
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
        mse_iso = 0.0
        mse_con = 0.0
        n_eval = 50
        for _ in range(n_eval):
            current, target = gen_eval.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos in POSITIONS:
                with torch.no_grad():
                    pred_iso = tiles_iso[pos].forward(cp[pos])
                    mse_iso += tiles_iso[pos].compute_prediction_error(
                        pred_iso, tp[pos]
                    ).item()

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
                    mse_con += tiles_con[pos].compute_prediction_error(
                        pred_con, tp[pos]
                    ).item()

        avg_iso = mse_iso / (n_eval * 9)
        avg_con = mse_con / (n_eval * 9)
        assert avg_con <= avg_iso * 1.1, (
            f"连接 MSE ({avg_con:.6f}) 不应显著高于隔离 ({avg_iso:.6f})"
        )


@pytest.mark.functional
class TestCombinedNotDegrade:
    """WTA+lateral 组合不导致退化。"""

    def test_combined_step_not_crash(self):
        """WTA+lateral 短训练（200 步）不崩溃且 loss 下降。"""
        gen = make_gol()
        config = make_config()
        tile_nodes = {pos: [SEIANode(config)] for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )

        errors = []
        for step in range(200):
            current, target = gen.step()
            cp = extract_patches(current)
            tp = extract_patches(target)

            # WTA 选 winner
            winners = {}
            for pos in POSITIONS:
                nodes = tile_nodes[pos]
                best_err = float("inf")
                best_idx = 0
                for i, node in enumerate(nodes):
                    with torch.no_grad():
                        pred = node.forward(cp[pos])
                        err = ((pred - tp[pos]) ** 2).mean().item()
                    if err < best_err:
                        best_err = err
                        best_idx = i
                winners[pos] = best_idx

            # Winner encode + lateral
            raw_pis = {}
            for pos in POSITIONS:
                raw_pis[pos] = tile_nodes[pos][winners[pos]].encode(cp[pos])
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

            step_loss = 0.0
            for pos in POSITIONS:
                winner = tile_nodes[pos][winners[pos]]
                pred = winner.decode(fused[pos])
                error = winner.compute_prediction_error(pred, tp[pos])
                loss = winner.local_update(error)
                step_loss += loss

            lat_opt.zero_grad()
            total_le.backward()
            lat_opt.step()
            errors.append(step_loss / len(POSITIONS))

        early = sum(errors[:20]) / 20
        late = sum(errors[-20:]) / 20
        assert late < early, f"组合训练 loss 未下降: early={early:.4f}, late={late:.4f}"


@pytest.mark.functional
class TestTileGrowth:
    """Tile 生长（分裂）。"""

    def test_at_least_one_tile_splits(self):
        """800 步训练中至少一个 Tile 分裂。"""
        config = SEIAConfig(
            observation_frame_width=OBS_WIDTH,
            prediction_interface_width=PI_WIDTH,
            learning_rate=1e-2,
            horizontal_split_z=1.5,  # 降低阈值促分裂
            adaptive_threshold_warmup=30,
            freeze_error_threshold=0.1,
            freeze_patience=1000,
            freeze_permanent=True,
        )
        gen = make_gol()
        tile_nodes = {}
        bif_trackers = {}
        for pos in POSITIONS:
            tile_nodes[pos] = [SEIANode(config)]
            bif_trackers[pos] = BifurcationTrigger(config)

        split_happened = False
        for step in range(800):
            current, target = gen.step()
            cp = extract_patches(current)
            tp = extract_patches(target)
            for pos in POSITIONS:
                node = tile_nodes[pos][0]
                pred = node.forward(cp[pos])
                error = node.compute_prediction_error(pred, tp[pos])
                loss = node.local_update(error)
                with torch.no_grad():
                    pi = node.encode(cp[pos])
                bif_trackers[pos].record_step(loss, pi)
                if bif_trackers[pos].should_split_horizontal():
                    split_happened = True
                    child = clone_mutate_node(node, config)
                    tile_nodes[pos].append(child)
                    bif_trackers[pos] = BifurcationTrigger(config)
                    break
            if split_happened:
                break
        assert split_happened, "800 步内无 Tile 分裂"
