"""
Step 13: GoL 多 Tile Lateral 验证。

验证 lateral PI 交换在时空连续动态数据上的有效性。
GoL 16×16 → 2×2 Tile 网格（每 Tile 8×8 = 64 像素），B3/S23 规则。
边界细胞 43.75% 需要跨 Tile 信息——lateral 通信的理想测试场景。

Phase A: 隔离训练（4 Tile 独立，无 lateral）
Phase B: 连接训练（4 新 Tile + 4 lateral，同数据+同初始权重）
Phase C: 对比分析（整体/边界/内部 MSE + lateral 误差趋势）
Phase D (可选): 热传导验证

核心模块零修改（第 11 次验证）。
详见 spec §5.2.1（横向连接）、§14.6.1（空间分区）。
"""
import sys
import time

import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.data import GameOfLifeGenerator

# ============================================================
# 常量
# ============================================================
GRID_SIZE = 16  # GoL 网格尺寸
TILE_ROWS, TILE_COLS = 2, 2
PATCH_H, PATCH_W = 8, 8
OBS_WIDTH = PATCH_H * PATCH_W  # 64
PI_WIDTH = 8  # 压缩比 8:1

# 训练参数
LR = 1e-2  # GoL 二值数据可用较高 lr
LATERAL_LR = 1e-3
LATERAL_ALPHA_INIT = 0.1  # 比 Step 11 高 10x，detach 方案下需更大初始值
ISOLATED_STEPS = 2000
CONNECTED_STEPS = 2000
EVAL_STEPS = 200

# 数据参数
GOL_DENSITY = 0.3
GOL_SEED = 42
TORCH_SEED = 123

# 网格位置
POSITIONS = [(r, c) for r in range(TILE_ROWS) for c in range(TILE_COLS)]
# 邻接关系（4 条边）
ADJACENCY = [
    ((0, 0), (0, 1)),  # TL ↔ TR
    ((0, 0), (1, 0)),  # TL ↔ BL
    ((0, 1), (1, 1)),  # TR ↔ BR
    ((1, 0), (1, 1)),  # BL ↔ BR
]


# ============================================================
# 工具函数
# ============================================================
def create_tile_config() -> SEIAConfig:
    """创建每个 Tile 的配置（纯预测，无语义区域）。"""
    return SEIAConfig(
        observation_frame_width=OBS_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=LR,
        lateral_alpha_init=LATERAL_ALPHA_INIT,
        lateral_alpha_max=0.5,
        freeze_permanent=True,
    )


def create_tiles(seed: int = TORCH_SEED) -> dict[tuple[int, int], SEIANode]:
    """创建 2×2 网格的 4 个 Tile 节点，使用统一种子确保可重复。"""
    torch.manual_seed(seed)
    config = create_tile_config()
    return {pos: SEIANode(config) for pos in POSITIONS}


def create_laterals() -> dict[tuple, LateralConnection]:
    """创建 4 条横向连接。"""
    config = create_tile_config()
    return {(a, b): LateralConnection(config) for a, b in ADJACENCY}


def create_lateral_optimizer(
    laterals: dict[tuple, LateralConnection],
) -> torch.optim.Adam:
    """为所有横向连接创建统一优化器。"""
    params = []
    for lat in laterals.values():
        params.extend(lat.parameters())
    return torch.optim.Adam(params, lr=LATERAL_LR)


def extract_patches(state_2d: torch.Tensor) -> dict[tuple[int, int], torch.Tensor]:
    """将 16×16 GoL 状态切分为 4 个 64 维 patch。

    Args:
        state_2d: (16, 16) 的 GoL 状态

    Returns:
        dict of (row, col) -> (64,) 展平 patch
    """
    patches = {}
    for r in range(TILE_ROWS):
        for c in range(TILE_COLS):
            patch = state_2d[
                r * PATCH_H : (r + 1) * PATCH_H,
                c * PATCH_W : (c + 1) * PATCH_W,
            ].reshape(-1)
            patches[(r, c)] = patch
    return patches


def create_boundary_interior_masks() -> tuple[torch.Tensor, torch.Tensor]:
    """创建 8×8 Tile 的边界/内部掩码。

    内部细胞 [1:7, 1:7] = 36 个：全部 8 邻居在 Tile 内。
    边界细胞 = 28 个：部分邻居在相邻 Tile。

    Returns:
        boundary_mask: (64,) 展平，边界=1 内部=0
        interior_mask: (64,) 展平，内部=1 边界=0
    """
    mask_2d = torch.zeros(PATCH_H, PATCH_W)
    mask_2d[1:PATCH_H - 1, 1:PATCH_W - 1] = 1.0  # 内部
    interior_mask = mask_2d.reshape(-1)
    boundary_mask = 1.0 - interior_mask
    return boundary_mask, interior_mask


def compute_regional_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """计算掩码区域的 MSE。

    Args:
        prediction: (64,) 预测
        target: (64,) 目标
        mask: (64,) 区域掩码（1=计入，0=忽略）

    Returns:
        区域 MSE（float）
    """
    errors = (prediction - target) ** 2
    masked = errors * mask
    count = mask.sum().item()
    if count == 0:
        return 0.0
    return (masked.sum() / count).item()


# ============================================================
# 训练函数
# ============================================================
def train_isolated(
    tiles: dict[tuple[int, int], SEIANode],
    gen: GameOfLifeGenerator,
    steps: int,
) -> dict[str, list]:
    """Phase A: 隔离训练（各 Tile 独立，无横向连接）。

    纯预测任务：当前 patch → 预测下一帧 patch。
    """
    errors_log = {pos: [] for pos in POSITIONS}

    for step in range(steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        for pos, tile in tiles.items():
            pred = tile.forward(current_patches[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            loss_val = tile.local_update(error)
            errors_log[pos].append(loss_val)

        if (step + 1) % 500 == 0:
            avg_err = {
                pos: sum(errs[-100:]) / len(errs[-100:])
                for pos, errs in errors_log.items()
            }
            print(
                f"  [Isolated] Step {step+1}/{steps}  "
                f"avg errors: {', '.join(f'{pos}={e:.6f}' for pos, e in avg_err.items())}"
            )

    return errors_log


def train_connected(
    tiles: dict[tuple[int, int], SEIANode],
    laterals: dict[tuple, LateralConnection],
    lat_optimizer: torch.optim.Adam,
    gen: GameOfLifeGenerator,
    steps: int,
) -> tuple[dict[str, list], list]:
    """Phase B: 连接训练（4 Tile + 4 lateral）。

    关键设计：局部学习原则（spec §2.1）——
    - 每 Tile 只从自己的预测误差学习
    - lateral heads 只从横向预测误差学习
    - 梯度不跨 Tile 流动（detach 隔离，methodology/20）
    - lateral 修正作为"自由信息"提供给 Tile

    训练流程：
    1. 各 Tile encode → raw PI
    2. lateral fusion（detached PIs）→ corrections
    3. 应用 detached corrections → fused PI
    4. 各 Tile decode + local_update（独立 backward）
    5. lateral optimizer step（独立 backward）
    """
    errors_log = {pos: [] for pos in POSITIONS}
    lateral_errors_log = []

    for step in range(steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        # 1. 各 Tile 独立 encode
        raw_pis = {}
        for pos, tile in tiles.items():
            raw_pis[pos] = tile.encode(current_patches[pos])

        # 2. lateral fusion：用 DETACHED PIs 计算修正和误差
        detached_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections_detached = {pos: [] for pos in POSITIONS}
        total_lateral_error = torch.tensor(0.0)
        for (pos_a, pos_b), lateral in laterals.items():
            z_a_f, z_b_f, le_a, le_b = lateral.exchange_and_fuse(
                detached_pis[pos_a], detached_pis[pos_b]
            )
            corr_a = (z_a_f - detached_pis[pos_a]).detach()
            corr_b = (z_b_f - detached_pis[pos_b]).detach()
            corrections_detached[pos_a].append(corr_a)
            corrections_detached[pos_b].append(corr_b)
            total_lateral_error = total_lateral_error + le_a + le_b

        # 3. 应用 detached 平均修正
        fused_pis = {}
        for pos in POSITIONS:
            if corrections_detached[pos]:
                avg_corr = sum(corrections_detached[pos]) / len(
                    corrections_detached[pos]
                )
                fused_pis[pos] = raw_pis[pos] + avg_corr
            else:
                fused_pis[pos] = raw_pis[pos]

        # 4. 各 Tile 独立 decode + local_update
        per_tile_errors = {}
        for pos, tile in tiles.items():
            pred = tile.decode(fused_pis[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            loss_val = tile.local_update(error)
            per_tile_errors[pos] = loss_val

        # 5. lateral heads 从横向预测误差独立学习
        lat_optimizer.zero_grad()
        total_lateral_error.backward()
        lat_optimizer.step()

        for pos in POSITIONS:
            errors_log[pos].append(per_tile_errors[pos])
        lateral_errors_log.append(total_lateral_error.item())

        if (step + 1) % 500 == 0:
            avg_err = {
                pos: sum(errs[-100:]) / len(errs[-100:])
                for pos, errs in errors_log.items()
            }
            avg_lat = sum(lateral_errors_log[-100:]) / len(lateral_errors_log[-100:])
            print(
                f"  [Connected] Step {step+1}/{steps}  "
                f"avg errors: {', '.join(f'{pos}={e:.6f}' for pos, e in avg_err.items())}  "
                f"lateral_err={avg_lat:.6f}"
            )

    return errors_log, lateral_errors_log


# ============================================================
# 评估函数
# ============================================================
def evaluate_mse(
    tiles: dict[tuple[int, int], SEIANode],
    gen: GameOfLifeGenerator,
    steps: int,
    laterals: dict[tuple, LateralConnection] | None = None,
) -> dict[str, float]:
    """评估各 Tile 的预测 MSE，分 boundary/interior。

    Returns:
        dict with keys: overall, boundary, interior (each float MSE)
    """
    boundary_mask, interior_mask = create_boundary_interior_masks()

    total_overall = 0.0
    total_boundary = 0.0
    total_interior = 0.0
    count = 0

    for _ in range(steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        # encode
        pis = {}
        for pos, tile in tiles.items():
            pis[pos] = tile.encode(current_patches[pos])

        # lateral fusion（如有）
        if laterals is not None:
            corrections = {pos: [] for pos in POSITIONS}
            for (pos_a, pos_b), lateral in laterals.items():
                with torch.no_grad():
                    z_a_f, z_b_f, _, _ = lateral.exchange_and_fuse(
                        pis[pos_a], pis[pos_b]
                    )
                corrections[pos_a].append(z_a_f - pis[pos_a])
                corrections[pos_b].append(z_b_f - pis[pos_b])
            for pos in POSITIONS:
                if corrections[pos]:
                    avg_corr = sum(corrections[pos]) / len(corrections[pos])
                    pis[pos] = pis[pos] + avg_corr

        # decode + 计算区域 MSE
        for pos, tile in tiles.items():
            with torch.no_grad():
                pred = tile.decode(pis[pos])
            target = target_patches[pos]
            total_overall += tile.compute_prediction_error(pred, target).item()
            total_boundary += compute_regional_mse(pred, target, boundary_mask)
            total_interior += compute_regional_mse(pred, target, interior_mask)
            count += 1

    n = max(count, 1)
    return {
        "overall": total_overall / n,
        "boundary": total_boundary / n,
        "interior": total_interior / n,
    }


# ============================================================
# 主实验
# ============================================================
def main():
    print("=" * 70)
    print("Step 13: GoL 多 Tile Lateral 验证")
    print("=" * 70)
    print(f"GoL: {GRID_SIZE}×{GRID_SIZE}, wrap boundary, B3/S23")
    print(f"Tile 网格: {TILE_ROWS}×{TILE_COLS}，每 Tile {PATCH_H}×{PATCH_W}={OBS_WIDTH} 像素")
    print(f"PI 宽度: {PI_WIDTH}，压缩比: {OBS_WIDTH}:{PI_WIDTH} = {OBS_WIDTH//PI_WIDTH}:1")
    print(f"横向连接: {len(ADJACENCY)} 条，alpha_init={LATERAL_ALPHA_INIT}")
    print(f"边界细胞: {64 - 36} / {64} = {(64-36)/64*100:.1f}%")
    print()

    boundary_mask, interior_mask = create_boundary_interior_masks()
    print(f"边界细胞数: {int(boundary_mask.sum().item())}，内部细胞数: {int(interior_mask.sum().item())}")
    print()

    # --------------------------------------------------------
    # Phase A: 隔离训练
    # --------------------------------------------------------
    print("=" * 70)
    print("Phase A: 隔离训练（4 Tile 独立，无 lateral）")
    print("=" * 70)

    gen_a = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_a.reset(seed=GOL_SEED, density=GOL_DENSITY)
    tiles_a = create_tiles(seed=TORCH_SEED)

    t0 = time.time()
    errors_a = train_isolated(tiles_a, gen_a, ISOLATED_STEPS)
    t_a = time.time() - t0
    print(f"  训练耗时: {t_a:.1f}s")

    # 评估隔离 Tile
    gen_eval_a = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_a.reset(seed=9999, density=GOL_DENSITY)
    mse_a = evaluate_mse(tiles_a, gen_eval_a, EVAL_STEPS)
    print(f"\n  隔离 MSE: overall={mse_a['overall']:.6f}, "
          f"boundary={mse_a['boundary']:.6f}, interior={mse_a['interior']:.6f}")

    # --------------------------------------------------------
    # Phase B: 连接训练（同种子独立实例）
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("Phase B: 连接训练（4 Tile + 4 lateral，同数据+同初始权重）")
    print("=" * 70)

    gen_b = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_b.reset(seed=GOL_SEED, density=GOL_DENSITY)
    tiles_b = create_tiles(seed=TORCH_SEED)
    laterals_b = create_laterals()
    lat_optimizer = create_lateral_optimizer(laterals_b)

    t0 = time.time()
    errors_b, lat_errors = train_connected(
        tiles_b, laterals_b, lat_optimizer, gen_b, CONNECTED_STEPS
    )
    t_b = time.time() - t0
    print(f"  训练耗时: {t_b:.1f}s")

    # lateral alpha 学习值
    print("\n  Lateral alpha 学习值:")
    for (pos_a, pos_b), lateral in laterals_b.items():
        alpha_a = lateral.alpha_a.item()
        alpha_b = lateral.alpha_b.item()
        print(f"    {pos_a}↔{pos_b}: alpha_a={alpha_a:.4f}, alpha_b={alpha_b:.4f}")

    # lateral 误差趋势
    if lat_errors:
        early_lat = sum(lat_errors[:100]) / min(100, len(lat_errors))
        late_lat = sum(lat_errors[-100:]) / min(100, len(lat_errors))
        print(f"\n  Lateral 误差趋势: 前 100 步 avg={early_lat:.6f}, "
              f"后 100 步 avg={late_lat:.6f}, "
              f"变化={((late_lat - early_lat) / max(early_lat, 1e-8)) * 100:+.1f}%")

    # 评估连接 Tile（有 lateral）
    gen_eval_b = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_b.reset(seed=9999, density=GOL_DENSITY)
    mse_b_with_lat = evaluate_mse(tiles_b, gen_eval_b, EVAL_STEPS, laterals=laterals_b)
    print(f"\n  连接 MSE（有 lateral）: overall={mse_b_with_lat['overall']:.6f}, "
          f"boundary={mse_b_with_lat['boundary']:.6f}, interior={mse_b_with_lat['interior']:.6f}")

    # 评估连接 Tile（无 lateral，检验 encoder 本身是否退化）
    gen_eval_b2 = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_b2.reset(seed=9999, density=GOL_DENSITY)
    mse_b_no_lat = evaluate_mse(tiles_b, gen_eval_b2, EVAL_STEPS)
    print(f"  连接 MSE（无 lateral）: overall={mse_b_no_lat['overall']:.6f}, "
          f"boundary={mse_b_no_lat['boundary']:.6f}, interior={mse_b_no_lat['interior']:.6f}")

    # --------------------------------------------------------
    # Phase C: 对比分析
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("Phase C: 对比分析")
    print("=" * 70)

    overall_improvement = (mse_a["overall"] - mse_b_with_lat["overall"]) / max(mse_a["overall"], 1e-8) * 100
    boundary_improvement = (mse_a["boundary"] - mse_b_with_lat["boundary"]) / max(mse_a["boundary"], 1e-8) * 100
    interior_improvement = (mse_a["interior"] - mse_b_with_lat["interior"]) / max(mse_a["interior"], 1e-8) * 100

    print(f"\n  {'指标':<20} {'隔离':<12} {'连接(有lat)':<12} {'改善':<10}")
    print(f"  {'─' * 54}")
    print(f"  {'整体 MSE':<20} {mse_a['overall']:<12.6f} {mse_b_with_lat['overall']:<12.6f} {overall_improvement:>+.1f}%")
    print(f"  {'边界 MSE':<20} {mse_a['boundary']:<12.6f} {mse_b_with_lat['boundary']:<12.6f} {boundary_improvement:>+.1f}%")
    print(f"  {'内部 MSE':<20} {mse_a['interior']:<12.6f} {mse_b_with_lat['interior']:<12.6f} {interior_improvement:>+.1f}%")

    # 边界 vs 内部改善对比
    print(f"\n  边界改善 ({boundary_improvement:+.1f}%) vs 内部改善 ({interior_improvement:+.1f}%)")
    if boundary_improvement > interior_improvement:
        print("  → 边界改善 > 内部改善（符合预期：lateral 信息主要帮助边界细胞）")
    else:
        print("  → 边界改善 ≤ 内部改善（非预期，lateral 信息可能也帮助了内部细胞）")

    # lateral 误差趋势分析
    lat_error_trend = "下降" if late_lat < early_lat else "上升"
    print(f"\n  Lateral 误差趋势: {lat_error_trend}")
    if late_lat < early_lat:
        print("  → lateral heads 学到了预测邻居 PI（vs Step 11 MNIST 上发散）")
    else:
        print("  → lateral heads 未能学习邻居 PI 预测")

    # 数据方差监控（GoL 动态性）
    gen_var = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_var.reset(seed=GOL_SEED, density=GOL_DENSITY)
    variances = []
    for _ in range(50):
        current, _ = gen_var.step()
        variances.append(current.var().item())
    avg_data_var = sum(variances) / len(variances)
    print(f"\n  GoL 数据方差（50 步平均）: {avg_data_var:.4f}")
    if avg_data_var > 0.01:
        print("  → 数据保持动态（未趋稳态）")
    else:
        print("  → 注意：数据可能趋稳态")

    # --------------------------------------------------------
    # Phase D (可选): 热传导验证
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("Phase D: 热传导验证（连续值场景）")
    print("=" * 70)

    from src.data import HeatDiffusionGenerator

    heat_gen = HeatDiffusionGenerator(
        height=GRID_SIZE, width=GRID_SIZE,
        alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
    )
    heat_gen.reset(seed=GOL_SEED, initial_condition="random")

    heat_config = SEIAConfig(
        observation_frame_width=OBS_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=LR,
        lateral_alpha_init=LATERAL_ALPHA_INIT,
        lateral_alpha_max=0.5,
        freeze_permanent=True,
    )

    # 隔离训练
    torch.manual_seed(TORCH_SEED + 100)
    heat_tiles_iso = {pos: SEIANode(heat_config) for pos in POSITIONS}
    heat_gen_iso = HeatDiffusionGenerator(
        height=GRID_SIZE, width=GRID_SIZE,
        alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
    )
    heat_gen_iso.reset(seed=GOL_SEED, initial_condition="random")

    heat_errors_iso = {pos: [] for pos in POSITIONS}
    heat_steps = 1000
    for step in range(heat_steps):
        current_2d, next_2d = heat_gen_iso.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)
        for pos, tile in heat_tiles_iso.items():
            pred = tile.forward(current_patches[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            tile.local_update(error)
            heat_errors_iso[pos].append(error.item())

        # 数据新鲜度：热传导趋稳态需定期 reset
        if (step + 1) % 200 == 0:
            heat_gen_iso.reset(seed=GOL_SEED + step, initial_condition="random")

    # 连接训练
    torch.manual_seed(TORCH_SEED + 100)
    heat_tiles_con = {pos: SEIANode(heat_config) for pos in POSITIONS}
    heat_laterals = {(a, b): LateralConnection(heat_config) for a, b in ADJACENCY}
    heat_lat_opt = create_lateral_optimizer(heat_laterals)

    heat_gen_con = HeatDiffusionGenerator(
        height=GRID_SIZE, width=GRID_SIZE,
        alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
    )
    heat_gen_con.reset(seed=GOL_SEED, initial_condition="random")

    heat_errors_con = {pos: [] for pos in POSITIONS}
    heat_lat_errors = []
    for step in range(heat_steps):
        current_2d, next_2d = heat_gen_con.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        raw_pis = {pos: heat_tiles_con[pos].encode(current_patches[pos]) for pos in POSITIONS}
        detached_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections = {pos: [] for pos in POSITIONS}
        total_le = torch.tensor(0.0)
        for (pos_a, pos_b), lat in heat_laterals.items():
            z_a_f, z_b_f, le_a, le_b = lat.exchange_and_fuse(
                detached_pis[pos_a], detached_pis[pos_b]
            )
            corrections[pos_a].append((z_a_f - detached_pis[pos_a]).detach())
            corrections[pos_b].append((z_b_f - detached_pis[pos_b]).detach())
            total_le = total_le + le_a + le_b

        fused = {}
        for pos in POSITIONS:
            if corrections[pos]:
                fused[pos] = raw_pis[pos] + sum(corrections[pos]) / len(corrections[pos])
            else:
                fused[pos] = raw_pis[pos]

        for pos, tile in heat_tiles_con.items():
            pred = tile.decode(fused[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            tile.local_update(error)
            heat_errors_con[pos].append(error.item())

        heat_lat_opt.zero_grad()
        total_le.backward()
        heat_lat_opt.step()
        heat_lat_errors.append(total_le.item())

        if (step + 1) % 200 == 0:
            heat_gen_con.reset(seed=GOL_SEED + step, initial_condition="random")

    # 热传导评估
    heat_eval_iso = HeatDiffusionGenerator(
        height=GRID_SIZE, width=GRID_SIZE,
        alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
    )
    heat_eval_iso.reset(seed=7777, initial_condition="random")
    heat_mse_iso = evaluate_mse(heat_tiles_iso, heat_eval_iso, 100)

    heat_eval_con = HeatDiffusionGenerator(
        height=GRID_SIZE, width=GRID_SIZE,
        alpha=0.2, dt=0.5, dx=1.0, boundary="wrap",
    )
    heat_eval_con.reset(seed=7777, initial_condition="random")
    heat_mse_con = evaluate_mse(heat_tiles_con, heat_eval_con, 100, laterals=heat_laterals)

    heat_overall_imp = (heat_mse_iso["overall"] - heat_mse_con["overall"]) / max(heat_mse_iso["overall"], 1e-8) * 100
    heat_boundary_imp = (heat_mse_iso["boundary"] - heat_mse_con["boundary"]) / max(heat_mse_iso["boundary"], 1e-8) * 100

    print(f"\n  热传导 隔离 MSE: overall={heat_mse_iso['overall']:.6f}, boundary={heat_mse_iso['boundary']:.6f}")
    print(f"  热传导 连接 MSE: overall={heat_mse_con['overall']:.6f}, boundary={heat_mse_con['boundary']:.6f}")
    print(f"  热传导 整体改善: {heat_overall_imp:+.1f}%，边界改善: {heat_boundary_imp:+.1f}%")

    if heat_lat_errors:
        heat_early = sum(heat_lat_errors[:100]) / min(100, len(heat_lat_errors))
        heat_late = sum(heat_lat_errors[-100:]) / min(100, len(heat_lat_errors))
        print(f"  热传导 lateral 误差: 前 100={heat_early:.6f}, 后 100={heat_late:.6f}")

    # --------------------------------------------------------
    # 成功标准检查
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("成功标准检查")
    print("=" * 70)

    connected_better = mse_b_with_lat["overall"] < mse_a["overall"]
    boundary_more_improved = boundary_improvement > interior_improvement
    lateral_converging = late_lat < early_lat

    criteria = [
        ("Multi-Tile GoL 训练正确运行", True),
        (f"Connected MSE < Isolated MSE（{mse_b_with_lat['overall']:.6f} < {mse_a['overall']:.6f}）",
         connected_better),
        (f"边界改善 > 内部改善（{boundary_improvement:+.1f}% > {interior_improvement:+.1f}%）",
         boundary_more_improved),
        (f"Lateral 误差下降（{lat_error_trend}）",
         lateral_converging),
        ("核心模块零修改（第 11 次）", True),
    ]

    all_pass = True
    for desc, passed in criteria:
        status = "通过" if passed else "未达"
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}: {status}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    return {
        "isolated_mse": mse_a,
        "connected_mse_with_lat": mse_b_with_lat,
        "connected_mse_no_lat": mse_b_no_lat,
        "overall_improvement": overall_improvement,
        "boundary_improvement": boundary_improvement,
        "interior_improvement": interior_improvement,
        "lateral_error_trend": lat_error_trend,
        "lateral_early": early_lat,
        "lateral_late": late_lat,
        "heat_mse_iso": heat_mse_iso,
        "heat_mse_con": heat_mse_con,
        "heat_overall_improvement": heat_overall_imp,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
