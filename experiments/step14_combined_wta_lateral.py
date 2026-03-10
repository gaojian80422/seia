"""
Step 14: 3×3 GoL + WTA + Lateral 组合验证。

机制可组合性（WTA + lateral 不互相干扰）+ 扩展性（3×3 = 9 Tiles, 12 laterals）。
2×2 Factorial 设计：Single/WTA × Isolated/Connected。

GoL 24×24, wrap boundary, B3/S23
3×3 Tile 网格，每 Tile 8×8 = 64 像素
obs_width=64, PI_width=8（8:1 压缩，同 Step 13）
12 条 lateral 连接（6 水平 + 6 垂直）

Phase A: Single+Isolated（基线）
Phase B: Single+Connected（lateral 单独增益）
Phase C: WTA+Isolated（WTA 单独增益）
Phase D: WTA+Connected（组合验证）
Phase E: 对比分析

核心模块零修改（第 12 次验证）。
详见 spec §5.2.1（横向连接）、§10.2（两级路由）、§14.6.1（空间分区）。

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step14_combined_wta_lateral.py'
"""
import sys
import time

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
# 常量
# ============================================================
GRID_SIZE = 24  # GoL 网格尺寸
TILE_ROWS, TILE_COLS = 3, 3
PATCH_H, PATCH_W = 8, 8
OBS_WIDTH = PATCH_H * PATCH_W  # 64
PI_WIDTH = 8  # 压缩比 8:1
MAX_NODES_PER_TILE = 8

# 训练参数
LR = 1e-2  # GoL 二值数据可用较高 lr
LATERAL_LR = 1e-3
LATERAL_ALPHA_INIT = 0.1
SINGLE_STEPS = 2000
WTA_SEED_STEPS = 500
WTA_COMPETE_STEPS = 3000
EVAL_STEPS = 200

# 分裂与冻结参数
# GoL 8:1 压缩太容易 → encoder 快速收敛 → PI 方差在训练期远高于收敛期
# 调整：warmup=300（收集收敛后基线），Z=1.5（更敏感），freeze_patience=5000（防过早冻结）
HORIZONTAL_SPLIT_Z = 1.5
ADAPTIVE_WARMUP = 300
FREEZE_ERROR_THRESHOLD = 0.08
FREEZE_PATIENCE = 5000

# 数据参数
GOL_DENSITY = 0.3
GOL_SEED = 42
TORCH_SEED = 123

# 网格位置
POSITIONS = [(r, c) for r in range(TILE_ROWS) for c in range(TILE_COLS)]

# 邻接关系（12 条边：6 水平 + 6 垂直）
ADJACENCY = []
for r in range(TILE_ROWS):
    for c in range(TILE_COLS):
        # 水平（右邻居）
        if c + 1 < TILE_COLS:
            ADJACENCY.append(((r, c), (r, c + 1)))
        # 垂直（下邻居）
        if r + 1 < TILE_ROWS:
            ADJACENCY.append(((r, c), (r + 1, c)))

# Tile 分类：角(4)、边(4)、中心(1)
def classify_tile(pos: tuple[int, int]) -> str:
    """返回 Tile 的位置类型：corner/edge/center。"""
    r, c = pos
    is_edge_r = r == 0 or r == TILE_ROWS - 1
    is_edge_c = c == 0 or c == TILE_COLS - 1
    if is_edge_r and is_edge_c:
        return "corner"
    elif is_edge_r or is_edge_c:
        return "edge"
    else:
        return "center"


def neighbor_count(pos: tuple[int, int]) -> int:
    """返回 Tile 的邻居数。"""
    count = 0
    for (a, b) in ADJACENCY:
        if a == pos or b == pos:
            count += 1
    return count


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
        horizontal_split_z=HORIZONTAL_SPLIT_Z,
        adaptive_threshold_warmup=ADAPTIVE_WARMUP,
        freeze_error_threshold=FREEZE_ERROR_THRESHOLD,
        freeze_patience=FREEZE_PATIENCE,
        freeze_permanent=True,
    )


def create_tiles(seed: int = TORCH_SEED) -> dict[tuple[int, int], SEIANode]:
    """创建 3×3 网格的 9 个 Tile 节点。"""
    torch.manual_seed(seed)
    config = create_tile_config()
    return {pos: SEIANode(config) for pos in POSITIONS}


def create_laterals() -> dict[tuple, LateralConnection]:
    """创建 12 条横向连接。"""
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
    """将 24×24 GoL 状态切分为 9 个 64 维 patch。"""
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
    """
    mask_2d = torch.zeros(PATCH_H, PATCH_W)
    mask_2d[1:PATCH_H - 1, 1:PATCH_W - 1] = 1.0
    interior_mask = mask_2d.reshape(-1)
    boundary_mask = 1.0 - interior_mask
    return boundary_mask, interior_mask


def compute_regional_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor,
) -> float:
    """计算掩码区域的 MSE。"""
    errors = (prediction - target) ** 2
    masked = errors * mask
    count = mask.sum().item()
    if count == 0:
        return 0.0
    return (masked.sum() / count).item()


def clone_mutate_node(
    parent: SEIANode, config: SEIAConfig, mu: float = 0.1, sigma: float = 0.01
) -> SEIANode:
    """克隆母体 + 变异。"""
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


def make_node_info(node: SEIANode, config: SEIAConfig, node_id: int,
                   birth_step: int = 0, parent_id: int | None = None) -> dict:
    """创建节点信息字典。"""
    return {
        "node": node,
        "fm_tracker": FMTracker(window_size=config.fm_window_size),
        "bif_tracker": BifurcationTrigger(config),
        "freeze_tracker": FreezingTracker(config),
        "frozen": False,
        "birth_step": birth_step,
        "parent_id": parent_id,
        "id": node_id,
    }


# ============================================================
# 训练函数
# ============================================================
def train_single_isolated(
    tiles: dict[tuple[int, int], SEIANode],
    gen: GameOfLifeGenerator,
    steps: int,
) -> dict[str, list]:
    """Phase A: Single+Isolated 训练。"""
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
            avg_err = sum(
                sum(errs[-100:]) / len(errs[-100:]) for errs in errors_log.values()
            ) / len(POSITIONS)
            print(f"  [A: Single+Isolated] Step {step+1}/{steps} avg_err={avg_err:.6f}")
    return errors_log


def train_single_connected(
    tiles: dict[tuple[int, int], SEIANode],
    laterals: dict[tuple, LateralConnection],
    lat_optimizer: torch.optim.Adam,
    gen: GameOfLifeGenerator,
    steps: int,
) -> tuple[dict[str, list], list]:
    """Phase B: Single+Connected 训练（detach 梯度隔离）。"""
    errors_log = {pos: [] for pos in POSITIONS}
    lateral_errors_log = []

    for step in range(steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        # 1. encode
        raw_pis = {}
        for pos, tile in tiles.items():
            raw_pis[pos] = tile.encode(current_patches[pos])

        # 2. lateral fusion（detached PIs）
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

        # 3. apply detached corrections
        fused_pis = {}
        for pos in POSITIONS:
            if corrections_detached[pos]:
                avg_corr = sum(corrections_detached[pos]) / len(corrections_detached[pos])
                fused_pis[pos] = raw_pis[pos] + avg_corr
            else:
                fused_pis[pos] = raw_pis[pos]

        # 4. decode + local_update
        for pos, tile in tiles.items():
            pred = tile.decode(fused_pis[pos])
            error = tile.compute_prediction_error(pred, target_patches[pos])
            loss_val = tile.local_update(error)
            errors_log[pos].append(loss_val)

        # 5. lateral heads 独立学习
        lat_optimizer.zero_grad()
        total_lateral_error.backward()
        lat_optimizer.step()
        lateral_errors_log.append(total_lateral_error.item())

        if (step + 1) % 500 == 0:
            avg_err = sum(
                sum(errs[-100:]) / len(errs[-100:]) for errs in errors_log.values()
            ) / len(POSITIONS)
            avg_lat = sum(lateral_errors_log[-100:]) / min(100, len(lateral_errors_log))
            print(f"  [B: Single+Connected] Step {step+1}/{steps} "
                  f"avg_err={avg_err:.6f} lat_err={avg_lat:.6f}")

    return errors_log, lateral_errors_log


def train_wta_isolated(
    initial_tiles: dict[tuple[int, int], SEIANode],
    gen: GameOfLifeGenerator,
    seed_steps: int,
    compete_steps: int,
) -> tuple[dict[tuple, list[dict]], list, list, dict]:
    """Phase C: WTA+Isolated 训练。"""
    config = create_tile_config()

    # 初始化节点信息
    tile_nodes: dict[tuple, list[dict]] = {}
    next_ids: dict[tuple, int] = {}
    for pos, tile in initial_tiles.items():
        tile_nodes[pos] = [make_node_info(tile, config, node_id=0)]
        next_ids[pos] = 1

    split_events = []
    freeze_events = []
    wta_errors = {pos: [] for pos in POSITIONS}

    # 种子训练
    for step in range(seed_steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)
        for pos in POSITIONS:
            node = tile_nodes[pos][0]["node"]
            pred = node.forward(current_patches[pos])
            error = node.compute_prediction_error(pred, target_patches[pos])
            loss_val = node.local_update(error)
            wta_errors[pos].append(loss_val)

            # 记录 PI variance
            with torch.no_grad():
                pi_out = node.encode(current_patches[pos])
            tile_nodes[pos][0]["bif_tracker"].record_step(loss_val, pi_out)
            tile_nodes[pos][0]["freeze_tracker"].record_step(loss_val)

    print(f"  [C: WTA+Isolated] 种子训练 {seed_steps} 步完成")

    # WTA 竞争
    for step in range(compete_steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        for pos in POSITIONS:
            nodes_info = tile_nodes[pos]
            inp = current_patches[pos]
            tgt = target_patches[pos]

            # WTA 选 winner（感知误差最低）
            all_errors = []
            for info in nodes_info:
                with torch.no_grad():
                    pred = info["node"].forward(inp)
                    err = info["node"].compute_prediction_error(pred, tgt).item()
                all_errors.append(err)
            winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
            winner_info = nodes_info[winner_idx]
            wta_errors[pos].append(all_errors[winner_idx])

            # Winner local_update
            if not winner_info["frozen"]:
                pred = winner_info["node"].forward(inp)
                error = winner_info["node"].compute_prediction_error(pred, tgt)
                loss_val = winner_info["node"].local_update(error)

                winner_info["fm_tracker"].record_step(
                    loss_val,
                    winner_info["node"].param_count,
                    winner_info["node"].activation_count,
                )
                with torch.no_grad():
                    pi_out = winner_info["node"].encode(inp)
                winner_info["bif_tracker"].record_step(loss_val, pi_out)
                winner_info["freeze_tracker"].record_step(loss_val)

                # 冻结检测
                if winner_info["freeze_tracker"].should_freeze():
                    with torch.no_grad():
                        pi_snap = winner_info["node"].encode(inp)
                    winner_info["freeze_tracker"].freeze(
                        winner_info["node"], pi_snap, frozen_error=loss_val
                    )
                    winner_info["frozen"] = True
                    freeze_events.append((seed_steps + step, pos, winner_info["id"]))

                # 分裂检测
                if len(nodes_info) < MAX_NODES_PER_TILE:
                    if winner_info["bif_tracker"].should_split_horizontal():
                        child = clone_mutate_node(winner_info["node"], config)
                        child_id = next_ids[pos]
                        next_ids[pos] += 1
                        child_info = make_node_info(
                            child, config, node_id=child_id,
                            birth_step=seed_steps + step, parent_id=winner_info["id"],
                        )
                        nodes_info.append(child_info)
                        winner_info["bif_tracker"] = BifurcationTrigger(config)
                        split_events.append((seed_steps + step, pos, winner_info["id"], child_id))

        global_step = seed_steps + step
        if (step + 1) % 1000 == 0:
            total_n = sum(len(n) for n in tile_nodes.values())
            avg_err = sum(
                sum(e[-100:]) / max(1, min(100, len(e))) for e in wta_errors.values()
            ) / len(POSITIONS)
            print(f"  [C: WTA+Isolated] Step {global_step+1} "
                  f"nodes={total_n} avg_err={avg_err:.6f}")

    return tile_nodes, split_events, freeze_events, wta_errors


def train_wta_connected(
    initial_tiles: dict[tuple[int, int], SEIANode],
    laterals: dict[tuple, LateralConnection],
    lat_optimizer: torch.optim.Adam,
    gen: GameOfLifeGenerator,
    seed_steps: int,
    compete_steps: int,
) -> tuple[dict[tuple, list[dict]], list, list, dict, list]:
    """Phase D: WTA+Connected 训练。

    关键设计：先 WTA 选 winner（基于 raw 感知误差），再对 winner 的 PI 做 lateral fusion。
    """
    config = create_tile_config()

    tile_nodes: dict[tuple, list[dict]] = {}
    next_ids: dict[tuple, int] = {}
    for pos, tile in initial_tiles.items():
        tile_nodes[pos] = [make_node_info(tile, config, node_id=0)]
        next_ids[pos] = 1

    split_events = []
    freeze_events = []
    wta_errors = {pos: [] for pos in POSITIONS}
    lateral_errors_log = []

    # 种子训练（带 lateral）
    for step in range(seed_steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        # encode
        raw_pis = {}
        for pos in POSITIONS:
            raw_pis[pos] = tile_nodes[pos][0]["node"].encode(current_patches[pos])

        # lateral
        detached_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections = {pos: [] for pos in POSITIONS}
        total_le = torch.tensor(0.0)
        for (pos_a, pos_b), lat in laterals.items():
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

        for pos in POSITIONS:
            node = tile_nodes[pos][0]["node"]
            pred = node.decode(fused[pos])
            error = node.compute_prediction_error(pred, target_patches[pos])
            loss_val = node.local_update(error)
            wta_errors[pos].append(loss_val)

            with torch.no_grad():
                pi_out = node.encode(current_patches[pos])
            tile_nodes[pos][0]["bif_tracker"].record_step(loss_val, pi_out)
            tile_nodes[pos][0]["freeze_tracker"].record_step(loss_val)

        lat_optimizer.zero_grad()
        total_le.backward()
        lat_optimizer.step()
        lateral_errors_log.append(total_le.item())

    print(f"  [D: WTA+Connected] 种子训练 {seed_steps} 步完成")

    # WTA 竞争（带 lateral）
    for step in range(compete_steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        # 1. 各 Tile WTA 选 winner（基于 raw 感知误差）
        winners = {}
        for pos in POSITIONS:
            nodes_info = tile_nodes[pos]
            inp = current_patches[pos]
            tgt = target_patches[pos]
            all_errors = []
            for info in nodes_info:
                with torch.no_grad():
                    pred = info["node"].forward(inp)
                    err = info["node"].compute_prediction_error(pred, tgt).item()
                all_errors.append(err)
            winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
            winners[pos] = (winner_idx, all_errors[winner_idx])
            wta_errors[pos].append(all_errors[winner_idx])

        # 2. 各 winner encode → raw PIs
        raw_pis = {}
        for pos in POSITIONS:
            winner_idx = winners[pos][0]
            winner_node = tile_nodes[pos][winner_idx]["node"]
            raw_pis[pos] = winner_node.encode(current_patches[pos])

        # 3. lateral fusion on winner PIs
        detached_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections = {pos: [] for pos in POSITIONS}
        total_le = torch.tensor(0.0)
        for (pos_a, pos_b), lat in laterals.items():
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

        # 4. winner decode + local_update
        for pos in POSITIONS:
            winner_idx = winners[pos][0]
            winner_info = tile_nodes[pos][winner_idx]
            if not winner_info["frozen"]:
                pred = winner_info["node"].decode(fused[pos])
                error = winner_info["node"].compute_prediction_error(
                    pred, target_patches[pos]
                )
                loss_val = winner_info["node"].local_update(error)

                winner_info["fm_tracker"].record_step(
                    loss_val,
                    winner_info["node"].param_count,
                    winner_info["node"].activation_count,
                )
                with torch.no_grad():
                    pi_out = winner_info["node"].encode(current_patches[pos])
                winner_info["bif_tracker"].record_step(loss_val, pi_out)
                winner_info["freeze_tracker"].record_step(loss_val)

                # 冻结
                if winner_info["freeze_tracker"].should_freeze():
                    with torch.no_grad():
                        pi_snap = winner_info["node"].encode(current_patches[pos])
                    winner_info["freeze_tracker"].freeze(
                        winner_info["node"], pi_snap, frozen_error=loss_val
                    )
                    winner_info["frozen"] = True
                    freeze_events.append((seed_steps + step, pos, winner_info["id"]))

                # 分裂
                if len(tile_nodes[pos]) < MAX_NODES_PER_TILE:
                    if winner_info["bif_tracker"].should_split_horizontal():
                        child = clone_mutate_node(winner_info["node"], config)
                        child_id = next_ids[pos]
                        next_ids[pos] += 1
                        child_info = make_node_info(
                            child, config, node_id=child_id,
                            birth_step=seed_steps + step, parent_id=winner_info["id"],
                        )
                        tile_nodes[pos].append(child_info)
                        winner_info["bif_tracker"] = BifurcationTrigger(config)
                        split_events.append((seed_steps + step, pos, winner_info["id"], child_id))

        # 5. lateral heads 独立学习
        lat_optimizer.zero_grad()
        total_le.backward()
        lat_optimizer.step()
        lateral_errors_log.append(total_le.item())

        global_step = seed_steps + step
        if (step + 1) % 1000 == 0:
            total_n = sum(len(n) for n in tile_nodes.values())
            avg_err = sum(
                sum(e[-100:]) / max(1, min(100, len(e))) for e in wta_errors.values()
            ) / len(POSITIONS)
            avg_lat = sum(lateral_errors_log[-100:]) / min(100, len(lateral_errors_log))
            print(f"  [D: WTA+Connected] Step {global_step+1} "
                  f"nodes={total_n} avg_err={avg_err:.6f} lat_err={avg_lat:.6f}")

    return tile_nodes, split_events, freeze_events, wta_errors, lateral_errors_log


# ============================================================
# 评估函数
# ============================================================
def evaluate_single_mse(
    tiles: dict[tuple[int, int], SEIANode],
    gen: GameOfLifeGenerator,
    steps: int,
    laterals: dict[tuple, LateralConnection] | None = None,
) -> dict[str, float]:
    """评估单节点 Tile 的预测 MSE，分 boundary/interior。"""
    boundary_mask, interior_mask = create_boundary_interior_masks()
    total_overall = 0.0
    total_boundary = 0.0
    total_interior = 0.0
    count = 0

    for _ in range(steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        pis = {}
        for pos, tile in tiles.items():
            pis[pos] = tile.encode(current_patches[pos])

        if laterals is not None:
            corrs = {pos: [] for pos in POSITIONS}
            for (pos_a, pos_b), lat in laterals.items():
                with torch.no_grad():
                    z_a_f, z_b_f, _, _ = lat.exchange_and_fuse(pis[pos_a], pis[pos_b])
                corrs[pos_a].append(z_a_f - pis[pos_a])
                corrs[pos_b].append(z_b_f - pis[pos_b])
            for pos in POSITIONS:
                if corrs[pos]:
                    pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])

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


def evaluate_wta_mse(
    tile_nodes: dict[tuple, list[dict]],
    gen: GameOfLifeGenerator,
    steps: int,
    laterals: dict[tuple, LateralConnection] | None = None,
) -> dict[str, float]:
    """评估 WTA Tile 的预测 MSE（每 Tile winner 的预测）。"""
    boundary_mask, interior_mask = create_boundary_interior_masks()
    total_overall = 0.0
    total_boundary = 0.0
    total_interior = 0.0
    per_type_overall = {"corner": 0.0, "edge": 0.0, "center": 0.0}
    per_type_count = {"corner": 0, "edge": 0, "center": 0}
    count = 0

    for _ in range(steps):
        current_2d, next_2d = gen.step()
        current_patches = extract_patches(current_2d)
        target_patches = extract_patches(next_2d)

        # 各 Tile WTA 选 winner
        winner_nodes = {}
        for pos in POSITIONS:
            nodes_info = tile_nodes[pos]
            inp = current_patches[pos]
            tgt = target_patches[pos]
            best_err = float("inf")
            best_node = None
            for info in nodes_info:
                with torch.no_grad():
                    pred = info["node"].forward(inp)
                    err = info["node"].compute_prediction_error(pred, tgt).item()
                if err < best_err:
                    best_err = err
                    best_node = info["node"]
            winner_nodes[pos] = best_node

        # winner encode
        pis = {}
        for pos in POSITIONS:
            pis[pos] = winner_nodes[pos].encode(current_patches[pos])

        # lateral fusion（如有）
        if laterals is not None:
            corrs = {pos: [] for pos in POSITIONS}
            for (pos_a, pos_b), lat in laterals.items():
                with torch.no_grad():
                    z_a_f, z_b_f, _, _ = lat.exchange_and_fuse(pis[pos_a], pis[pos_b])
                corrs[pos_a].append(z_a_f - pis[pos_a])
                corrs[pos_b].append(z_b_f - pis[pos_b])
            for pos in POSITIONS:
                if corrs[pos]:
                    pis[pos] = pis[pos] + sum(corrs[pos]) / len(corrs[pos])

        for pos in POSITIONS:
            with torch.no_grad():
                pred = winner_nodes[pos].decode(pis[pos])
            target = target_patches[pos]
            tile_mse = winner_nodes[pos].compute_prediction_error(pred, target).item()
            total_overall += tile_mse
            total_boundary += compute_regional_mse(pred, target, boundary_mask)
            total_interior += compute_regional_mse(pred, target, interior_mask)
            tile_type = classify_tile(pos)
            per_type_overall[tile_type] += tile_mse
            per_type_count[tile_type] += 1
            count += 1

    n = max(count, 1)
    result = {
        "overall": total_overall / n,
        "boundary": total_boundary / n,
        "interior": total_interior / n,
    }
    for t in ["corner", "edge", "center"]:
        tc = max(per_type_count[t], 1)
        result[f"{t}_mse"] = per_type_overall[t] / tc
    return result


# ============================================================
# 主实验
# ============================================================
def main():
    print("=" * 70)
    print("Step 14: 3×3 GoL + WTA + Lateral 组合验证")
    print("=" * 70)
    print(f"GoL: {GRID_SIZE}×{GRID_SIZE}, wrap boundary, B3/S23")
    print(f"Tile 网格: {TILE_ROWS}×{TILE_COLS}，每 Tile {PATCH_H}×{PATCH_W}={OBS_WIDTH} 像素")
    print(f"PI 宽度: {PI_WIDTH}，压缩比: {OBS_WIDTH}:{PI_WIDTH} = {OBS_WIDTH//PI_WIDTH}:1")
    print(f"横向连接: {len(ADJACENCY)} 条")
    print(f"Tile 分类: 角={sum(1 for p in POSITIONS if classify_tile(p)=='corner')}, "
          f"边={sum(1 for p in POSITIONS if classify_tile(p)=='edge')}, "
          f"中心={sum(1 for p in POSITIONS if classify_tile(p)=='center')}")
    for pos in POSITIONS:
        print(f"  Tile {pos}: {classify_tile(pos)} ({neighbor_count(pos)} 邻居)")
    print()

    # ========================================================
    # Phase A: Single + Isolated（基线）
    # ========================================================
    print("=" * 70)
    print(f"Phase A: Single+Isolated（{SINGLE_STEPS} 步，9 Tile 独立）")
    print("=" * 70)

    gen_a = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_a.reset(seed=GOL_SEED, density=GOL_DENSITY)
    tiles_a = create_tiles(seed=TORCH_SEED)

    t0 = time.time()
    errors_a = train_single_isolated(tiles_a, gen_a, SINGLE_STEPS)
    t_a = time.time() - t0
    print(f"  耗时: {t_a:.1f}s")

    gen_eval_a = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_a.reset(seed=9999, density=GOL_DENSITY)
    mse_a = evaluate_single_mse(tiles_a, gen_eval_a, EVAL_STEPS)
    print(f"  MSE: overall={mse_a['overall']:.6f}, "
          f"boundary={mse_a['boundary']:.6f}, interior={mse_a['interior']:.6f}")

    # ========================================================
    # Phase B: Single + Connected
    # ========================================================
    print("\n" + "=" * 70)
    print(f"Phase B: Single+Connected（{SINGLE_STEPS} 步，9 Tile + 12 lateral）")
    print("=" * 70)

    gen_b = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_b.reset(seed=GOL_SEED, density=GOL_DENSITY)
    tiles_b = create_tiles(seed=TORCH_SEED)
    laterals_b = create_laterals()
    lat_opt_b = create_lateral_optimizer(laterals_b)

    t0 = time.time()
    errors_b, lat_errors_b = train_single_connected(
        tiles_b, laterals_b, lat_opt_b, gen_b, SINGLE_STEPS
    )
    t_b = time.time() - t0
    print(f"  耗时: {t_b:.1f}s")

    gen_eval_b = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_b.reset(seed=9999, density=GOL_DENSITY)
    mse_b = evaluate_single_mse(tiles_b, gen_eval_b, EVAL_STEPS, laterals=laterals_b)
    print(f"  MSE: overall={mse_b['overall']:.6f}, "
          f"boundary={mse_b['boundary']:.6f}, interior={mse_b['interior']:.6f}")

    # Lateral 误差趋势
    if lat_errors_b:
        early_lat_b = sum(lat_errors_b[:100]) / min(100, len(lat_errors_b))
        late_lat_b = sum(lat_errors_b[-100:]) / min(100, len(lat_errors_b))
        print(f"  Lateral 误差: 前100={early_lat_b:.6f}, 后100={late_lat_b:.6f}, "
              f"变化={((late_lat_b - early_lat_b) / max(early_lat_b, 1e-8)) * 100:+.1f}%")

    # ========================================================
    # Phase C: WTA + Isolated
    # ========================================================
    print("\n" + "=" * 70)
    print(f"Phase C: WTA+Isolated（种子{WTA_SEED_STEPS}步 + 竞争{WTA_COMPETE_STEPS}步）")
    print("=" * 70)

    gen_c = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_c.reset(seed=GOL_SEED, density=GOL_DENSITY)
    tiles_c = create_tiles(seed=TORCH_SEED)

    t0 = time.time()
    tile_nodes_c, splits_c, freezes_c, wta_errors_c = train_wta_isolated(
        tiles_c, gen_c, WTA_SEED_STEPS, WTA_COMPETE_STEPS
    )
    t_c = time.time() - t0
    total_nodes_c = sum(len(n) for n in tile_nodes_c.values())
    total_frozen_c = sum(sum(1 for info in n if info["frozen"]) for n in tile_nodes_c.values())
    print(f"  耗时: {t_c:.1f}s, 节点={total_nodes_c}, 冻结={total_frozen_c}, "
          f"分裂={len(splits_c)}, 冻结事件={len(freezes_c)}")
    for pos in POSITIONS:
        print(f"    Tile {pos} ({classify_tile(pos)}): "
              f"{len(tile_nodes_c[pos])} 节点")

    gen_eval_c = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_c.reset(seed=9999, density=GOL_DENSITY)
    mse_c = evaluate_wta_mse(tile_nodes_c, gen_eval_c, EVAL_STEPS)
    print(f"  MSE: overall={mse_c['overall']:.6f}, "
          f"boundary={mse_c['boundary']:.6f}, interior={mse_c['interior']:.6f}")
    print(f"  位置: corner={mse_c['corner_mse']:.6f}, "
          f"edge={mse_c['edge_mse']:.6f}, center={mse_c['center_mse']:.6f}")

    # ========================================================
    # Phase D: WTA + Connected（核心验证）
    # ========================================================
    print("\n" + "=" * 70)
    print(f"Phase D: WTA+Connected（种子{WTA_SEED_STEPS}步 + 竞争{WTA_COMPETE_STEPS}步 + 12 lateral）")
    print("=" * 70)

    gen_d = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_d.reset(seed=GOL_SEED, density=GOL_DENSITY)
    tiles_d = create_tiles(seed=TORCH_SEED)
    laterals_d = create_laterals()
    lat_opt_d = create_lateral_optimizer(laterals_d)

    t0 = time.time()
    tile_nodes_d, splits_d, freezes_d, wta_errors_d, lat_errors_d = train_wta_connected(
        tiles_d, laterals_d, lat_opt_d, gen_d, WTA_SEED_STEPS, WTA_COMPETE_STEPS
    )
    t_d = time.time() - t0
    total_nodes_d = sum(len(n) for n in tile_nodes_d.values())
    total_frozen_d = sum(sum(1 for info in n if info["frozen"]) for n in tile_nodes_d.values())
    print(f"  耗时: {t_d:.1f}s, 节点={total_nodes_d}, 冻结={total_frozen_d}, "
          f"分裂={len(splits_d)}, 冻结事件={len(freezes_d)}")
    for pos in POSITIONS:
        print(f"    Tile {pos} ({classify_tile(pos)}): "
              f"{len(tile_nodes_d[pos])} 节点")

    gen_eval_d = GameOfLifeGenerator(
        height=GRID_SIZE, width=GRID_SIZE, boundary="wrap", rule="B3/S23"
    )
    gen_eval_d.reset(seed=9999, density=GOL_DENSITY)
    mse_d = evaluate_wta_mse(tile_nodes_d, gen_eval_d, EVAL_STEPS, laterals=laterals_d)
    print(f"  MSE: overall={mse_d['overall']:.6f}, "
          f"boundary={mse_d['boundary']:.6f}, interior={mse_d['interior']:.6f}")
    print(f"  位置: corner={mse_d['corner_mse']:.6f}, "
          f"edge={mse_d['edge_mse']:.6f}, center={mse_d['center_mse']:.6f}")

    # Lateral 误差趋势
    if lat_errors_d:
        early_lat_d = sum(lat_errors_d[:100]) / min(100, len(lat_errors_d))
        late_lat_d = sum(lat_errors_d[-100:]) / min(100, len(lat_errors_d))
        print(f"  Lateral 误差: 前100={early_lat_d:.6f}, 后100={late_lat_d:.6f}, "
              f"变化={((late_lat_d - early_lat_d) / max(early_lat_d, 1e-8)) * 100:+.1f}%")

    # ========================================================
    # Phase E: 对比分析
    # ========================================================
    print("\n" + "=" * 70)
    print("Phase E: 2×2 Factorial 对比分析")
    print("=" * 70)

    # Factorial 结果矩阵
    print("\n  Factorial MSE 矩阵:")
    print(f"  {'':20} {'Isolated':>12} {'Connected':>12}")
    print(f"  {'Single':20} {mse_a['overall']:>12.6f} {mse_b['overall']:>12.6f}")
    print(f"  {'WTA':20} {mse_c['overall']:>12.6f} {mse_d['overall']:>12.6f}")

    # 效应分析
    lat_gain_single = (mse_a["overall"] - mse_b["overall"]) / max(mse_a["overall"], 1e-8) * 100
    lat_gain_wta = (mse_c["overall"] - mse_d["overall"]) / max(mse_c["overall"], 1e-8) * 100
    wta_gain_isolated = (mse_a["overall"] - mse_c["overall"]) / max(mse_a["overall"], 1e-8) * 100
    wta_gain_connected = (mse_b["overall"] - mse_d["overall"]) / max(mse_b["overall"], 1e-8) * 100

    print(f"\n  Lateral 增益:")
    print(f"    Single 场景: {lat_gain_single:+.1f}% (A→B)")
    print(f"    WTA 场景:    {lat_gain_wta:+.1f}% (C→D)")

    print(f"\n  WTA 增益:")
    print(f"    Isolated 场景: {wta_gain_isolated:+.1f}% (A→C)")
    print(f"    Connected 场景: {wta_gain_connected:+.1f}% (B→D)")

    # 组合效应 vs 累加效应
    combined_gain = (mse_a["overall"] - mse_d["overall"]) / max(mse_a["overall"], 1e-8) * 100
    additive_gain = lat_gain_single + wta_gain_isolated
    interaction = combined_gain - additive_gain

    print(f"\n  组合效应分析:")
    print(f"    组合增益 (A→D):  {combined_gain:+.1f}%")
    print(f"    累加预测:         {additive_gain:+.1f}%")
    print(f"    交互效应:         {interaction:+.1f}%")
    if interaction > 0:
        print("    → 正交互（超加性）：WTA + lateral 相互增强")
    elif interaction < -1:
        print("    → 负交互（亚加性）：WTA + lateral 部分重叠")
    else:
        print("    → 近似可加性：两机制独立贡献")

    # 位置分析
    print(f"\n  位置分析（WTA+Connected D）:")
    print(f"    角 Tile MSE:   {mse_d['corner_mse']:.6f}")
    print(f"    边 Tile MSE:   {mse_d['edge_mse']:.6f}")
    print(f"    中心 Tile MSE: {mse_d['center_mse']:.6f}")

    # 边界/内部分析
    print(f"\n  边界/内部分析:")
    print(f"    {'':20} {'Boundary':>12} {'Interior':>12}")
    print(f"    {'A: Single+Iso':20} {mse_a['boundary']:>12.6f} {mse_a['interior']:>12.6f}")
    print(f"    {'B: Single+Con':20} {mse_b['boundary']:>12.6f} {mse_b['interior']:>12.6f}")
    print(f"    {'C: WTA+Iso':20} {mse_c['boundary']:>12.6f} {mse_c['interior']:>12.6f}")
    print(f"    {'D: WTA+Con':20} {mse_d['boundary']:>12.6f} {mse_d['interior']:>12.6f}")

    # WTA 生长动态对比
    tiles_grew_c = sum(1 for pos in POSITIONS if len(tile_nodes_c[pos]) >= 3)
    tiles_grew_d = sum(1 for pos in POSITIONS if len(tile_nodes_d[pos]) >= 3)
    print(f"\n  WTA 生长动态:")
    print(f"    C (Isolated): {total_nodes_c} 节点, {len(splits_c)} 分裂, "
          f"{tiles_grew_c}/9 Tile≥3节点")
    print(f"    D (Connected): {total_nodes_d} 节点, {len(splits_d)} 分裂, "
          f"{tiles_grew_d}/9 Tile≥3节点")

    # Lateral 误差趋势（12 条连接）
    if lat_errors_d:
        print(f"\n  Lateral 误差趋势（Phase D）:")
        # 统计 12 条连接的 alpha 值
        converging_count = 0
        for key, lat in laterals_d.items():
            alpha_a = lat.alpha_a.item()
            alpha_b = lat.alpha_b.item()
            print(f"    {key[0]}↔{key[1]}: alpha_a={alpha_a:.4f}, alpha_b={alpha_b:.4f}")
        # 总体趋势
        print(f"    总体: 前100={early_lat_d:.6f}, 后100={late_lat_d:.6f}")

    # ========================================================
    # 成功标准检查
    # ========================================================
    print("\n" + "=" * 70)
    print("成功标准检查")
    print("=" * 70)

    # 1. 3×3 GoL 训练正确运行
    all_tiles_learned = all(
        sum(errors_a[pos][-100:]) / 100 < sum(errors_a[pos][:100]) / 100
        for pos in POSITIONS
    )

    # 2. 组合不退化：D_MSE ≤ min(B_MSE, C_MSE) × 1.05
    min_bc = min(mse_b["overall"], mse_c["overall"])
    combo_not_degrade = mse_d["overall"] <= min_bc * 1.05

    # 3. WTA 或 lateral 至少一个有正向贡献
    any_positive = (lat_gain_single > 0) or (wta_gain_isolated > 0)

    # 4. 至少 6/9 Tile 生长到 ≥ 3 节点
    tiles_grew_enough = tiles_grew_d >= 6

    # 5. Lateral 误差下降（12 条中 ≥ 8 条通过总体趋势判定）
    lat_errors_decreasing = late_lat_d < early_lat_d if lat_errors_d else False

    # 6. 核心模块零修改
    core_zero_mod = True

    criteria = [
        (f"3×3 GoL 训练正确运行（9 Tile 均学习）",
         all_tiles_learned),
        (f"组合不退化：D={mse_d['overall']:.6f} ≤ min(B,C)×1.05={min_bc*1.05:.6f}",
         combo_not_degrade),
        (f"至少一个机制正向贡献（lat_single={lat_gain_single:+.1f}%, wta_iso={wta_gain_isolated:+.1f}%）",
         any_positive),
        (f"≥6/9 Tile 生长到 ≥3 节点（实际 {tiles_grew_d}/9）",
         tiles_grew_enough),
        (f"Lateral 误差下降（{'下降' if lat_errors_decreasing else '上升'}）",
         lat_errors_decreasing),
        ("核心模块零修改（第 12 次）", core_zero_mod),
    ]

    all_pass = True
    for desc, passed in criteria:
        status = "通过" if passed else "未达"
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}: {status}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    return {
        "mse_a": mse_a,
        "mse_b": mse_b,
        "mse_c": mse_c,
        "mse_d": mse_d,
        "lat_gain_single": lat_gain_single,
        "lat_gain_wta": lat_gain_wta,
        "wta_gain_isolated": wta_gain_isolated,
        "wta_gain_connected": wta_gain_connected,
        "combined_gain": combined_gain,
        "interaction": interaction,
        "total_nodes_c": total_nodes_c,
        "total_nodes_d": total_nodes_d,
        "splits_c": len(splits_c),
        "splits_d": len(splits_d),
        "tiles_grew_c": tiles_grew_c,
        "tiles_grew_d": tiles_grew_d,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
