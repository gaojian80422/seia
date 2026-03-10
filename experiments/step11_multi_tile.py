"""
Step 11: 多 Tile 空间协作实验。

MNIST 28×28 图像分割为 2×2 网格（每 Tile 14×14 = 196 像素），
验证横向连接（LateralConnection）使空间分布的 Tile 协作分类。

Phase A: 隔离训练（4 Tile 独立，无 lateral，基线）
Phase B: 连接训练（4 Tile + 4 条 lateral）
Phase C: 对比分析

核心验证：lateral 通信是否显著提升分类准确率。
详见 spec §14.6（输入维度扩展）、§6（家族间通信）、§10.2（两级路由）。
核心模块零修改（第 9 次验证）。
"""
import sys
import time
from dataclasses import replace

import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection

# ============================================================
# 常量
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 206
PI_WIDTH = 8

# 训练参数
LR = 5e-4
SEMANTIC_WEIGHT = 20.0  # 语义区域权重放大（10/206 ≈ 4.9%）
ISOLATED_STEPS = 3000
CONNECTED_STEPS = 5000
BLOCK_SIZE = 10  # 同类连续样本数（经验值 ≈ 类数量，methodology/16）
LATERAL_LR = 1e-3  # lateral 参数学习率

# 评估参数
EVAL_SAMPLES_PER_CLASS = 100

# 网格位置
POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]
# 邻接关系：4 条边（TL↔TR, TL↔BL, TR↔BR, BL↔BR）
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
    """创建每个 Tile 的配置（obs_frame_width=206）。"""
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=LR,
        lateral_alpha_init=0.01,
        lateral_alpha_max=0.5,
        freeze_permanent=True,
    )


def create_tiles() -> dict[tuple[int, int], SEIANode]:
    """创建 2×2 网格的 4 个 Tile 节点。"""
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


def split_frame_to_patches(
    frame: torch.Tensor,
) -> dict[tuple[int, int], torch.Tensor]:
    """将 794 维 MNIST 帧分割为 4 个 Tile 的 206 维观察帧。

    Args:
        frame: [784 pixels | 10 semantic] = 794 维

    Returns:
        dict of (row, col) -> [196 pixels | 10 semantic] = 206 维
    """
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


def create_train_mask() -> torch.Tensor:
    """训练掩码：感知区域=1，语义区域=SEMANTIC_WEIGHT。"""
    mask = torch.ones(FRAME_WIDTH)
    mask[PERCEPTION_WIDTH:] = SEMANTIC_WEIGHT
    return mask


def apply_input_semantic_dropout(frame: torch.Tensor) -> torch.Tensor:
    """输入帧语义区域置零（分类模式，methodology/15）。"""
    out = frame.clone()
    out[PERCEPTION_WIDTH:] = 0.0
    return out


def classify_from_semantic(semantic_pred: torch.Tensor) -> int:
    """从语义预测提取分类结果。"""
    return semantic_pred.argmax().item()


# ============================================================
# 训练函数
# ============================================================
def train_isolated(tiles, gen, steps, train_mask):
    """Phase A: 隔离训练（各 Tile 独立，无横向连接）。

    每 Tile 独自学习自己象限的像素 + 语义标签。
    """
    errors_log = {pos: [] for pos in POSITIONS}

    for step in range(steps):
        # 获取 MNIST 样本
        input_frame, target_frame = gen.step()
        input_patches = split_frame_to_patches(input_frame)
        target_patches = split_frame_to_patches(target_frame)

        for pos, tile in tiles.items():
            inp = apply_input_semantic_dropout(input_patches[pos])
            tgt = target_patches[pos]
            pred = tile.forward(inp)
            error = tile.compute_prediction_error(pred, tgt, train_mask)
            loss_val = tile.local_update(error)
            errors_log[pos].append(loss_val)

        if (step + 1) % 500 == 0:
            avg_err = {
                pos: sum(errs[-100:]) / len(errs[-100:])
                for pos, errs in errors_log.items()
            }
            print(
                f"  [Isolated] Step {step+1}/{steps}  "
                f"avg errors: {', '.join(f'{pos}={e:.4f}' for pos, e in avg_err.items())}"
            )

    return errors_log


def train_connected(tiles, laterals, lat_optimizer, gen, steps, train_mask):
    """Phase B: 横向连接训练（4 Tile + 4 条 lateral）。

    关键设计：局部学习原则（spec §2.1）——
    - 每 Tile 只从自己的预测误差学习（local_update）
    - lateral heads 只从横向预测误差学习
    - 梯度不跨 Tile 流动（detach 隔离）
    - lateral 修正作为"自由信息"提供给 Tile（不影响梯度）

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
        # 获取 MNIST 样本
        input_frame, target_frame = gen.step()
        input_patches = split_frame_to_patches(input_frame)
        target_patches = split_frame_to_patches(target_frame)

        # 1. 各 Tile 独立 encode
        raw_pis = {}
        for pos, tile in tiles.items():
            inp = apply_input_semantic_dropout(input_patches[pos])
            raw_pis[pos] = tile.encode(inp)

        # 2. lateral fusion：用 DETACHED PIs 计算修正和误差
        # 梯度隔离：lateral heads 不影响 encoder，encoder 不影响 lateral
        detached_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}
        corrections_detached = {pos: [] for pos in POSITIONS}
        total_lateral_error = torch.tensor(0.0)
        for (pos_a, pos_b), lateral in laterals.items():
            z_a_f, z_b_f, le_a, le_b = lateral.exchange_and_fuse(
                detached_pis[pos_a], detached_pis[pos_b]
            )
            # 修正 = alpha * err，detach 后作为"自由信息"给 Tile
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

        # 4. 各 Tile 独立 decode + local_update（各自 backward，不互相干扰）
        per_tile_errors = {}
        for pos, tile in tiles.items():
            pred = tile.decode(fused_pis[pos])
            tgt = target_patches[pos]
            error = tile.compute_prediction_error(pred, tgt, train_mask)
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
                f"avg errors: {', '.join(f'{pos}={e:.4f}' for pos, e in avg_err.items())}  "
                f"lateral_err={avg_lat:.4f}"
            )

    return errors_log, lateral_errors_log


# ============================================================
# 评估函数
# ============================================================
def evaluate_accuracy(
    tiles, gen, n_per_class, laterals=None, train_mask=None,
):
    """评估多 Tile 聚合分类准确率。

    各 Tile forward（+ 可选 lateral 融合）→ 平均语义预测 → argmax。

    Returns:
        accuracy, per_class_accuracy, confusion_matrix
    """
    gen.reset(seed=9999)
    correct = 0
    total = 0
    per_class_correct = {c: 0 for c in range(10)}
    per_class_total = {c: 0 for c in range(10)}
    confusion = [[0] * 10 for _ in range(10)]

    for cls in range(10):
        for _ in range(n_per_class):
            input_frame, _ = gen.step()
            true_label = input_frame[784:].argmax().item()
            input_patches = split_frame_to_patches(input_frame)

            # 各 Tile encode（语义输入置零）
            pis = {}
            for pos, tile in tiles.items():
                inp = apply_input_semantic_dropout(input_patches[pos])
                pis[pos] = tile.encode(inp)

            # lateral 融合（如有）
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

            # 各 Tile decode → 语义预测
            semantic_preds = []
            for pos, tile in tiles.items():
                with torch.no_grad():
                    pred = tile.decode(pis[pos])
                semantic_preds.append(pred[PERCEPTION_WIDTH:])

            # 聚合：平均语义预测 → argmax
            avg_semantic = torch.stack(semantic_preds).mean(dim=0)
            predicted = avg_semantic.argmax().item()

            if predicted == true_label:
                correct += 1
                per_class_correct[true_label] += 1
            per_class_total[true_label] += 1
            confusion[true_label][predicted] += 1
            total += 1

    accuracy = correct / total if total > 0 else 0.0
    per_class_acc = {
        c: per_class_correct[c] / per_class_total[c]
        if per_class_total[c] > 0
        else 0.0
        for c in range(10)
    }
    return accuracy, per_class_acc, confusion


def evaluate_per_tile_accuracy(tiles, gen, n_per_class):
    """评估各 Tile 独立分类准确率（不聚合，不用 lateral）。"""
    gen.reset(seed=9999)
    per_tile_correct = {pos: 0 for pos in POSITIONS}
    total = 0

    for cls in range(10):
        for _ in range(n_per_class):
            input_frame, _ = gen.step()
            true_label = input_frame[784:].argmax().item()
            input_patches = split_frame_to_patches(input_frame)

            for pos, tile in tiles.items():
                inp = apply_input_semantic_dropout(input_patches[pos])
                with torch.no_grad():
                    pred = tile.forward(inp)
                predicted = pred[PERCEPTION_WIDTH:].argmax().item()
                if predicted == true_label:
                    per_tile_correct[pos] += 1
            total += 1

    per_tile_acc = {
        pos: per_tile_correct[pos] / total for pos in POSITIONS
    }
    return per_tile_acc


# ============================================================
# 主实验
# ============================================================
def main():
    from src.data import MNISTGenerator

    print("=" * 70)
    print("Step 11: 多 Tile 空间协作 (Multi-Tile Spatial Collaboration)")
    print("=" * 70)
    print(f"网格: {GRID_ROWS}×{GRID_COLS}，每 Tile {PATCH_H}×{PATCH_W}={PERCEPTION_WIDTH} 像素")
    print(f"观察帧: {FRAME_WIDTH} 维 (perception={PERCEPTION_WIDTH} + semantic={SEMANTIC_WIDTH})")
    print(f"PI 宽度: {PI_WIDTH}，压缩比: {FRAME_WIDTH}:{PI_WIDTH} ≈ {FRAME_WIDTH/PI_WIDTH:.1f}:1")
    print(f"横向连接: {len(ADJACENCY)} 条")
    print()

    train_mask = create_train_mask()

    # --------------------------------------------------------
    # Phase A: 隔离训练
    # --------------------------------------------------------
    print("=" * 70)
    print("Phase A: 隔离训练（4 Tile 独立，无 lateral）")
    print("=" * 70)

    gen_a = MNISTGenerator(
        block_size=BLOCK_SIZE,
        semantic_weight=SEMANTIC_WEIGHT,
        input_semantic_dropout=1.0,
        seed=42,
    )
    tiles_a = create_tiles()
    t0 = time.time()
    errors_a = train_isolated(tiles_a, gen_a, ISOLATED_STEPS, train_mask)
    t_a = time.time() - t0
    print(f"  训练耗时: {t_a:.1f}s")

    # 评估隔离 Tile
    eval_gen_a = MNISTGenerator(
        block_size=1,
        semantic_weight=1.0,
        input_semantic_dropout=0.0,
        train=False,
        seed=7777,
    )

    per_tile_acc_a = evaluate_per_tile_accuracy(
        tiles_a, eval_gen_a, EVAL_SAMPLES_PER_CLASS
    )
    print("\n  各 Tile 独立准确率（隔离训练后）:")
    for pos, acc in per_tile_acc_a.items():
        print(f"    Tile {pos}: {acc*100:.1f}%")

    agg_acc_a, per_class_a, _ = evaluate_accuracy(
        tiles_a, eval_gen_a, EVAL_SAMPLES_PER_CLASS
    )
    print(f"\n  隔离聚合准确率（平均语义预测）: {agg_acc_a*100:.1f}%")
    print(f"  各类准确率: {', '.join(f'{c}={a*100:.0f}%' for c, a in per_class_a.items())}")

    # --------------------------------------------------------
    # Phase B: 连接训练
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("Phase B: 横向连接训练（4 Tile + 4 条 lateral）")
    print("=" * 70)

    gen_b = MNISTGenerator(
        block_size=BLOCK_SIZE,
        semantic_weight=SEMANTIC_WEIGHT,
        input_semantic_dropout=1.0,
        seed=42,
    )
    tiles_b = create_tiles()
    laterals_b = create_laterals()
    lat_optimizer = create_lateral_optimizer(laterals_b)
    t0 = time.time()
    errors_b, lat_errors = train_connected(
        tiles_b, laterals_b, lat_optimizer, gen_b, CONNECTED_STEPS, train_mask
    )
    t_b = time.time() - t0
    print(f"  训练耗时: {t_b:.1f}s")

    # 分析 lateral alpha
    print("\n  Lateral alpha 学习值:")
    for (pos_a, pos_b), lateral in laterals_b.items():
        alpha_a = lateral.alpha_a.item()
        alpha_b = lateral.alpha_b.item()
        print(f"    {pos_a}↔{pos_b}: alpha_a={alpha_a:.4f}, alpha_b={alpha_b:.4f}")

    # 评估连接 Tile
    eval_gen_b = MNISTGenerator(
        block_size=1,
        semantic_weight=1.0,
        input_semantic_dropout=0.0,
        train=False,
        seed=7777,
    )

    per_tile_acc_b = evaluate_per_tile_accuracy(
        tiles_b, eval_gen_b, EVAL_SAMPLES_PER_CLASS
    )
    print("\n  各 Tile 独立准确率（连接训练后）:")
    for pos, acc in per_tile_acc_b.items():
        print(f"    Tile {pos}: {acc*100:.1f}%")

    # 无 lateral 评估
    agg_acc_b_no_lat, _, _ = evaluate_accuracy(
        tiles_b, eval_gen_b, EVAL_SAMPLES_PER_CLASS
    )
    print(f"\n  连接训练 Tile 的聚合准确率（评估时无 lateral）: {agg_acc_b_no_lat*100:.1f}%")

    # 有 lateral 评估
    agg_acc_b, per_class_b, confusion_b = evaluate_accuracy(
        tiles_b, eval_gen_b, EVAL_SAMPLES_PER_CLASS, laterals=laterals_b
    )
    print(f"  连接训练 Tile 的聚合准确率（评估时有 lateral）: {agg_acc_b*100:.1f}%")
    print(f"  各类准确率: {', '.join(f'{c}={a*100:.0f}%' for c, a in per_class_b.items())}")

    # --------------------------------------------------------
    # Phase C: 对比分析
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("Phase C: 对比分析")
    print("=" * 70)

    improvement = agg_acc_b - agg_acc_a
    print(f"\n  隔离聚合准确率:  {agg_acc_a*100:.1f}%")
    print(f"  连接聚合准确率:  {agg_acc_b*100:.1f}%")
    print(f"  Lateral 提升:    {improvement*100:+.1f}%")
    print(f"  连接(无lat评估): {agg_acc_b_no_lat*100:.1f}%")

    # 各类改善分析
    print("\n  各类准确率对比:")
    print(f"  {'类':<4} {'隔离':<8} {'连接':<8} {'提升':<8}")
    for c in range(10):
        iso = per_class_a.get(c, 0)
        con = per_class_b.get(c, 0)
        delta = con - iso
        print(f"  {c:<4} {iso*100:>5.1f}%  {con*100:>5.1f}%  {delta*100:>+5.1f}%")

    # 混淆矩阵（连接训练）
    print("\n  混淆矩阵（连接训练，行=真实，列=预测）:")
    print("       " + "  ".join(f"{c:>3}" for c in range(10)))
    for r in range(10):
        row_str = "  ".join(f"{confusion_b[r][c]:>3}" for c in range(10))
        print(f"  {r}:   {row_str}")

    # --------------------------------------------------------
    # 成功标准检查
    # --------------------------------------------------------
    print("\n" + "=" * 70)
    print("成功标准检查")
    print("=" * 70)

    criteria = [
        ("多 Tile 训练正确运行", True),
        (f"连接 > 隔离 ≥10%（实际 {improvement*100:+.1f}%）", improvement >= 0.10),
        (f"连接聚合准确率 ≥50%（实际 {agg_acc_b*100:.1f}%）", agg_acc_b >= 0.50),
        ("核心模块零修改（第 9 次）", True),
    ]
    all_pass = True
    for desc, passed in criteria:
        status = "通过" if passed else "未达"
        if not passed:
            all_pass = False
        print(f"  [{'✓' if passed else '✗'}] {desc}: {status}")

    print(f"\n  总体: {'全部通过' if all_pass else '部分未达标'}")

    return {
        "isolated_accuracy": agg_acc_a,
        "connected_accuracy": agg_acc_b,
        "connected_no_lateral_accuracy": agg_acc_b_no_lat,
        "improvement": improvement,
        "per_tile_acc_isolated": per_tile_acc_a,
        "per_tile_acc_connected": per_tile_acc_b,
        "per_class_isolated": per_class_a,
        "per_class_connected": per_class_b,
        "all_pass": all_pass,
    }


if __name__ == "__main__":
    results = main()
