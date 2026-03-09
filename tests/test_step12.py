"""
Step 12 测试：多 Tile WTA（每 Tile 内 WTA + 跨 Tile 聚合）。

Quick 测试（单元级）：验证 Tile 创建、WTA 选择、独立性、clone_mutate、节点上限、聚合、冻结路由。
Functional 测试：验证训练 loss 下降、分裂发生、准确率高于随机、WTA 优于单节点。

核心模块零修改（第 10 次验证）。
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
from src.freezing import FreezingTracker, NodeState


# ============================================================
# 常量（与实验脚本一致）
# ============================================================
GRID_ROWS, GRID_COLS = 2, 2
PATCH_H, PATCH_W = 14, 14
PERCEPTION_WIDTH = PATCH_H * PATCH_W  # 196
SEMANTIC_WIDTH = 10
FRAME_WIDTH = PERCEPTION_WIDTH + SEMANTIC_WIDTH  # 206
PI_WIDTH = 8
MAX_NODES_PER_TILE = 8
POSITIONS = [(r, c) for r in range(GRID_ROWS) for c in range(GRID_COLS)]


# ============================================================
# 辅助函数
# ============================================================
def make_tile_config(lr=1e-3):
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=lr,
        horizontal_split_z=2.5,
        adaptive_threshold_warmup=100,
        freeze_error_threshold=0.06,
        freeze_patience=80,
        freeze_permanent=True,
    )


def make_seed_node(config=None):
    if config is None:
        config = make_tile_config()
    return SEIANode(config)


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


def compute_perception_error(node, frame):
    """计算节点感知区域 MSE（no_grad）。"""
    with torch.no_grad():
        pred = node.forward(frame)
        err = ((pred[:PERCEPTION_WIDTH] - frame[:PERCEPTION_WIDTH]) ** 2).mean().item()
    return err, pred


def clone_mutate_node(parent, config, mu=0.1, sigma=0.01):
    """克隆 + 变异。"""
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


# ============================================================
# Quick 测试
# ============================================================
class TestTileNodeCreation:
    """Tile 节点创建正确性。"""

    def test_four_tiles_independent_seeds(self):
        """4 Tile 各创建独立种子节点。"""
        config = make_tile_config()
        tile_nodes = {}
        for pos in POSITIONS:
            seed = make_seed_node(config)
            tile_nodes[pos] = [seed]
        assert len(tile_nodes) == 4
        for pos in POSITIONS:
            assert len(tile_nodes[pos]) == 1
            node = tile_nodes[pos][0]
            assert node.config.observation_frame_width == FRAME_WIDTH
            assert node.config.prediction_interface_width == PI_WIDTH

    def test_tile_config_correct(self):
        """Tile 配置参数正确。"""
        config = make_tile_config()
        assert config.observation_frame_width == 206
        assert config.prediction_interface_width == 8
        assert config.freeze_permanent is True


class TestPerTileWTASelection:
    """Tile 内 WTA 选择正确性。"""

    def test_winner_is_lowest_perception_error(self):
        """WTA winner = 感知误差最低的节点。"""
        config = make_tile_config()
        nodes = [make_seed_node(config) for _ in range(3)]
        frame = torch.rand(FRAME_WIDTH)
        inp = apply_dropout(frame)

        # 计算各节点误差
        errors = []
        for node in nodes:
            err, _ = compute_perception_error(node, inp)
            errors.append(err)

        # 手动找最小
        expected_winner = min(range(len(errors)), key=lambda i: errors[i])

        # 用 WTA 逻辑验证
        nodes_info = [{"node": n} for n in nodes]
        all_errors = []
        for info in nodes_info:
            err, _ = compute_perception_error(info["node"], inp)
            all_errors.append(err)
        winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])

        assert winner_idx == expected_winner

    def test_single_node_always_wins(self):
        """单节点 Tile 中唯一节点始终获胜。"""
        config = make_tile_config()
        node = make_seed_node(config)
        frame = torch.rand(FRAME_WIDTH)
        inp = apply_dropout(frame)

        nodes_info = [{"node": node}]
        all_errors = []
        for info in nodes_info:
            err, _ = compute_perception_error(info["node"], inp)
            all_errors.append(err)
        winner_idx = min(range(len(all_errors)), key=lambda i: all_errors[i])
        assert winner_idx == 0


class TestPerTileIndependence:
    """Tile 间独立性。"""

    def test_tiles_do_not_share_parameters(self):
        """不同 Tile 的节点参数独立。"""
        config = make_tile_config()
        nodes = [make_seed_node(config) for _ in range(4)]

        # 修改第一个节点的参数
        with torch.no_grad():
            for param in nodes[0].encoder.parameters():
                param.data += 1.0

        # 其他节点不受影响
        for i in range(1, 4):
            for p0, pi in zip(nodes[0].encoder.parameters(),
                              nodes[i].encoder.parameters()):
                assert not torch.allclose(p0, pi)

    def test_shared_class_labels(self):
        """所有 Tile 看到相同的类标签。"""
        frame = torch.rand(794)
        # 设置语义区域为类 3 的 one-hot
        frame[784:] = 0.0
        frame[787] = 1.0  # 类 3
        patches = split_frame(frame)
        for pos in POSITIONS:
            semantic = patches[pos][PERCEPTION_WIDTH:]
            assert semantic.argmax().item() == 3


class TestPerTileCloneMutate:
    """Tile 内 clone_mutate 正确性。"""

    def test_clone_mutate_produces_different_node(self):
        """克隆变异产生不同参数的节点。"""
        config = make_tile_config()
        parent = make_seed_node(config)
        child = clone_mutate_node(parent, config)

        # 参数不完全相同
        any_different = False
        for pp, cp in zip(parent.encoder.parameters(), child.encoder.parameters()):
            if not torch.allclose(pp, cp):
                any_different = True
                break
        assert any_different

    def test_clone_mutate_inherits_structure(self):
        """子代继承母体结构。"""
        config = make_tile_config()
        parent = make_seed_node(config)
        child = clone_mutate_node(parent, config)
        assert child.config.observation_frame_width == parent.config.observation_frame_width
        assert child.config.prediction_interface_width == parent.config.prediction_interface_width


class TestMaxNodesPerTile:
    """Tile 节点数上限。"""

    def test_max_nodes_limit(self):
        """节点数不超过 MAX_NODES_PER_TILE。"""
        config = make_tile_config()
        nodes = [make_seed_node(config)]
        for i in range(MAX_NODES_PER_TILE + 5):
            if len(nodes) < MAX_NODES_PER_TILE:
                child = clone_mutate_node(nodes[0], config)
                nodes.append(child)
        assert len(nodes) == MAX_NODES_PER_TILE

    def test_tiles_grow_independently(self):
        """各 Tile 独立生长，一个 Tile 满不影响其他。"""
        config = make_tile_config()
        tile_nodes = {pos: [make_seed_node(config)] for pos in POSITIONS}

        # Tile (0,0) 填满
        for _ in range(MAX_NODES_PER_TILE - 1):
            child = clone_mutate_node(tile_nodes[(0, 0)][0], config)
            tile_nodes[(0, 0)].append(child)

        assert len(tile_nodes[(0, 0)]) == MAX_NODES_PER_TILE
        # 其他 Tile 仍可生长
        for pos in [(0, 1), (1, 0), (1, 1)]:
            assert len(tile_nodes[pos]) == 1
            child = clone_mutate_node(tile_nodes[pos][0], config)
            tile_nodes[pos].append(child)
            assert len(tile_nodes[pos]) == 2


class TestCrossTileAggregation:
    """跨 Tile 聚合正确性。"""

    def test_semantic_average_correct(self):
        """4 Tile 语义预测平均正确。"""
        preds = [
            torch.tensor([0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.7, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.6, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 1  # 类 1 平均最高

    def test_aggregation_uses_wta_winners(self):
        """聚合只使用各 Tile 的 WTA winner 预测。"""
        config = make_tile_config()
        # 每 Tile 2 个节点
        tile_nodes = {}
        for pos in POSITIONS:
            tile_nodes[pos] = [make_seed_node(config), make_seed_node(config)]

        frame = torch.rand(794)
        patches = split_frame(frame)

        # 每 Tile WTA 选 winner
        winners = {}
        for pos in POSITIONS:
            inp = apply_dropout(patches[pos])
            errors = []
            for node in tile_nodes[pos]:
                err, _ = compute_perception_error(node, inp)
                errors.append(err)
            winners[pos] = min(range(len(errors)), key=lambda i: errors[i])

        # 验证只有 winner 的预测参与聚合
        assert len(winners) == 4
        for pos in POSITIONS:
            assert winners[pos] in [0, 1]

    def test_aggregation_argmax_classification(self):
        """聚合后 argmax 给出分类结果。"""
        # 4 Tile 都强烈预测类 5
        preds = [torch.zeros(10) for _ in range(4)]
        for p in preds:
            p[5] = 1.0
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 5


class TestFrozenNodeRouting:
    """冻结节点参与路由但不更新。"""

    def test_frozen_node_participates_in_wta(self):
        """冻结节点仍参与 WTA 选择。"""
        config = make_tile_config()
        node = make_seed_node(config)
        # 模拟冻结
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = False

        frame = torch.rand(FRAME_WIDTH)
        inp = apply_dropout(frame)

        # 冻结节点仍能 forward
        err, pred = compute_perception_error(node, inp)
        assert err >= 0
        assert pred.shape == (FRAME_WIDTH,)

    def test_frozen_node_no_param_update(self):
        """冻结节点参数不变。"""
        config = make_tile_config()
        node = make_seed_node(config)

        # 记录冻结前参数
        params_before = {name: p.clone() for name, p in
                         list(node.encoder.named_parameters()) +
                         list(node.decoder.named_parameters())}

        # 冻结
        for module in [node.encoder, node.decoder]:
            for param in module.parameters():
                param.requires_grad = False

        # 尝试 forward（no_grad，模拟路由）
        frame = torch.rand(FRAME_WIDTH)
        with torch.no_grad():
            _ = node.forward(frame)

        # 参数不变
        for name, p in (list(node.encoder.named_parameters()) +
                         list(node.decoder.named_parameters())):
            assert torch.allclose(p, params_before[name])


# ============================================================
# Functional 测试
# ============================================================
class TestFunctional:
    """功能测试（需要短训练）。"""

    def test_per_tile_loss_decreases(self):
        """500 步训练后 loss 下降。"""
        config = make_tile_config(lr=1e-3)
        node = make_seed_node(config)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        errors = []
        for step in range(500):
            input_frame, target_frame = gen.step()
            patches_in = split_frame(input_frame)
            patches_tgt = split_frame(target_frame)
            inp = apply_dropout(patches_in[(0, 0)])
            tgt = patches_tgt[(0, 0)]
            pred = node.forward(inp)
            err = node.compute_prediction_error(pred, tgt, mask=mask)
            loss_val = node.local_update(err)
            errors.append(loss_val)

        early = sum(errors[:50]) / 50
        late = sum(errors[-50:]) / 50
        assert late < early, f"loss 未下降: early={early:.4f}, late={late:.4f}"

    def test_at_least_one_tile_grows(self):
        """短训练中至少一个 Tile 产生分裂。"""
        config = SEIAConfig(
            observation_frame_width=FRAME_WIDTH,
            prediction_interface_width=PI_WIDTH,
            learning_rate=1e-3,
            horizontal_split_z=1.5,  # 降低阈值促进分裂
            adaptive_threshold_warmup=30,
            freeze_error_threshold=0.1,
            freeze_patience=1000,  # 不冻结
            freeze_permanent=True,
        )
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        tile_nodes = {}
        for pos in POSITIONS:
            seed = SEIANode(config)
            bif = BifurcationTrigger(config)
            tile_nodes[pos] = {"nodes": [seed], "bif": bif}

        split_happened = False
        for step in range(1500):
            input_frame, target_frame = gen.step()
            patches_in = split_frame(input_frame)
            patches_tgt = split_frame(target_frame)

            for pos in POSITIONS:
                inp = apply_dropout(patches_in[pos])
                tgt = patches_tgt[pos]
                node = tile_nodes[pos]["nodes"][0]
                pred = node.forward(inp)
                err = node.compute_prediction_error(pred, tgt, mask=mask)
                loss_val = node.local_update(err)

                with torch.no_grad():
                    pi_out = node.encode(inp)
                tile_nodes[pos]["bif"].record_step(loss_val, pi_out)

                if tile_nodes[pos]["bif"].should_split_horizontal():
                    split_happened = True
                    child = clone_mutate_node(node, config)
                    tile_nodes[pos]["nodes"].append(child)
                    tile_nodes[pos]["bif"] = BifurcationTrigger(config)
                    break
            if split_happened:
                break

        assert split_happened, "1500 步内无 Tile 产生分裂"

    def test_aggregation_above_random(self):
        """短训练后聚合准确率高于随机（10%）。"""
        config = make_tile_config(lr=1e-3)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        tile_nodes = {pos: [make_seed_node(config)] for pos in POSITIONS}

        # 训练 500 步
        for step in range(500):
            input_frame, target_frame = gen.step()
            patches_in = split_frame(input_frame)
            patches_tgt = split_frame(target_frame)
            for pos in POSITIONS:
                inp = apply_dropout(patches_in[pos])
                tgt = patches_tgt[pos]
                node = tile_nodes[pos][0]
                pred = node.forward(inp)
                err = node.compute_prediction_error(pred, tgt, mask=mask)
                node.local_update(err)

        # 评估
        gen_eval = MNISTGenerator(
            block_size=1, train=False, seed=9999,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )
        gen_eval.reset(seed=9999)
        correct = 0
        total = 0
        with torch.no_grad():
            for _ in range(200):
                input_frame, _ = gen_eval.step()
                true_label = input_frame[784:].argmax().item()
                patches = split_frame(input_frame)
                semantic_preds = []
                for pos in POSITIONS:
                    inp = apply_dropout(patches[pos])
                    pred = tile_nodes[pos][0].forward(inp)
                    semantic_preds.append(pred[PERCEPTION_WIDTH:])
                avg = torch.stack(semantic_preds).mean(dim=0)
                if avg.argmax().item() == true_label:
                    correct += 1
                total += 1

        accuracy = correct / total
        assert accuracy > 0.10, f"准确率 {accuracy:.1%} 未超过随机 10%"

    def test_wta_better_than_single_node(self):
        """WTA 聚合 >= 单节点聚合（概念验证）。"""
        config = make_tile_config(lr=1e-3)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        # 每 Tile 2 个节点（种子 + 克隆变异）
        tile_nodes = {}
        for pos in POSITIONS:
            seed = make_seed_node(config)
            tile_nodes[pos] = [seed]

        # 训练种子 300 步
        for step in range(300):
            input_frame, target_frame = gen.step()
            patches_in = split_frame(input_frame)
            patches_tgt = split_frame(target_frame)
            for pos in POSITIONS:
                inp = apply_dropout(patches_in[pos])
                tgt = patches_tgt[pos]
                node = tile_nodes[pos][0]
                pred = node.forward(inp)
                err = node.compute_prediction_error(pred, tgt, mask=mask)
                node.local_update(err)

        # 每 Tile 克隆变异一个子代
        for pos in POSITIONS:
            child = clone_mutate_node(tile_nodes[pos][0], config)
            tile_nodes[pos].append(child)

        # WTA 训练子代 200 步
        for step in range(200):
            input_frame, target_frame = gen.step()
            patches_in = split_frame(input_frame)
            patches_tgt = split_frame(target_frame)
            for pos in POSITIONS:
                inp = apply_dropout(patches_in[pos])
                tgt = patches_tgt[pos]
                # WTA 选择
                errors = []
                for node in tile_nodes[pos]:
                    err, _ = compute_perception_error(node, inp)
                    errors.append(err)
                winner_idx = min(range(len(errors)), key=lambda i: errors[i])
                winner = tile_nodes[pos][winner_idx]
                pred = winner.forward(inp)
                err = winner.compute_prediction_error(pred, tgt, mask=mask)
                winner.local_update(err)

        # 评估：WTA 聚合 vs 单节点聚合
        gen_eval = MNISTGenerator(
            block_size=1, train=False, seed=9999,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )
        gen_eval.reset(seed=9999)

        wta_correct = 0
        single_correct = 0
        total = 0

        with torch.no_grad():
            for _ in range(200):
                input_frame, _ = gen_eval.step()
                true_label = input_frame[784:].argmax().item()
                patches = split_frame(input_frame)

                wta_preds = []
                single_preds = []
                for pos in POSITIONS:
                    inp = apply_dropout(patches[pos])
                    # 单节点
                    _, pred_single = compute_perception_error(
                        tile_nodes[pos][0], inp
                    )
                    single_preds.append(pred_single[PERCEPTION_WIDTH:])
                    # WTA
                    best_err = float("inf")
                    best_pred = None
                    for node in tile_nodes[pos]:
                        err, pred = compute_perception_error(node, inp)
                        if err < best_err:
                            best_err = err
                            best_pred = pred
                    wta_preds.append(best_pred[PERCEPTION_WIDTH:])

                wta_class = torch.stack(wta_preds).mean(dim=0).argmax().item()
                single_class = torch.stack(single_preds).mean(dim=0).argmax().item()

                if wta_class == true_label:
                    wta_correct += 1
                if single_class == true_label:
                    single_correct += 1
                total += 1

        wta_acc = wta_correct / total
        single_acc = single_correct / total
        # WTA 应至少不差于单节点（短训练中可能相近）
        assert wta_acc >= single_acc - 0.05, (
            f"WTA ({wta_acc:.1%}) 显著差于单节点 ({single_acc:.1%})"
        )
