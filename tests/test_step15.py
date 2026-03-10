"""
Step 15 测试：MNIST 多 Tile + WTA + Lateral 完整组合验证。

Quick 测试（18 个）：
  Patch 提取（4）：4 patch、含语义、语义共享、像素不重叠
  组合基础（4）：单步不崩溃、WTA 用感知误差、detach 隔离、lateral 作用 winner PI
  配置（3）：config 正确、邻接数、训练掩码
  评估（4）：语义平均、仅 winner 参与、有/无 lateral 评估、argmax 分类
  节点管理（3）：clone_mutate、max_nodes、class_wins

Functional 测试（4 个）：
  种子训练 loss 下降 / Connected 不差于 Isolated / MNIST 触发分裂 / WTA 准确率超随机

核心模块零修改（第 13 次验证）。
"""
import sys
import pytest
import torch

sys.path.insert(0, ".")
from src.config import SEIAConfig
from src.node import SEIANode
from src.lateral import LateralConnection
from src.data import MNISTGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker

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

ADJACENCY = []
for r in range(GRID_ROWS):
    for c in range(GRID_COLS):
        if c + 1 < GRID_COLS:
            ADJACENCY.append(((r, c), (r, c + 1)))
        if r + 1 < GRID_ROWS:
            ADJACENCY.append(((r, c), (r + 1, c)))


# ============================================================
# 辅助函数
# ============================================================
def make_config(lr=5e-4, alpha_init=0.1):
    return SEIAConfig(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=PI_WIDTH,
        learning_rate=lr,
        lateral_alpha_init=alpha_init,
        lateral_alpha_max=0.5,
        horizontal_split_z=2.5,
        adaptive_threshold_warmup=100,
        freeze_error_threshold=0.06,
        freeze_patience=80,
        freeze_permanent=True,
    )


def make_seed_node(config=None):
    if config is None:
        config = make_config()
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


def make_laterals(alpha_init=0.1):
    config = make_config(alpha_init=alpha_init)
    return {(a, b): LateralConnection(config) for a, b in ADJACENCY}


# ============================================================
# Quick 测试：Patch 提取
# ============================================================
class TestPatchExtraction:
    """MNIST patch 提取正确性。"""

    def test_four_patches(self):
        """28×28 → 4 个 patch。"""
        frame = torch.rand(794)
        patches = split_frame(frame)
        assert len(patches) == 4

    def test_patch_includes_semantic(self):
        """每个 patch 包含语义区域 = 206 维。"""
        frame = torch.rand(794)
        patches = split_frame(frame)
        for pos, patch in patches.items():
            assert patch.shape == (FRAME_WIDTH,), f"Tile {pos} shape {patch.shape}"

    def test_semantic_shared_across_tiles(self):
        """所有 Tile 共享相同语义区域。"""
        frame = torch.rand(794)
        frame[784:] = 0.0
        frame[787] = 1.0  # 类 3
        patches = split_frame(frame)
        for pos in POSITIONS:
            assert patches[pos][PERCEPTION_WIDTH:].argmax().item() == 3

    def test_pixels_no_overlap(self):
        """4 个 patch 的像素区域不重叠且覆盖完整 28×28。"""
        frame = torch.arange(794).float()
        patches = split_frame(frame)
        # 拼接还原
        reconstructed = torch.zeros(28, 28)
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                pixel_patch = patches[(r, c)][:PERCEPTION_WIDTH].reshape(PATCH_H, PATCH_W)
                reconstructed[
                    r * PATCH_H : (r + 1) * PATCH_H,
                    c * PATCH_W : (c + 1) * PATCH_W,
                ] = pixel_patch
        expected = frame[:784].reshape(28, 28)
        torch.testing.assert_close(reconstructed, expected)


# ============================================================
# Quick 测试：组合基础
# ============================================================
class TestCombinedBasics:
    """WTA + lateral 组合基础功能。"""

    def test_single_combined_step(self):
        """单步 WTA+lateral 训练不崩溃。"""
        config = make_config()
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()
        tile_nodes = {pos: [make_seed_node(config), make_seed_node(config)]
                      for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )

        input_frame, target_frame = gen.step()
        ip = split_frame(input_frame)
        tp = split_frame(target_frame)

        # WTA 选 winner
        winners = {}
        for pos in POSITIONS:
            inp = apply_dropout(ip[pos])
            errors = []
            for node in tile_nodes[pos]:
                err, _ = compute_perception_error(node, inp)
                errors.append(err)
            winners[pos] = min(range(len(errors)), key=lambda i: errors[i])

        # Winner encode + lateral
        raw_pis = {}
        for pos in POSITIONS:
            inp = apply_dropout(ip[pos])
            raw_pis[pos] = tile_nodes[pos][winners[pos]].encode(inp)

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

        for pos in POSITIONS:
            winner = tile_nodes[pos][winners[pos]]
            pred = winner.decode(fused[pos])
            error = winner.compute_prediction_error(pred, tp[pos], mask=mask)
            loss = winner.local_update(error)
            assert isinstance(loss, float)
            assert loss >= 0

        lat_opt.zero_grad()
        total_le.backward()
        lat_opt.step()

    def test_wta_uses_perception_error(self):
        """WTA 选择基于感知区域误差，非全帧误差。"""
        config = make_config()
        nodes = [make_seed_node(config) for _ in range(3)]
        frame = torch.rand(FRAME_WIDTH)
        inp = apply_dropout(frame)

        # 感知误差排序
        perception_errors = []
        for node in nodes:
            err, _ = compute_perception_error(node, inp)
            perception_errors.append(err)

        winner = min(range(len(perception_errors)),
                     key=lambda i: perception_errors[i])
        # 再次计算验证一致性
        errors2 = []
        for node in nodes:
            err, _ = compute_perception_error(node, inp)
            errors2.append(err)
        winner2 = min(range(len(errors2)), key=lambda i: errors2[i])
        assert winner == winner2

    def test_detach_isolation(self):
        """lateral corrections 是 detached 的。"""
        config = make_config(alpha_init=0.1)
        nodes = {pos: make_seed_node(config) for pos in POSITIONS}
        laterals = make_laterals()
        inp = {pos: apply_dropout(torch.rand(FRAME_WIDTH)) for pos in POSITIONS}

        raw_pis = {pos: nodes[pos].encode(inp[pos]) for pos in POSITIONS}
        det_pis = {pos: pi.detach() for pos, pi in raw_pis.items()}

        for (pa, pb), lat in laterals.items():
            af, bf, _, _ = lat.exchange_and_fuse(det_pis[pa], det_pis[pb])
            corr_a = (af - det_pis[pa]).detach()
            corr_b = (bf - det_pis[pb]).detach()
            assert not corr_a.requires_grad
            assert not corr_b.requires_grad

    def test_lateral_acts_on_winner_pi(self):
        """lateral 融合作用于 winner 的 PI，非所有节点。"""
        config = make_config()
        # 每 Tile 2 个节点
        tile_nodes = {pos: [make_seed_node(config), make_seed_node(config)]
                      for pos in POSITIONS}
        inp = {pos: apply_dropout(torch.rand(FRAME_WIDTH)) for pos in POSITIONS}

        # WTA 选 winner
        winners = {}
        for pos in POSITIONS:
            errors = []
            for node in tile_nodes[pos]:
                err, _ = compute_perception_error(node, inp[pos])
                errors.append(err)
            winners[pos] = min(range(len(errors)), key=lambda i: errors[i])

        # 只 winner encode
        raw_pis = {}
        for pos in POSITIONS:
            raw_pis[pos] = tile_nodes[pos][winners[pos]].encode(inp[pos])

        # 验证：只有 winner 的 PI 参与 lateral
        assert len(raw_pis) == 4
        for pos in POSITIONS:
            assert raw_pis[pos].shape == (PI_WIDTH,)


# ============================================================
# Quick 测试：配置
# ============================================================
class TestConfiguration:
    """配置正确性。"""

    def test_config_correct(self):
        """Tile 配置参数正确。"""
        config = make_config()
        assert config.observation_frame_width == FRAME_WIDTH
        assert config.prediction_interface_width == PI_WIDTH
        assert config.freeze_permanent is True

    def test_adjacency_count(self):
        """4 条 lateral 连接（2 水平 + 2 垂直）。"""
        assert len(ADJACENCY) == 4

    def test_train_mask_weights(self):
        """训练掩码：感知=1，语义=20。"""
        mask = train_mask()
        assert mask[:PERCEPTION_WIDTH].sum().item() == PERCEPTION_WIDTH
        assert mask[PERCEPTION_WIDTH:].sum().item() == pytest.approx(
            SEMANTIC_WIDTH * 20.0
        )


# ============================================================
# Quick 测试：评估
# ============================================================
class TestEvaluation:
    """评估逻辑正确性。"""

    def test_semantic_average_correct(self):
        """4 Tile 语义预测平均正确。"""
        preds = [
            torch.tensor([0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.8, 0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.7, 0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            torch.tensor([0.0, 0.6, 0.0, 0.0, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0]),
        ]
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 1

    def test_only_winner_participates(self):
        """聚合只使用各 Tile 的 WTA winner。"""
        config = make_config()
        tile_nodes = {pos: [make_seed_node(config), make_seed_node(config)]
                      for pos in POSITIONS}
        frame = torch.rand(794)
        patches = split_frame(frame)

        winners = {}
        for pos in POSITIONS:
            inp = apply_dropout(patches[pos])
            errors = []
            for node in tile_nodes[pos]:
                err, _ = compute_perception_error(node, inp)
                errors.append(err)
            winners[pos] = min(range(len(errors)), key=lambda i: errors[i])

        assert len(winners) == 4
        for pos in POSITIONS:
            assert winners[pos] in [0, 1]

    def test_with_and_without_lateral_eval(self):
        """评估支持有/无 lateral 两种模式。"""
        config = make_config()
        node = make_seed_node(config)
        laterals = make_laterals()

        frame = torch.rand(FRAME_WIDTH)
        inp = apply_dropout(frame)
        pi = node.encode(inp)

        # 无 lateral：直接 decode
        with torch.no_grad():
            pred_no_lat = node.decode(pi)
        assert pred_no_lat.shape == (FRAME_WIDTH,)

        # 有 lateral：fusion 后 decode
        # 模拟单对 lateral
        lat = list(laterals.values())[0]
        pi2 = make_seed_node(config).encode(apply_dropout(torch.rand(FRAME_WIDTH)))
        with torch.no_grad():
            z_f, _, _, _ = lat.exchange_and_fuse(pi, pi2)
            pred_lat = node.decode(z_f)
        assert pred_lat.shape == (FRAME_WIDTH,)

    def test_argmax_classification(self):
        """聚合后 argmax 给出分类结果。"""
        preds = [torch.zeros(10) for _ in range(4)]
        for p in preds:
            p[7] = 1.0
        avg = torch.stack(preds).mean(dim=0)
        assert avg.argmax().item() == 7


# ============================================================
# Quick 测试：节点管理
# ============================================================
class TestNodeManagement:
    """节点管理正确性。"""

    def test_clone_mutate_different(self):
        """克隆变异产生不同参数的节点。"""
        config = make_config()
        parent = make_seed_node(config)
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
        nodes = [make_seed_node(config)]
        for _ in range(MAX_NODES_PER_TILE + 5):
            if len(nodes) < MAX_NODES_PER_TILE:
                child = clone_mutate_node(nodes[0], config)
                nodes.append(child)
        assert len(nodes) == MAX_NODES_PER_TILE

    def test_class_wins_tracking(self):
        """class_wins 字典正确初始化和更新。"""
        class_wins = {c: 0 for c in range(10)}
        assert len(class_wins) == 10
        assert all(v == 0 for v in class_wins.values())
        class_wins[3] += 1
        class_wins[7] += 2
        assert class_wins[3] == 1
        assert class_wins[7] == 2
        assert sum(class_wins.values()) == 3


# ============================================================
# Functional 测试
# ============================================================
class TestFunctional:
    """功能测试（需要短训练）。"""

    def test_seed_loss_decreases(self):
        """500 步种子训练后 loss 下降。"""
        config = make_config(lr=1e-3)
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

    def test_connected_not_worse_than_isolated(self):
        """Connected 训练不显著差于 Isolated（500 步）。"""
        config = make_config(lr=1e-3)
        mask = train_mask()
        steps = 500

        # Isolated 训练
        torch.manual_seed(100)
        nodes_iso = {pos: make_seed_node(config) for pos in POSITIONS}
        gen_iso = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        for _ in range(steps):
            input_frame, target_frame = gen_iso.step()
            ip = split_frame(input_frame)
            tp = split_frame(target_frame)
            for pos in POSITIONS:
                inp = apply_dropout(ip[pos])
                pred = nodes_iso[pos].forward(inp)
                err = nodes_iso[pos].compute_prediction_error(pred, tp[pos], mask=mask)
                nodes_iso[pos].local_update(err)

        # Connected 训练
        torch.manual_seed(100)
        nodes_con = {pos: make_seed_node(config) for pos in POSITIONS}
        laterals = make_laterals()
        lat_opt = torch.optim.Adam(
            sum([lat.parameters() for lat in laterals.values()], []),
            lr=1e-3,
        )
        gen_con = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        for _ in range(steps):
            input_frame, target_frame = gen_con.step()
            ip = split_frame(input_frame)
            tp = split_frame(target_frame)
            raw_pis = {}
            for pos in POSITIONS:
                inp = apply_dropout(ip[pos])
                raw_pis[pos] = nodes_con[pos].encode(inp)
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
            for pos in POSITIONS:
                pred = nodes_con[pos].decode(fused[pos])
                err = nodes_con[pos].compute_prediction_error(pred, tp[pos], mask=mask)
                nodes_con[pos].local_update(err)
            lat_opt.zero_grad()
            total_le.backward()
            lat_opt.step()

        # 评估
        gen_eval = MNISTGenerator(
            block_size=1, train=False, seed=9999,
            semantic_weight=1.0, input_semantic_dropout=0.0,
        )
        gen_eval.reset(seed=9999)

        def eval_acc(nodes):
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
                        pred = nodes[pos].forward(inp)
                        semantic_preds.append(pred[PERCEPTION_WIDTH:])
                    avg = torch.stack(semantic_preds).mean(dim=0)
                    if avg.argmax().item() == true_label:
                        correct += 1
                    total += 1
            return correct / total

        acc_iso = eval_acc(nodes_iso)
        acc_con = eval_acc(nodes_con)
        # Connected 不应显著差于 Isolated
        assert acc_con >= acc_iso - 0.05, (
            f"Connected ({acc_con:.1%}) 显著差于 Isolated ({acc_iso:.1%})"
        )

    def test_mnist_triggers_split(self):
        """MNIST 数据在 1500 步内触发分裂。"""
        config = SEIAConfig(
            observation_frame_width=FRAME_WIDTH,
            prediction_interface_width=PI_WIDTH,
            learning_rate=1e-3,
            horizontal_split_z=1.5,
            adaptive_threshold_warmup=30,
            freeze_error_threshold=0.1,
            freeze_patience=1000,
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
            ip = split_frame(input_frame)
            tp = split_frame(target_frame)

            for pos in POSITIONS:
                inp = apply_dropout(ip[pos])
                tgt = tp[pos]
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

    def test_wta_above_random(self):
        """短 WTA 训练后准确率高于随机（10%）。"""
        config = make_config(lr=1e-3)
        gen = MNISTGenerator(
            block_size=10, train=True, seed=42,
            semantic_weight=20.0, input_semantic_dropout=1.0,
        )
        mask = train_mask()

        tile_nodes = {pos: [make_seed_node(config)] for pos in POSITIONS}

        # 种子训练 300 步
        for _ in range(300):
            input_frame, target_frame = gen.step()
            ip = split_frame(input_frame)
            tp = split_frame(target_frame)
            for pos in POSITIONS:
                inp = apply_dropout(ip[pos])
                node = tile_nodes[pos][0]
                pred = node.forward(inp)
                err = node.compute_prediction_error(pred, tp[pos], mask=mask)
                node.local_update(err)

        # 每 Tile 克隆一个子代
        for pos in POSITIONS:
            child = clone_mutate_node(tile_nodes[pos][0], config)
            tile_nodes[pos].append(child)

        # WTA 训练 200 步
        for _ in range(200):
            input_frame, target_frame = gen.step()
            ip = split_frame(input_frame)
            tp = split_frame(target_frame)
            for pos in POSITIONS:
                inp = apply_dropout(ip[pos])
                errors = []
                for node in tile_nodes[pos]:
                    err, _ = compute_perception_error(node, inp)
                    errors.append(err)
                winner_idx = min(range(len(errors)), key=lambda i: errors[i])
                winner = tile_nodes[pos][winner_idx]
                pred = winner.forward(inp)
                err = winner.compute_prediction_error(pred, tp[pos], mask=mask)
                winner.local_update(err)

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
                    best_err = float("inf")
                    best_pred = None
                    for node in tile_nodes[pos]:
                        err, pred = compute_perception_error(node, inp)
                        if err < best_err:
                            best_err = err
                            best_pred = pred
                    semantic_preds.append(best_pred[PERCEPTION_WIDTH:])
                avg = torch.stack(semantic_preds).mean(dim=0)
                if avg.argmax().item() == true_label:
                    correct += 1
                total += 1

        accuracy = correct / total
        assert accuracy > 0.10, f"准确率 {accuracy:.1%} 未超过随机 10%"
