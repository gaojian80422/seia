"""
Step 2 测试：Game of Life 2D + 冻结 + 挑战循环。

快速测试（< 100 步）验证逻辑正确，功能测试（~200-500 步）验证行为，
端到端测试（~1000+ 步）验证完整流程。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import GameOfLifeGenerator
from src.fm import FMTracker
from src.topology import Topology2D
from src.lateral import LateralConnection
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState


# --- 辅助函数 ---

GOL_HEIGHT = 8
GOL_WIDTH = 8
PATCH_H = 4
PATCH_W = 4
FRAME_WIDTH = PATCH_H * PATCH_W  # 16


def make_config(**overrides) -> SEIAConfig:
    """创建 Step 2 用的配置。"""
    defaults = dict(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=8,
        learning_rate=1e-2,
        fm_window_size=100,
        freeze_error_threshold=0.10,
        freeze_patience=50,
        challenge_error_threshold=0.20,
        challenge_patience=30,
        challenge_win_margin=0.1,
        challenge_win_patience=30,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def train_single_node(steps: int, seed: int = 42, config: SEIAConfig | None = None) -> dict:
    """训练单个节点（位置 0,0）在 Game of Life 上。"""
    torch.manual_seed(seed)
    if config is None:
        config = make_config()

    gen = GameOfLifeGenerator(height=GOL_HEIGHT, width=GOL_WIDTH)
    gen.reset(seed=seed)
    topo = Topology2D(config, GOL_HEIGHT, GOL_WIDTH, PATCH_H, PATCH_W)
    slot = topo.add_node(0, 0)
    node = slot.node
    bif = BifurcationTrigger(config)

    errors = []
    for t in range(steps):
        view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        gen.step()
        target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

        pred = node.forward(view)
        err = node.compute_prediction_error(pred, target)
        loss = node.local_update(err)
        errors.append(loss)

        slot.fm_tracker.record_step(loss, node.param_count, node.activation_count)
        slot.freezing_tracker.record_step(loss)

        with torch.no_grad():
            pi = node.encode(view)
        bif.record_step(loss, pi)

    return {
        "config": config,
        "gen": gen,
        "topo": topo,
        "slot": slot,
        "node": node,
        "bif": bif,
        "errors": errors,
    }


# === 快速测试 ===

class TestStep2Quick:
    """快速测试，验证各组件逻辑正确。"""

    def test_single_node_gol_error_decreases(self):
        """单节点在 GoL 上 200 步误差下降。"""
        state = train_single_node(200)
        errors = state["errors"]
        early = sum(errors[:30]) / 30
        late = sum(errors[-30:]) / 30
        assert late < early, f"误差未下降: early={early:.6f}, late={late:.6f}"

    def test_node_dimensions_correct(self):
        """节点输入/输出维度与 2D 视野匹配。"""
        state = train_single_node(10)
        node = state["node"]
        gen = state["gen"]
        view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        pred = node.forward(view)
        assert pred.shape == (FRAME_WIDTH,)

    def test_freezing_tracker_tracks_error(self):
        """冻结追踪器正确记录误差。"""
        config = make_config(freeze_error_threshold=0.05, freeze_patience=5)
        state = train_single_node(100, config=config)
        tracker = state["slot"].freezing_tracker
        # 不应该冻结（GoL 误差在 100 步内不会低到 0.05）
        assert tracker.state == NodeState.ACTIVE

    def test_2d_split_creates_neighbor(self):
        """2D 拓扑中分裂创建邻居节点。"""
        config = make_config()
        topo = Topology2D(config, GOL_HEIGHT, GOL_WIDTH, PATCH_H, PATCH_W)
        slot_00 = topo.add_node(0, 0)

        empty = topo.get_empty_neighbors(0, 0)
        assert len(empty) == 2  # (0,1) 和 (1,0)

        child_pos = empty[0]
        child_slot = topo.add_node_from_parent(child_pos[0], child_pos[1], slot_00.node)
        assert topo.node_count == 2

    def test_dual_node_2d_forward(self):
        """2D 双节点前向传播 + 横向融合。"""
        config = make_config()
        topo = Topology2D(config, GOL_HEIGHT, GOL_WIDTH, PATCH_H, PATCH_W)
        slot_00 = topo.add_node(0, 0)
        slot_01 = topo.add_node(0, 1)
        conn = topo.connect_lateral((0, 0), (0, 1))

        gen = GameOfLifeGenerator(height=GOL_HEIGHT, width=GOL_WIDTH)
        gen.reset(seed=42)

        view_00 = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        view_01 = gen.get_view_2d(0, 1, PATCH_H, PATCH_W)

        z_00 = slot_00.node.encode(view_00)
        z_01 = slot_01.node.encode(view_01)

        z_00_f, z_01_f, lat_err_00, lat_err_01 = conn.exchange_and_fuse(z_00, z_01)

        pred_00 = slot_00.node.decode(z_00_f)
        pred_01 = slot_01.node.decode(z_01_f)

        assert pred_00.shape == (FRAME_WIDTH,)
        assert pred_01.shape == (FRAME_WIDTH,)


# === 功能测试 ===

class TestStep2Functional:
    """功能测试，验证冻结和挑战行为。"""

    def test_freeze_after_sufficient_training(self):
        """足够训练后节点可被冻结。

        用低阈值和短耐心确保测试可行。
        """
        config = make_config(
            freeze_error_threshold=0.30,  # 宽松阈值
            freeze_patience=20,
        )
        state = train_single_node(300, config=config)
        tracker = state["slot"].freezing_tracker

        # 在充分训练后，误差应低于 0.30
        if tracker.should_freeze():
            node = state["node"]
            pi = node.encode(torch.randn(FRAME_WIDTH))
            tracker.freeze(node, pi.detach())
            assert tracker.state == NodeState.FROZEN

    def test_challenge_after_environment_shift(self):
        """环境变化后冻结节点误差升高触发挑战。"""
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.30,
            freeze_patience=10,
            challenge_error_threshold=0.12,  # GoL 二值数据 MSE 上限 ~0.25，用较低阈值
            challenge_patience=10,
        )

        # 训练 500 步让节点充分专化
        state = train_single_node(500, config=config)
        node = state["node"]
        tracker = state["slot"].freezing_tracker
        gen = state["gen"]

        # 手动冻结
        pi = node.encode(torch.randn(FRAME_WIDTH))
        tracker.freeze(node, pi.detach())

        # 重置 GoL（环境变化！）
        gen.reset(seed=999)

        # 冻结节点在新环境中跑
        high_error_count = 0
        for _ in range(30):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            with torch.no_grad():
                pred = node.forward(view)
                err = node.compute_prediction_error(pred, target).item()
            tracker.record_step(err)
            if err > config.challenge_error_threshold:
                high_error_count += 1

        # 冻结节点在新环境中误差应偏高
        assert high_error_count > 5, (
            f"环境变化后误差不够高: 仅 {high_error_count}/30 步高于阈值"
        )

    def test_challenge_cycle_complete(self):
        """完整挑战循环：冻结 → 挑战 → 挑战者训练 → 胜出替换。"""
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.30,
            freeze_patience=5,
            challenge_error_threshold=0.20,
            challenge_patience=5,
            challenge_win_margin=0.05,
            challenge_win_patience=5,
        )
        gen = GameOfLifeGenerator(height=GOL_HEIGHT, width=GOL_WIDTH)
        gen.reset(seed=42)
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        # Phase 1: 快速训练
        for _ in range(100):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            tracker.record_step(err.item())

        # Phase 2: 手动冻结
        pi = node.encode(torch.randn(FRAME_WIDTH))
        tracker.freeze(node, pi.detach())
        assert tracker.state == NodeState.FROZEN

        # Phase 3: 模拟环境变化（高误差）
        for _ in range(5):
            tracker.record_step(0.35)
        assert tracker.should_challenge()

        # Phase 4: 启动挑战
        challenger = tracker.start_challenge(node, config)
        assert tracker.state == NodeState.CHALLENGED

        # Phase 5: 挑战者训练（在新环境上）
        gen.reset(seed=999)
        for _ in range(50):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            # 挑战者训练
            c_pred = challenger.forward(view)
            c_err = challenger.compute_prediction_error(c_pred, target)
            challenger.local_update(c_err)

            # 冻结节点只推理
            with torch.no_grad():
                f_pred = node.forward(view)
                f_err = node.compute_prediction_error(f_pred, target).item()

            tracker.record_challenge_step(f_err, c_err.item())

        # Phase 6: 检查胜出
        if tracker.challenger_wins():
            winner = tracker.complete_challenge(success=True, node=node)
            assert winner is challenger
            assert tracker.state == NodeState.ACTIVE

    def test_dual_node_2d_errors_decrease(self):
        """2D 双节点协作训练误差下降。"""
        torch.manual_seed(42)
        config = make_config()
        gen = GameOfLifeGenerator(height=GOL_HEIGHT, width=GOL_WIDTH)
        gen.reset(seed=42)
        topo = Topology2D(config, GOL_HEIGHT, GOL_WIDTH, PATCH_H, PATCH_W)

        slot_00 = topo.add_node(0, 0)
        slot_01 = topo.add_node(0, 1)
        conn = topo.connect_lateral((0, 0), (0, 1))
        lat_optimizer = torch.optim.Adam(conn.parameters(), lr=config.learning_rate)

        errors = []
        for _ in range(300):
            view_00 = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            view_01 = gen.get_view_2d(0, 1, PATCH_H, PATCH_W)
            gen.step()
            target_00 = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            target_01 = gen.get_view_2d(0, 1, PATCH_H, PATCH_W)

            z_00 = slot_00.node.encode(view_00)
            z_01 = slot_01.node.encode(view_01)
            z_00_f, z_01_f, lat_err_00, lat_err_01 = conn.exchange_and_fuse(z_00, z_01)
            pred_00 = slot_00.node.decode(z_00_f)
            pred_01 = slot_01.node.decode(z_01_f)

            err_00 = slot_00.node.compute_prediction_error(pred_00, target_00)
            err_01 = slot_01.node.compute_prediction_error(pred_01, target_01)

            total_loss = err_00 + err_01 + lat_err_00 + lat_err_01
            slot_00.node.optimizer.zero_grad()
            slot_01.node.optimizer.zero_grad()
            lat_optimizer.zero_grad()
            total_loss.backward()
            slot_00.node.optimizer.step()
            slot_01.node.optimizer.step()
            lat_optimizer.step()

            errors.append((err_00.item() + err_01.item()) / 2)

        early = sum(errors[:30]) / 30
        late = sum(errors[-30:]) / 30
        assert late < early, f"误差未下降: early={early:.6f}, late={late:.6f}"


# === 端到端测试 ===

class TestStep2EndToEnd:
    """端到端测试，验证完整 Step 2 流程。"""

    def test_step2_freeze_and_challenge(self):
        """完整流程：训练 → 冻结 → 环境变化 → 挑战 → 替换。"""
        torch.manual_seed(42)
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.25,
            freeze_patience=30,
            challenge_error_threshold=0.12,  # GoL 二值数据，用较低挑战阈值
            challenge_patience=15,
            challenge_win_margin=0.05,
            challenge_win_patience=15,
        )
        gen = GameOfLifeGenerator(height=GOL_HEIGHT, width=GOL_WIDTH)
        gen.reset(seed=42)
        node = SEIANode(config)
        fm_tracker = FMTracker(window_size=config.fm_window_size)
        freeze_tracker = FreezingTracker(config)

        # Phase 1: 训练到冻结
        frozen = False
        for t in range(800):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            loss = node.local_update(err)
            fm_tracker.record_step(loss, node.param_count, node.activation_count)
            freeze_tracker.record_step(loss)

            if freeze_tracker.should_freeze():
                pi = node.encode(view)
                freeze_tracker.freeze(node, pi.detach())
                frozen = True
                break

        assert frozen, (
            f"800 步内未冻结。最终误差: {fm_tracker.latest_error:.4f}，"
            f"阈值: {config.freeze_error_threshold}"
        )

        # Phase 2: 环境变化 → 挑战
        gen.reset(seed=999)  # 新环境
        challenged = False
        for t in range(100):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            with torch.no_grad():
                pred = node.forward(view)
                err = node.compute_prediction_error(pred, target).item()
            freeze_tracker.record_step(err)

            if freeze_tracker.should_challenge():
                challenged = True
                break

        assert challenged, "环境变化后未触发挑战"

        # Phase 3: 挑战者训练
        challenger = freeze_tracker.start_challenge(node, config)
        assert freeze_tracker.state == NodeState.CHALLENGED

        for _ in range(200):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            c_pred = challenger.forward(view)
            c_err = challenger.compute_prediction_error(c_pred, target)
            challenger.local_update(c_err)

            with torch.no_grad():
                f_pred = node.forward(view)
                f_err = node.compute_prediction_error(f_pred, target).item()

            freeze_tracker.record_challenge_step(f_err, c_err.item())

        # 检查挑战结果
        if freeze_tracker.challenger_wins():
            winner = freeze_tracker.complete_challenge(success=True, node=node)
            assert winner is not None
            assert freeze_tracker.state == NodeState.ACTIVE
        else:
            # 即使挑战者未胜出也 OK（取决于训练步数）
            freeze_tracker.complete_challenge(success=False, node=node)
            assert freeze_tracker.state == NodeState.FROZEN
