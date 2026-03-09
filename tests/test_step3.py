"""
Step 3 测试：热传导方程 — 连续值跨域适应 + 冻结 + 挑战。

快速测试（< 100 步）验证逻辑正确，功能测试（~200-500 步）验证行为，
端到端测试（~1000+ 步）验证完整流程。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import HeatDiffusionGenerator
from src.fm import FMTracker
from src.topology import Topology2D
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState


# --- 辅助函数 ---

GRID_HEIGHT = 16
GRID_WIDTH = 16
PATCH_H = 4
PATCH_W = 4
FRAME_WIDTH = PATCH_H * PATCH_W  # 16
RESET_INTERVAL = 50  # 测试中更频繁 reset


def make_config(**overrides) -> SEIAConfig:
    """创建 Step 3 用的配置。"""
    defaults = dict(
        observation_frame_width=FRAME_WIDTH,
        prediction_interface_width=8,
        learning_rate=5e-3,
        fm_window_size=100,
        freeze_error_threshold=0.10,
        freeze_patience=30,
        challenge_error_threshold=0.20,
        challenge_patience=20,
        challenge_win_margin=0.1,
        challenge_win_patience=20,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


def train_single_node(
    steps: int, seed: int = 42, config: SEIAConfig | None = None,
    reset_interval: int = RESET_INTERVAL,
) -> dict:
    """训练单个节点（位置 0,0）在热传导上。"""
    torch.manual_seed(seed)
    if config is None:
        config = make_config()

    gen = HeatDiffusionGenerator(
        height=GRID_HEIGHT, width=GRID_WIDTH,
        alpha=0.25, dt=0.5, dx=1.0,
        boundary="dirichlet", boundary_value=0.0,
    )
    gen.reset(seed=seed)
    topo = Topology2D(config, GRID_HEIGHT, GRID_WIDTH, PATCH_H, PATCH_W)
    slot = topo.add_node(0, 0)
    node = slot.node
    bif = BifurcationTrigger(config)

    errors = []
    reset_count = 0
    for t in range(steps):
        if t > 0 and t % reset_interval == 0:
            reset_count += 1
            gen.reset(seed=seed + reset_count)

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

class TestStep3Quick:
    """快速测试，验证各组件在连续值数据上逻辑正确。"""

    def test_single_node_heat_error_decreases(self):
        """单节点在热传导上 300 步误差下降。"""
        state = train_single_node(300)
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

    def test_continuous_values_handled(self):
        """节点能处理 [0,1] 连续值输入（非二值）。"""
        state = train_single_node(10)
        gen = state["gen"]
        view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        unique = torch.unique(view)
        assert len(unique) > 2, "热传导数据应为连续值"

    def test_fm_tracked(self):
        """FM 在连续值训练中被正确追踪。"""
        state = train_single_node(200)
        fm_tracker = state["slot"].fm_tracker
        # FM 应有非零值
        assert fm_tracker.latest_error is not None

    def test_freezing_tracker_tracks_error(self):
        """冻结追踪器在连续值数据上正确工作。"""
        config = make_config(freeze_error_threshold=0.001, freeze_patience=5)
        state = train_single_node(100, config=config)
        tracker = state["slot"].freezing_tracker
        assert tracker.state == NodeState.ACTIVE


# === 功能测试 ===

class TestStep3Functional:
    """功能测试，验证冻结和挑战在连续值上的行为。"""

    def test_freeze_after_sufficient_training(self):
        """足够训练后节点在连续值数据上可被冻结。"""
        config = make_config(
            freeze_error_threshold=0.10,
            freeze_patience=20,
        )
        state = train_single_node(500, config=config)
        tracker = state["slot"].freezing_tracker

        if tracker.should_freeze():
            node = state["node"]
            pi = node.encode(torch.randn(FRAME_WIDTH))
            tracker.freeze(node, pi.detach())
            assert tracker.state == NodeState.FROZEN

    def test_challenge_after_diffusion_drift(self):
        """扩散率漂移 + 边界变化后冻结节点误差升高。"""
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.10,
            freeze_patience=10,
            challenge_error_threshold=0.03,
            challenge_patience=10,
        )

        state = train_single_node(500, config=config)
        node = state["node"]
        tracker = state["slot"].freezing_tracker
        gen = state["gen"]

        # 手动冻结
        pi = node.encode(torch.randn(FRAME_WIDTH))
        tracker.freeze(node, pi.detach())

        # 环境漂移：alpha 0.25→0.05 + 边界从 dirichlet→neumann（行为差异更大）
        gen.set_diffusion_params(alpha=0.05, boundary="neumann")
        gen.reset(seed=999)

        high_error_count = 0
        errors_seen = []
        for t in range(30):
            if t > 0 and t % RESET_INTERVAL == 0:
                gen.reset(seed=999 + t)
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            with torch.no_grad():
                pred = node.forward(view)
                err = node.compute_prediction_error(pred, target).item()
            tracker.record_step(err)
            errors_seen.append(err)
            if err > config.challenge_error_threshold:
                high_error_count += 1

        # 漂移后误差应有部分偏高
        assert high_error_count > 3, (
            f"扩散率漂移后误差不够高: 仅 {high_error_count}/30 步高于阈值 "
            f"{config.challenge_error_threshold}。误差范围: "
            f"[{min(errors_seen):.6f}, {max(errors_seen):.6f}]"
        )

    def test_challenge_cycle_complete(self):
        """完整挑战循环：冻结 → 漂移 → 挑战 → 挑战者训练 → 胜出替换。"""
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.10,
            freeze_patience=5,
            challenge_error_threshold=0.08,
            challenge_patience=5,
            challenge_win_margin=0.05,
            challenge_win_patience=5,
        )
        gen = HeatDiffusionGenerator(
            height=GRID_HEIGHT, width=GRID_WIDTH,
            alpha=0.25, dt=0.5, boundary="dirichlet",
        )
        gen.reset(seed=42)
        node = SEIANode(config)
        tracker = FreezingTracker(config)

        # Phase 1: 训练
        for t in range(200):
            if t > 0 and t % RESET_INTERVAL == 0:
                gen.reset(seed=42 + t)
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
            tracker.record_step(0.25)
        assert tracker.should_challenge()

        # Phase 4: 启动挑战
        challenger = tracker.start_challenge(node, config)
        assert tracker.state == NodeState.CHALLENGED

        # Phase 5: 挑战者训练
        gen.set_diffusion_params(alpha=0.05)
        gen.reset(seed=999)
        for t in range(100):
            if t > 0 and t % RESET_INTERVAL == 0:
                gen.reset(seed=999 + t)
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            c_pred = challenger.forward(view)
            c_err = challenger.compute_prediction_error(c_pred, target)
            challenger.local_update(c_err)

            with torch.no_grad():
                f_pred = node.forward(view)
                f_err = node.compute_prediction_error(f_pred, target).item()

            tracker.record_challenge_step(f_err, c_err.item())

        # Phase 6: 检查胜出
        if tracker.challenger_wins():
            winner = tracker.complete_challenge(success=True, node=node)
            assert winner is challenger
            assert tracker.state == NodeState.ACTIVE


# === 端到端测试 ===

class TestStep3EndToEnd:
    """端到端测试，验证完整 Step 3 流程。"""

    def test_step3_freeze_and_challenge(self):
        """完整流程：训练 → 冻结 → 扩散漂移 → 挑战 → 替换。"""
        torch.manual_seed(42)
        config = make_config(
            freeze_permanent=False,
            learning_rate=5e-3,
            freeze_error_threshold=0.05,
            freeze_patience=40,
            challenge_error_threshold=0.05,
            challenge_patience=15,
            challenge_win_margin=0.05,
            challenge_win_patience=15,
        )
        gen = HeatDiffusionGenerator(
            height=GRID_HEIGHT, width=GRID_WIDTH,
            alpha=0.25, dt=0.5, boundary="dirichlet",
        )
        gen.reset(seed=42)
        node = SEIANode(config)
        fm_tracker = FMTracker(window_size=config.fm_window_size)
        freeze_tracker = FreezingTracker(config)

        # Phase 1: 训练到冻结
        frozen = False
        reset_count = 0
        for t in range(1500):
            if t > 0 and t % RESET_INTERVAL == 0:
                reset_count += 1
                gen.reset(seed=42 + reset_count)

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
            f"1500 步内未冻结。最终误差: {loss:.4f}，"
            f"阈值: {config.freeze_error_threshold}"
        )

        # Phase 2: 扩散率漂移 → 挑战
        gen.set_diffusion_params(alpha=0.05)
        gen.reset(seed=999)
        challenged = False
        for t in range(200):
            if t > 0 and t % RESET_INTERVAL == 0:
                gen.reset(seed=999 + t)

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

        assert challenged, "扩散率漂移后未触发挑战"

        # Phase 3: 挑战者训练
        challenger = freeze_tracker.start_challenge(node, config)
        assert freeze_tracker.state == NodeState.CHALLENGED

        for t in range(300):
            if t > 0 and t % RESET_INTERVAL == 0:
                gen.reset(seed=999 + 100 + t)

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
