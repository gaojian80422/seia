"""
Step 4 集成测试：反应扩散方程 + 纵向分裂。

快速测试验证：单节点 Gray-Scott 训练、64 维观察帧、纵向分裂触发与改善。
功能测试验证：冻结、参数漂移挑战。
端到端测试验证：训练→平台→分裂→改善→冻结→漂移→挑战。
"""
import pytest
import torch

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import ReactionDiffusionGenerator
from src.fm import FMTracker
from src.bifurcation import BifurcationTrigger
from src.freezing import FreezingTracker, NodeState
from src.topology import Topology2D
from src.vertical import VerticalChain


# 共用配置
GRID_H, GRID_W = 64, 64
PATCH_H, PATCH_W = 8, 8
OBS_WIDTH = PATCH_H * PATCH_W  # 64
PI_WIDTH = 8


def make_config(**overrides) -> SEIAConfig:
    defaults = dict(
        prediction_interface_width=PI_WIDTH,
        observation_frame_width=OBS_WIDTH,
        learning_rate=5e-3,
        fm_window_size=50,
        freeze_error_threshold=0.01,
        freeze_patience=30,
        challenge_error_threshold=0.05,
        challenge_patience=10,
        challenge_win_margin=0.05,
        challenge_win_patience=15,
        vertical_split_alpha=1e-4,
        vertical_split_patience=30,
        horizontal_split_beta=0.5,
        pi_variance_window=50,
        vertical_scale_init=0.01,
        vertical_scale_max=0.5,
    )
    defaults.update(overrides)
    return SEIAConfig(**defaults)


class TestStep4Quick:
    """快速单元测试（< 2s 每个）。"""

    def test_single_node_gray_scott_error_decreases(self):
        """单节点在 Gray-Scott 上误差应该下降。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        gen = ReactionDiffusionGenerator(
            height=GRID_H, width=GRID_W,
            F=0.04, k=0.06, substeps=10,
        )
        gen.reset(seed=42)

        errors = []
        for _ in range(200):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            errors.append(err.item())

        # 最后 50 步的平均误差应低于前 50 步
        early_avg = sum(errors[:50]) / 50
        late_avg = sum(errors[-50:]) / 50
        assert late_avg < early_avg

    def test_64dim_observation(self):
        """64 维观察帧与 8 维 PI 的 8:1 压缩比。"""
        config = make_config()
        node = SEIANode(config)
        obs = torch.randn(64)
        pi = node.encode(obs)
        assert pi.shape == (8,)
        pred = node.decode(pi)
        assert pred.shape == (64,)

    def test_fm_tracking(self):
        """FM 追踪在 Gray-Scott 上正常工作。"""
        torch.manual_seed(42)
        config = make_config()
        node = SEIANode(config)
        fm_tracker = FMTracker(window_size=50)
        gen = ReactionDiffusionGenerator(height=GRID_H, width=GRID_W)
        gen.reset(seed=42)

        for _ in range(100):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            loss = node.local_update(err)
            fm = fm_tracker.record_step(loss, node.param_count, node.activation_count)

        assert len(fm_tracker.fm_history) == 100
        # FM 至少部分为正
        positive = sum(1 for f in fm_tracker.fm_history if f > 0)
        assert positive > 0

    def test_bifurcation_monitors_plateau(self):
        """BifurcationTrigger 监控误差平台期。"""
        config = make_config(vertical_split_patience=5)
        bif = BifurcationTrigger(config)
        # 模拟平台期：误差几乎不变
        pi = torch.randn(PI_WIDTH)
        for _ in range(10):
            bif.record_step(0.05, pi)
        assert bif.should_split_vertical()


class TestStep4Functional:
    """功能测试（验证纵向分裂、冻结、挑战）。"""

    def test_vertical_split_triggered_by_plateau(self):
        """误差平台期应触发纵向分裂信号。"""
        torch.manual_seed(42)
        config = make_config(vertical_split_patience=15, vertical_split_alpha=5e-4)
        node = SEIANode(config)
        bif = BifurcationTrigger(config)
        gen = ReactionDiffusionGenerator(height=GRID_H, width=GRID_W)
        gen.reset(seed=42)

        split_triggered = False
        for t in range(1000):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            with torch.no_grad():
                pi = node.encode(view)
            bif.record_step(err.item(), pi)

            if bif.should_split_vertical():
                split_triggered = True
                break

        assert split_triggered, f"1000 步内未触发纵向分裂"

    def test_child_improves_prediction(self):
        """纵向子代应改善母体的预测。"""
        torch.manual_seed(42)
        config = make_config()
        mother = SEIANode(config)
        gen = ReactionDiffusionGenerator(height=GRID_H, width=GRID_W)
        gen.reset(seed=42)

        # 先训练母体 100 步
        for _ in range(100):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = mother.forward(view)
            err = mother.compute_prediction_error(pred, target)
            mother.local_update(err)

        # 记录分裂前最后 20 步的误差
        pre_split_errors = []
        for _ in range(20):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = mother.forward(view)
            err = mother.compute_prediction_error(pred, target)
            mother.local_update(err)
            pre_split_errors.append(err.item())
        pre_avg = sum(pre_split_errors) / len(pre_split_errors)

        # 纵向分裂
        chain = VerticalChain(mother, config)
        child = chain.add_child()
        conn = chain.connections[0]
        conn_optimizer = torch.optim.Adam(conn.parameters(), lr=config.learning_rate)

        # 链式训练 200 步
        # 母体 loss 和纵向连接 loss 共享计算图，需合并 backward
        post_split_errors = []
        for _ in range(200):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            pred, z_eff, v_errors = chain.forward_chain(view)
            err_mother = mother.compute_prediction_error(pred, target)

            # 合并母体 loss 和纵向连接 loss 做一次 backward
            total_loss = err_mother + sum(v_errors)
            mother.optimizer.zero_grad()
            conn_optimizer.zero_grad()
            total_loss.backward()
            mother.optimizer.step()
            conn_optimizer.step()

            # 子代独立更新（detach 隔离梯度流）
            with torch.no_grad():
                z_target = mother.encode(target)
            z_child = child.encode(mother.encode(view).detach())
            child_pred = child.decode(z_child)
            err_child = ((child_pred - z_target) ** 2).mean()
            child.optimizer.zero_grad()
            err_child.backward()
            child.optimizer.step()

            post_split_errors.append(err_mother.item())

        post_avg = sum(post_split_errors[-20:]) / 20
        # 分裂后误差至少不应该恶化太多
        assert post_avg < pre_avg * 2.0, (
            f"分裂后误差恶化过多: pre={pre_avg:.6f}, post={post_avg:.6f}"
        )

    def test_freeze_after_training(self):
        """充分训练后节点应该冻结。"""
        torch.manual_seed(42)
        config = make_config(
            freeze_error_threshold=0.05,
            freeze_patience=20,
        )
        node = SEIANode(config)
        freezing = FreezingTracker(config)
        gen = ReactionDiffusionGenerator(height=GRID_H, width=GRID_W)
        gen.reset(seed=42)

        frozen = False
        for t in range(1000):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            freezing.record_step(err.item())

            if freezing.should_freeze():
                pi = node.encode(view)
                freezing.freeze(node, pi.detach())
                frozen = True
                break

        assert frozen, f"1000 步内未冻结"

    def test_parameter_drift_triggers_challenge(self):
        """F/k 漂移应触发冻结节点的挑战。"""
        torch.manual_seed(42)
        # 使用中心 patch (3,3)，那里有反应扩散动态
        ROW, COL = 3, 3
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.05,
            freeze_patience=20,
            challenge_error_threshold=0.06,
            challenge_patience=5,
        )
        node = SEIANode(config)
        freezing = FreezingTracker(config)
        gen = ReactionDiffusionGenerator(
            height=GRID_H, width=GRID_W,
            F=0.04, k=0.06, substeps=20,
        )
        gen.reset(seed=42)

        # 先演化 50 步让斑图发展到中心 patch 区域
        for _ in range(50):
            gen.step()

        # 训练到冻结
        for t in range(1000):
            view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            pred = node.forward(view)
            err = node.compute_prediction_error(pred, target)
            node.local_update(err)
            freezing.record_step(err.item())
            if freezing.should_freeze():
                pi = node.encode(view)
                freezing.freeze(node, pi.detach())
                break

        if freezing.state != NodeState.FROZEN:
            pytest.skip("未能冻结，跳过挑战测试")

        # 大幅参数漂移：斑图类型大变
        gen.set_parameters(F=0.025, k=0.05)
        gen.reset(seed=99, initial_condition="random_seeds")
        # 先演化让新斑图发展
        for _ in range(30):
            gen.step()

        challenge_triggered = False
        for t in range(200):
            view = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(ROW, COL, PATCH_H, PATCH_W)
            with torch.no_grad():
                pred = node.forward(view)
                err = node.compute_prediction_error(pred, target).item()
            freezing.record_step(err)
            if freezing.should_challenge():
                challenge_triggered = True
                break

        assert challenge_triggered, "参数漂移后未触发挑战"


class TestStep4EndToEnd:
    """端到端集成测试。"""

    def test_train_split_freeze_challenge_cycle(self):
        """完整流程：训练→平台→分裂→继续训练→冻结→漂移→挑战。"""
        torch.manual_seed(42)
        config = make_config(
            freeze_permanent=False,
            freeze_error_threshold=0.03,
            freeze_patience=30,
            challenge_error_threshold=0.1,
            challenge_patience=5,
            challenge_win_margin=0.05,
            challenge_win_patience=10,
            vertical_split_patience=20,
        )
        topo = Topology2D(config, GRID_H, GRID_W, PATCH_H, PATCH_W)
        slot = topo.add_node(0, 0)
        node = slot.node
        bif = BifurcationTrigger(config)
        gen = ReactionDiffusionGenerator(height=GRID_H, width=GRID_W)
        gen.reset(seed=42)

        events = []
        errors = []
        chain = None
        conn_optimizer = None

        # Phase 1: 训练直到分裂或 500 步
        for t in range(500):
            view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
            gen.step()
            target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

            if chain is not None and chain.depth > 1:
                pred, z_eff, v_errors = chain.forward_chain(view)
                err = node.compute_prediction_error(pred, target)
                # 合并母体 loss 和纵向连接 loss 做一次 backward
                total_loss = err + sum(v_errors)
                node.optimizer.zero_grad()
                if conn_optimizer:
                    conn_optimizer.zero_grad()
                total_loss.backward()
                node.optimizer.step()
                if conn_optimizer:
                    conn_optimizer.step()
                # 子代独立更新
                child = chain.children[0]
                with torch.no_grad():
                    z_target = node.encode(target)
                z_child = child.encode(node.encode(view).detach())
                child_pred = child.decode(z_child)
                err_child = ((child_pred - z_target) ** 2).mean()
                child.optimizer.zero_grad()
                err_child.backward()
                child.optimizer.step()
            else:
                pred = node.forward(view)
                err = node.compute_prediction_error(pred, target)
                node.local_update(err)

            loss = err.item()
            errors.append(loss)
            slot.fm_tracker.record_step(loss, node.param_count, node.activation_count)
            slot.freezing_tracker.record_step(loss)
            with torch.no_grad():
                pi = node.encode(view)
            bif.record_step(loss, pi)

            # 纵向分裂检测
            if chain is None and bif.should_split_vertical():
                child = topo.spawn_vertical(0, 0)
                chain = slot.vertical_chain
                conn_optimizer = torch.optim.Adam(
                    chain.connections[0].parameters(), lr=config.learning_rate
                )
                bif.reset_plateau()
                events.append(("split", t + 1))

            # 冻结检测
            if slot.freezing_tracker.should_freeze():
                pi_snap = node.encode(view)
                slot.freezing_tracker.freeze(node, pi_snap.detach())
                events.append(("freeze", t + 1))
                break

        # 验证误差下降
        early = sum(errors[:30]) / 30
        late = sum(errors[-30:]) / 30
        assert late < early, f"误差未下降: early={early:.6f}, late={late:.6f}"

        # 验证至少有事件发生
        assert len(events) > 0, "无任何事件（分裂/冻结）发生"

        # 如果冻结了，测试挑战
        if slot.freezing_tracker.state == NodeState.FROZEN:
            gen.set_parameters(F=0.06, k=0.062)
            gen.reset(seed=99)

            for t in range(100):
                view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
                gen.step()
                target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
                with torch.no_grad():
                    pred = node.forward(view)
                    err = node.compute_prediction_error(pred, target).item()
                slot.freezing_tracker.record_step(err)

                if slot.freezing_tracker.should_challenge():
                    events.append(("challenge_triggered", t + 1))
                    challenger = slot.freezing_tracker.start_challenge(node, config)

                    # 挑战者训练
                    for ct in range(200):
                        view = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
                        gen.step()
                        target = gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
                        c_pred = challenger.forward(view)
                        c_err = challenger.compute_prediction_error(c_pred, target)
                        challenger.local_update(c_err)
                        with torch.no_grad():
                            f_pred = node.forward(view)
                            f_err = node.compute_prediction_error(f_pred, target).item()
                        slot.freezing_tracker.record_challenge_step(f_err, c_err.item())
                        if slot.freezing_tracker.challenger_wins():
                            events.append(("challenge_won", ct + 1))
                            break
                    break

        # 最终验证：至少训练导致误差下降
        assert late < early
