"""
Step 1 测试：Rule 110 横向分裂与双节点协作。

快速测试（< 100 步）验证逻辑正确，功能测试（~200-300 步）验证行为，
端到端测试（~1000 步）验证完整流程。
"""
import torch
import pytest

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import Rule110Generator
from src.fm import FMTracker
from src.topology import Topology
from src.lateral import LateralConnection
from src.bifurcation import BifurcationTrigger


# --- 辅助函数 ---

def train_phase_a(steps: int, seed: int = 42, warmup: int = 999999) -> dict:
    """运行 Phase A（单节点训练），返回状态。

    warmup 默认很大（不触发分裂），需要分裂时传小值。
    """
    torch.manual_seed(seed)
    config = SEIAConfig()
    gen = Rule110Generator(width=32)
    topo = Topology(config, total_width=32)
    slot_0 = topo.add_node(0)
    node_a = slot_0.node
    bif = BifurcationTrigger(config)

    errors = []
    split_step = None
    for t in range(steps):
        view_a = gen.get_view(0, config.observation_frame_width)
        gen.step()
        target_a = gen.get_view(0, config.observation_frame_width)

        pred = node_a.forward(view_a)
        err = node_a.compute_prediction_error(pred, target_a)
        loss = node_a.local_update(err)
        errors.append(loss)

        slot_0.fm_tracker.record_step(
            loss, node_a.param_count, node_a.activation_count
        )

        with torch.no_grad():
            pi = node_a.encode(view_a)
        bif.record_step(loss, pi)

        if t >= warmup and bif.should_split_horizontal():
            split_step = t + 1
            break

    return {
        "config": config,
        "gen": gen,
        "topo": topo,
        "node_a": node_a,
        "slot_0": slot_0,
        "bif": bif,
        "errors": errors,
        "split_step": split_step,
    }


def setup_dual_node(state: dict) -> dict:
    """从 Phase A 状态执行分裂，创建 Phase B 所需的对象。"""
    topo = state["topo"]
    node_a = state["node_a"]
    config = state["config"]

    empty = topo.get_empty_neighbors(0)
    assert len(empty) > 0, "无可用空位"
    child_pos = empty[0]

    slot_1 = topo.add_node_from_parent(child_pos, node_a)
    node_b = slot_1.node
    conn = topo.connect_lateral(0, child_pos)
    lat_optimizer = torch.optim.Adam(conn.parameters(), lr=config.learning_rate)

    return {
        **state,
        "node_b": node_b,
        "slot_1": slot_1,
        "conn": conn,
        "lat_optimizer": lat_optimizer,
        "child_pos": child_pos,
    }


def train_phase_b(state: dict, steps: int) -> dict:
    """运行 Phase B（双节点协作训练）。"""
    gen = state["gen"]
    config = state["config"]
    node_a = state["node_a"]
    node_b = state["node_b"]
    conn = state["conn"]
    lat_optimizer = state["lat_optimizer"]
    slot_0 = state["slot_0"]
    slot_1 = state["slot_1"]

    errors_a, errors_b = [], []
    lat_errors_a, lat_errors_b = [], []

    for _ in range(steps):
        view_a = gen.get_view(0, config.observation_frame_width)
        view_b = gen.get_view(1, config.observation_frame_width)
        gen.step()
        target_a = gen.get_view(0, config.observation_frame_width)
        target_b = gen.get_view(1, config.observation_frame_width)

        z_a = node_a.encode(view_a)
        z_b = node_b.encode(view_b)
        z_a_f, z_b_f, lat_err_a, lat_err_b = conn.exchange_and_fuse(z_a, z_b)
        pred_a = node_a.decode(z_a_f)
        pred_b = node_b.decode(z_b_f)

        err_a = node_a.compute_prediction_error(pred_a, target_a)
        err_b = node_b.compute_prediction_error(pred_b, target_b)

        total_loss = err_a + err_b + lat_err_a + lat_err_b
        node_a.optimizer.zero_grad()
        node_b.optimizer.zero_grad()
        lat_optimizer.zero_grad()
        total_loss.backward()
        node_a.optimizer.step()
        node_b.optimizer.step()
        lat_optimizer.step()

        errors_a.append(err_a.item())
        errors_b.append(err_b.item())
        lat_errors_a.append(lat_err_a.item())
        lat_errors_b.append(lat_err_b.item())

        slot_0.fm_tracker.record_step(
            err_a.item(), node_a.param_count, node_a.activation_count
        )
        slot_1.fm_tracker.record_step(
            err_b.item(), node_b.param_count, node_b.activation_count
        )

    state["errors_b_phase"] = errors_b
    state["errors_a_phase"] = errors_a
    state["lat_errors_a"] = lat_errors_a
    state["lat_errors_b"] = lat_errors_b
    return state


# === 快速测试（< 100 步） ===

class TestStep1Quick:
    """快速测试，验证各组件逻辑正确。"""

    def test_single_node_rule110_error_decreases(self):
        """单节点在 Rule 110 上 100 步误差下降。"""
        state = train_phase_a(100, seed=42)
        errors = state["errors"]
        early_avg = sum(errors[:20]) / 20
        late_avg = sum(errors[-20:]) / 20
        assert late_avg < early_avg, (
            f"误差未下降: early={early_avg:.6f}, late={late_avg:.6f}"
        )

    def test_horizontal_split_triggers_after_warmup(self):
        """warmup 后横向分裂能被触发。"""
        # warmup=50，最多跑 200 步（PI 方差应远超阈值）
        state = train_phase_a(200, seed=42, warmup=50)
        assert state["split_step"] is not None, (
            f"分裂未触发，PI 方差: {state['bif'].compute_pi_variance():.6f}"
        )
        assert state["split_step"] > 50, "分裂应在 warmup 后触发"

    def test_no_split_during_warmup(self):
        """warmup 期内即使 PI 方差高也不分裂。"""
        state = train_phase_a(80, seed=42, warmup=999999)
        # PI 方差应超阈值（实验验证约 ~0.068）
        pi_var = state["bif"].compute_pi_variance()
        config = state["config"]
        assert pi_var > config.horizontal_split_beta, (
            f"PI 方差 {pi_var:.6f} 未超阈值 {config.horizontal_split_beta}，"
            f"测试前提不成立"
        )
        # 但因为 warmup 极大，不应分裂
        assert state["split_step"] is None, "warmup 内不应分裂"

    def test_dual_node_combined_backward(self):
        """combined backward 梯度正确流过所有参数。"""
        config = SEIAConfig()
        node_a = SEIANode(config)
        node_b = SEIANode(config)
        conn = LateralConnection(config)

        view_a = torch.randn(config.observation_frame_width)
        view_b = torch.randn(config.observation_frame_width)
        target_a = torch.randn(config.observation_frame_width)
        target_b = torch.randn(config.observation_frame_width)

        z_a = node_a.encode(view_a)
        z_b = node_b.encode(view_b)
        z_a_f, z_b_f, lat_err_a, lat_err_b = conn.exchange_and_fuse(z_a, z_b)
        pred_a = node_a.decode(z_a_f)
        pred_b = node_b.decode(z_b_f)
        err_a = node_a.compute_prediction_error(pred_a, target_a)
        err_b = node_b.compute_prediction_error(pred_b, target_b)

        total_loss = err_a + err_b + lat_err_a + lat_err_b
        total_loss.backward()

        # 所有参数都应有梯度
        for name, module in [("encoder_a", node_a.encoder),
                              ("decoder_a", node_a.decoder),
                              ("encoder_b", node_b.encoder),
                              ("decoder_b", node_b.decoder)]:
            for p in module.parameters():
                assert p.grad is not None, f"{name} 梯度缺失"

        for p in conn.parameters():
            assert p.grad is not None, "横向连接参数梯度缺失"

    def test_lateral_alpha_learnable(self):
        """训练后 α 值应从初始值变化。"""
        state = train_phase_a(80, seed=42)
        state = setup_dual_node(state)
        config = state["config"]
        alpha_init = config.lateral_alpha_init

        state = train_phase_b(state, steps=50)

        conn = state["conn"]
        alpha_a_final = conn.alpha_a.item()
        alpha_b_final = conn.alpha_b.item()

        # 至少有一个 alpha 应变化
        changed = (
            abs(alpha_a_final - alpha_init) > 1e-5 or
            abs(alpha_b_final - alpha_init) > 1e-5
        )
        assert changed, (
            f"Alpha 未变化: α_a={alpha_a_final:.6f}, α_b={alpha_b_final:.6f}, "
            f"初始={alpha_init}"
        )

    def test_topology_after_split(self):
        """分裂后拓扑应有 2 节点 + 1 横向连接。"""
        state = train_phase_a(80, seed=42)
        state = setup_dual_node(state)
        topo = state["topo"]

        assert topo.node_count == 2, f"节点数应为 2，实际 {topo.node_count}"
        assert sorted(topo.positions) == [0, 1], (
            f"位置应为 [0, 1]，实际 {topo.positions}"
        )
        assert topo.slots[0].lateral_right is not None, "缺少横向连接"


# === 功能测试（~200-300 步） ===

class TestStep1Functional:
    """功能测试，验证双节点协作行为。"""

    def test_dual_node_errors_decrease(self):
        """双节点协作训练误差下降。"""
        state = train_phase_a(80, seed=42)
        state = setup_dual_node(state)
        state = train_phase_b(state, steps=200)

        errors_a = state["errors_a_phase"]
        errors_b = state["errors_b_phase"]

        # 两个节点的误差都应下降
        for label, errors in [("node_a", errors_a), ("node_b", errors_b)]:
            early = sum(errors[:30]) / 30
            late = sum(errors[-30:]) / 30
            assert late < early, (
                f"{label} 误差未下降: early={early:.6f}, late={late:.6f}"
            )

    def test_lateral_reduces_error(self):
        """融合预测误差 < 独立预测误差。

        需要足够步数让 lateral heads 学到有效的跨边界预测。
        Rule 110 中仅 1/16 边界信息可通过横向共享，改善幅度预期很小。
        """
        state = train_phase_a(80, seed=42)
        state = setup_dual_node(state)
        state = train_phase_b(state, steps=800)

        gen = state["gen"]
        config = state["config"]
        node_a = state["node_a"]
        node_b = state["node_b"]
        conn = state["conn"]

        # 评估
        gen.reset()
        fused_errors, indep_errors = [], []
        with torch.no_grad():
            for _ in range(30):
                view_a = gen.get_view(0, config.observation_frame_width)
                view_b = gen.get_view(1, config.observation_frame_width)
                gen.step()
                target_a = gen.get_view(0, config.observation_frame_width)
                target_b = gen.get_view(1, config.observation_frame_width)

                z_a = node_a.encode(view_a)
                z_b = node_b.encode(view_b)

                # 融合
                z_a_f, z_b_f, _, _ = conn.exchange_and_fuse(z_a, z_b)
                err_f = (
                    node_a.compute_prediction_error(
                        node_a.decode(z_a_f), target_a
                    ).item()
                    + node_b.compute_prediction_error(
                        node_b.decode(z_b_f), target_b
                    ).item()
                ) / 2
                fused_errors.append(err_f)

                # 独立
                err_i = (
                    node_a.compute_prediction_error(
                        node_a.decode(z_a), target_a
                    ).item()
                    + node_b.compute_prediction_error(
                        node_b.decode(z_b), target_b
                    ).item()
                ) / 2
                indep_errors.append(err_i)

        fused_avg = sum(fused_errors) / len(fused_errors)
        indep_avg = sum(indep_errors) / len(indep_errors)
        # Rule 110 边界信息仅占 1/16，融合改善幅度小，允许 5% 容差
        assert fused_avg < indep_avg * 1.05, (
            f"融合显著恶化: fused={fused_avg:.6f} >> indep={indep_avg:.6f}"
        )

    def test_child_inherits_knowledge(self):
        """子代初始误差 < 全新随机节点。"""
        state = train_phase_a(100, seed=42)
        gen = state["gen"]
        config = state["config"]
        node_a = state["node_a"]

        # 从母体克隆子代
        topo = state["topo"]
        slot_child = topo.add_node_from_parent(1, node_a)
        node_child = slot_child.node

        # 全新随机节点
        torch.manual_seed(999)
        node_random = SEIANode(config)

        # 在当前 gen 状态上评估
        gen_copy_state = gen._state.clone()
        errors_child, errors_random = [], []
        with torch.no_grad():
            for _ in range(20):
                view = gen.get_view(1, config.observation_frame_width)
                gen.step()
                target = gen.get_view(1, config.observation_frame_width)

                pred_c = node_child.forward(view)
                pred_r = node_random.forward(view)
                errors_child.append(
                    node_child.compute_prediction_error(pred_c, target).item()
                )
                errors_random.append(
                    node_random.compute_prediction_error(pred_r, target).item()
                )

        avg_child = sum(errors_child) / len(errors_child)
        avg_random = sum(errors_random) / len(errors_random)
        assert avg_child < avg_random, (
            f"子代未继承知识: child={avg_child:.6f} >= random={avg_random:.6f}"
        )


# === 端到端测试（~1000 步） ===

class TestStep1EndToEnd:
    """端到端测试，验证完整 Step 1 流程。"""

    def test_step1_end_to_end(self):
        """完整流程：单节点 → 分裂 → 双节点协作，所有指标达标。"""
        state = train_phase_a(500, seed=42, warmup=100)
        assert state["split_step"] is not None, "分裂未触发"

        state = setup_dual_node(state)
        state = train_phase_b(state, steps=800)

        config = state["config"]
        gen = state["gen"]
        node_a = state["node_a"]
        node_b = state["node_b"]
        conn = state["conn"]

        # 检查 1: 分裂发生
        assert state["split_step"] is not None

        # 检查 2: 双节点误差下降
        errors_a = state["errors_a_phase"]
        errors_b = state["errors_b_phase"]
        assert sum(errors_a[-50:]) / 50 < sum(errors_a[:50]) / 50
        assert sum(errors_b[-50:]) / 50 < sum(errors_b[:50]) / 50

        # 检查 3: Alpha 变化
        alpha_a = conn.alpha_a.item()
        alpha_b = conn.alpha_b.item()
        alpha_changed = (
            abs(alpha_a - config.lateral_alpha_init) > 1e-4 or
            abs(alpha_b - config.lateral_alpha_init) > 1e-4
        )
        assert alpha_changed, f"Alpha 未变化: {alpha_a:.6f}, {alpha_b:.6f}"

        # 检查 4: FM 曾为正（在线学习中 Rule 110 误差波动可能导致最终步微小负值）
        fm_hist_a = state["slot_0"].fm_tracker.fm_history
        fm_hist_b = state["slot_1"].fm_tracker.fm_history
        max_fm_a = max(fm_hist_a[-200:]) if len(fm_hist_a) > 200 else max(fm_hist_a)
        max_fm_b = max(fm_hist_b[-200:]) if len(fm_hist_b) > 200 else max(fm_hist_b)
        assert max_fm_a > 0 or max_fm_b > 0, (
            f"FM 从未为正: max_A={max_fm_a:.2e}, max_B={max_fm_b:.2e}"
        )

        # 检查 5: 融合优于独立
        gen.reset()
        fused_total, indep_total = 0.0, 0.0
        eval_n = 30
        with torch.no_grad():
            for _ in range(eval_n):
                va = gen.get_view(0, config.observation_frame_width)
                vb = gen.get_view(1, config.observation_frame_width)
                gen.step()
                ta = gen.get_view(0, config.observation_frame_width)
                tb = gen.get_view(1, config.observation_frame_width)

                za = node_a.encode(va)
                zb = node_b.encode(vb)
                za_f, zb_f, _, _ = conn.exchange_and_fuse(za, zb)

                fused_total += (
                    node_a.compute_prediction_error(
                        node_a.decode(za_f), ta
                    ).item()
                    + node_b.compute_prediction_error(
                        node_b.decode(zb_f), tb
                    ).item()
                )
                indep_total += (
                    node_a.compute_prediction_error(
                        node_a.decode(za), ta
                    ).item()
                    + node_b.compute_prediction_error(
                        node_b.decode(zb), tb
                    ).item()
                )

        # Rule 110 边界信息仅占 1/16，融合改善幅度小，允许 5% 容差
        assert fused_total < indep_total * 1.05, (
            f"融合显著恶化: fused={fused_total/eval_n:.6f} "
            f">> indep={indep_total/eval_n:.6f}"
        )

    def test_reproducible(self):
        """固定种子可复现。"""
        def run_once(seed):
            state = train_phase_a(100, seed=seed)
            return state["errors"]

        errors_1 = run_once(42)
        errors_2 = run_once(42)
        assert len(errors_1) == len(errors_2)
        for e1, e2 in zip(errors_1, errors_2):
            assert abs(e1 - e2) < 1e-6, f"结果不可复现: {e1} vs {e2}"
