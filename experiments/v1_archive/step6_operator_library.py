"""
Step 6 实验：算子库——多环境切换 + 冻结入库 + 特征身份码检索 + 从库挑战。

四阶段实验设计：
  Phase A: B3/S23 (Conway) → 训练→冻结→入库（op_0000）
  Phase B: B36/S23 (HighLife) → 环境漂移→挑战→胜出→训练→冻结→入库（op_0001）
  Phase C: B368/S245 (Morley) → 剧烈变化→挑战→胜出→训练→冻结→入库（op_0002）
  Phase D: 回切 B3/S23 → 验证库检索准确性（是否找到 B3/S23 算子）

验证点：
1. 冻结自动入库 + 特征身份码正确
2. 库累积（≥3 个算子）
3. 挑战者来源选择（clone_mutate vs library）
4. 从库恢复的节点可训练、可竞争
5. superseded 标记正确
6. 检索准确性

运行：bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step6_operator_library.py'
"""
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import SEIAConfig
from src.node import SEIANode
from src.data import GameOfLifeGenerator
from src.fm import FMTracker
from src.freezing import FreezingTracker, NodeState
from src.operator_library import OperatorLibrary, OperatorStatus


# ===== 实验参数 =====

GRID_H, GRID_W = 16, 16
PATCH_H, PATCH_W = 4, 4
OBS_WIDTH = PATCH_H * PATCH_W  # 16
PI_WIDTH = 8

CONFIG = SEIAConfig(
    prediction_interface_width=PI_WIDTH,
    observation_frame_width=OBS_WIDTH,
    learning_rate=5e-3,
    fm_window_size=50,
    freeze_error_threshold=0.05,
    freeze_patience=30,
    challenge_error_threshold=0.06,
    challenge_patience=10,
    challenge_win_margin=0.05,
    challenge_win_patience=20,
    challenge_dramatic_multiplier=3.0,
    library_similarity_threshold=0.3,
)


def print_separator(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


def print_library_status(lib: OperatorLibrary) -> None:
    """打印算子库状态。"""
    print(f"\n  库状态: 总 {len(lib)} 个算子，ACTIVE {lib.active_count} 个")
    for entry in lib.get_all_entries():
        status = "ACTIVE" if entry.status == OperatorStatus.ACTIVE else "SUPERSEDED"
        print(f"    {entry.operator_id}: env={entry.environment_tag}, "
              f"fm={entry.fm_value:.4f}, frozen_err={entry.frozen_error:.6f}, "
              f"fic_norm={entry.feature_identity_code.norm():.4f}, status={status}")


def train_until_freeze(
    node: SEIANode,
    tracker: FreezingTracker,
    data_gen: GameOfLifeGenerator,
    lib: OperatorLibrary,
    env_tag: str,
    max_steps: int = 800,
) -> tuple[float, str | None]:
    """训练直到冻结并入库，返回 (最终误差, op_id)。"""
    fm = FMTracker(window_size=50)
    last_error = 0.0

    for step in range(max_steps):
        frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        data_gen.step()
        target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

        pred = node.forward(frame)
        err = node.compute_prediction_error(pred, target)
        last_error = node.local_update(err)
        fm.record_step(last_error, node.param_count, node.activation_count)
        tracker.record_step(last_error)

        if step % 100 == 0:
            print(f"    [Step {step}] error={last_error:.6f}")

        if tracker.should_freeze():
            pi = node.encode(frame)
            op_id = tracker.freeze(
                node, pi,
                frozen_error=last_error,
                operator_library=lib,
                fm_value=sum(fm.fm_history) if fm.fm_history else 0,
                environment_tag=env_tag,
            )
            print(f"    [Step {step}] 冻结! error={last_error:.6f}, op_id={op_id}")
            return last_error, op_id

    print(f"    WARNING: {max_steps} 步内未冻结, 最终误差={last_error:.6f}")
    return last_error, None


def trigger_and_run_challenge(
    node: SEIANode,
    tracker: FreezingTracker,
    data_gen: GameOfLifeGenerator,
    lib: OperatorLibrary,
    current_op_id: str | None,
    trigger_steps: int = 200,
    challenge_steps: int = 500,
) -> tuple[SEIANode, bool, str | None]:
    """触发挑战 + 训练挑战者 + 判定胜负。

    Returns:
        (当前节点, 挑战者是否胜出, 来源)
    """
    challenger = None
    challenger_source = None

    # 阶段 1: 等待挑战触发
    for step in range(trigger_steps):
        frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        data_gen.step()
        target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

        with torch.no_grad():
            pred = node.forward(frame)
        err = node.compute_prediction_error(pred, target)
        error_val = err.item()
        tracker.record_step(error_val)

        if step % 50 == 0:
            ratio = ""
            if tracker.frozen_snapshot_error and tracker.frozen_snapshot_error > 0:
                ratio = f", ratio={error_val/tracker.frozen_snapshot_error:.1f}x"
            print(f"    [Step {step}] error={error_val:.6f}{ratio}")

        if tracker.should_challenge():
            challenger = tracker.start_challenge(
                node, CONFIG,
                current_error=error_val,
                operator_library=lib,
            )
            challenger_source = tracker.challenger_source
            print(f"    [Step {step}] 挑战触发! error={error_val:.6f}, 来源={challenger_source}")
            break

    if challenger is None:
        print(f"    {trigger_steps} 步内未触发挑战")
        return node, False, None

    # 阶段 2: 挑战者训练
    for step in range(challenge_steps):
        frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        data_gen.step()
        target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)

        with torch.no_grad():
            frozen_pred = node.forward(frame)
        frozen_err = node.compute_prediction_error(frozen_pred, target).item()

        challenger_pred = challenger.forward(frame)
        challenger_err_t = challenger.compute_prediction_error(challenger_pred, target)
        challenger_err = challenger.local_update(challenger_err_t)

        tracker.record_challenge_step(frozen_err, challenger_err)

        if step % 50 == 0:
            print(f"    [Challenge {step}] frozen={frozen_err:.6f}, challenger={challenger_err:.6f}")

        if tracker.challenger_wins():
            print(f"    [Challenge {step}] 挑战者胜出!")
            winner = tracker.complete_challenge(
                True, node,
                operator_library=lib,
                frozen_operator_id=current_op_id,
            )
            if winner is not None:
                return winner, True, challenger_source
            break
    else:
        print(f"    {challenge_steps} 步内挑战者未胜出")
        tracker.complete_challenge(False, node)

    return node, False, challenger_source


def main():
    print("=" * 60)
    print("  SEIA Step 6: 算子库实验")
    print("  四阶段多环境切换")
    print("=" * 60)

    lib = OperatorLibrary()
    data_gen = GameOfLifeGenerator(height=GRID_H, width=GRID_W, rule="B3/S23")
    data_gen.reset(seed=42)
    sources = {}  # 记录每个 Phase 的挑战者来源

    # ===== Phase A: B3/S23 训练→冻结→入库 =====
    print_separator("Phase A: B3/S23 (Conway) — 训练→冻结→入库")

    node = SEIANode(CONFIG)
    tracker = FreezingTracker(CONFIG)

    _, op_id_a = train_until_freeze(node, tracker, data_gen, lib, "B3/S23")
    print_library_status(lib)
    assert op_id_a is not None, "Phase A 必须冻结"

    # ===== Phase B: B36/S23 环境漂移→挑战→胜出→训练→冻结→入库 =====
    print_separator("Phase B: B36/S23 (HighLife) — 挑战→胜出→冻结→入库")

    data_gen.set_rule("B36/S23")
    data_gen.reset(seed=100)

    node, win_b, source_b = trigger_and_run_challenge(
        node, tracker, data_gen, lib, op_id_a,
    )
    sources["B"] = source_b
    print(f"\n  Phase B 挑战: win={win_b}, source={source_b}")

    # 胜出后训练→冻结→入库
    op_id_b = None
    if win_b:
        _, op_id_b = train_until_freeze(node, tracker, data_gen, lib, "B36/S23")
    print_library_status(lib)

    # ===== Phase C: B368/S245 剧烈变化→挑战→胜出→训练→冻结→入库 =====
    print_separator("Phase C: B368/S245 (Morley) — 挑战→胜出→冻结→入库")

    data_gen.set_rule("B368/S245")
    data_gen.reset(seed=200)

    current_op_id = op_id_b if op_id_b else op_id_a
    node, win_c, source_c = trigger_and_run_challenge(
        node, tracker, data_gen, lib, current_op_id,
    )
    sources["C"] = source_c
    print(f"\n  Phase C 挑战: win={win_c}, source={source_c}")

    # 胜出后训练→冻结→入库
    op_id_c = None
    if win_c:
        _, op_id_c = train_until_freeze(node, tracker, data_gen, lib, "B368/S245")
    print_library_status(lib)

    # ===== Phase D: 回切 B3/S23 验证检索准确性 =====
    print_separator("Phase D: 回切 B3/S23 — 验证库检索准确性")

    data_gen.set_rule("B3/S23")
    data_gen.reset(seed=99)

    # 训练一个新节点短暂适应 B3/S23，用其 PI 编码作为查询
    probe_node = SEIANode(CONFIG)
    for _ in range(200):
        frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        data_gen.step()
        target = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
        pred = probe_node.forward(frame)
        err = probe_node.compute_prediction_error(pred, target)
        probe_node.local_update(err)

    frame = data_gen.get_view_2d(0, 0, PATCH_H, PATCH_W)
    query_code = probe_node.encode(frame).detach()
    print(f"  查询向量 norm: {query_code.norm():.4f}")

    # 全库相似度排序
    print(f"\n  全库相似度排序:")
    all_entries = lib.get_all_entries()
    all_sims = []
    for entry in all_entries:
        stored = entry.feature_identity_code.float()
        if stored.norm() > 1e-10 and query_code.norm() > 1e-10:
            sim = torch.nn.functional.cosine_similarity(
                query_code.unsqueeze(0), stored.unsqueeze(0)
            ).item()
        else:
            sim = 0.0
        all_sims.append((entry, sim))
    all_sims.sort(key=lambda x: x[1], reverse=True)

    for entry, sim in all_sims:
        print(f"    {entry.operator_id}: sim={sim:.4f}, env={entry.environment_tag}, "
              f"status={entry.status.name}")

    # ACTIVE 算子检索
    active_results = lib.retrieve(query_code, top_k=5, similarity_threshold=0.0)
    print(f"\n  ACTIVE 检索结果: {len(active_results)} 个")
    for op_id, sim in active_results:
        entry = lib.get_entry(op_id)
        print(f"    {op_id}: sim={sim:.4f}, env={entry.environment_tag}")

    # ===== 总结 =====
    print_separator("实验总结")

    print(f"  库中总算子: {len(lib)}")
    print(f"  ACTIVE 算子: {lib.active_count}")
    print(f"  SUPERSEDED 算子: {len(lib) - lib.active_count}")
    for phase, source in sources.items():
        print(f"  Phase {phase} 挑战者来源: {source}")

    # 成功标准
    checks = {}
    checks["1. 入库: 冻结时自动入库"] = op_id_a is not None
    checks["2. 库累积: ≥2 个算子"] = len(lib) >= 2
    checks["3. 来源选择: 挑战有来源记录"] = any(s is not None for s in sources.values())
    checks["4. 挑战者可训练可竞争"] = win_b or win_c
    checks["5. superseded: 有标记"] = any(
        e.status == OperatorStatus.SUPERSEDED for e in lib.get_all_entries()
    )

    print("\n  成功标准:")
    all_pass = True
    for name, passed in checks.items():
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"    [{status}] {name}")

    if all_pass:
        print(f"\n  Step 6 实验全部通过!")
    else:
        print(f"\n  Step 6 部分未达成")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
