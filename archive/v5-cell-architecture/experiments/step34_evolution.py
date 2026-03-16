"""Step 34: 自演化验证 — ShiftSequence → Rule110

验证目标:
S1: Phase 1 误差下降（final < initial × 0.5）
S2: Phase 1 触发冻结（freeze_events >= 1）
S3: Phase 2 触发 EXPAND（expand_events >= 1）
S4: Phase 2 后半段误差 < 前半段（持续学习）
S5: 无崩溃（cells >= 1）

用法:
    bash -c 'source /root/gaojian/seia_env/enable && PYTHONUNBUFFERED=1 python3 experiments/step34_evolution.py'
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data import ShiftSequenceGenerator, Rule110Generator
from experiments.evolution_runner import Phase, ShiftAdapter, EvolutionRunner


def make_shift():
    return ShiftAdapter(ShiftSequenceGenerator(width=32))


def make_rule110():
    return Rule110Generator(width=32)


def check_criteria(results):
    """检查成功标准"""
    p1, p2 = results[0], results[1]
    criteria = {
        "S1 Phase1 误差下降": p1.final_error < p1.initial_error * 0.5,
        "S2 Phase1 触发冻结": p1.freeze_events >= 1,
        "S3 Phase2 触发 EXPAND": p2.expand_events >= 1,
        "S4 Phase2 后半段学习": p2.second_half_error < p2.first_half_error,
        "S5 无崩溃": p1.cell_count >= 1 and p2.cell_count >= 1,
    }
    print(f"\n{'=' * 50}")
    print("成功标准检查")
    print(f"{'=' * 50}")
    all_pass = True
    for name, passed in criteria.items():
        status = "PASS" if passed else "FAIL"
        print(f"  {status}: {name}")
        if not passed:
            all_pass = False
    print(f"\n{'全部通过!' if all_pass else '有失败项，需分析原因。'}")
    return all_pass


if __name__ == "__main__":
    # obs_dim = 2 * width（[current | next] 拼接）
    phases = [
        Phase(name="ShiftSequence", generator_fn=make_shift, steps=1000, obs_dim=64),
        Phase(name="Rule110", generator_fn=make_rule110, steps=1000, obs_dim=64),
    ]
    runner = EvolutionRunner(device="auto")
    results = runner.run(phases, seed_width=8)
    check_criteria(results)
