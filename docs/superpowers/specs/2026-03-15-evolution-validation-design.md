# 自演化验证框架设计

## 目标
验证 SEIA 自演化机制端到端可工作：从 seed 出发，通过 EXPAND/冻结/淘汰自动适应数据，环境切换后能重新适应。

## 范围
- 当前 Step：ShiftSequence → Rule110（最小验证）
- 后续路线图：GameOfLife → HeatDiffusion → ReactionDiffusion（渐进验证）

## 一、自动冻结机制

### 触发条件（同时满足）

1. FM > 0（有贡献）
2. 误差方差 < `baseline_mean × freeze_ratio` 持续 `plateau_patience` 步（已收敛到平台期）
3. Cell 已完成 EXPAND warmup（`_warmup_done = True`）

### 实现

Cell 新增 `_plateau_steps: int = 0` 计数器。

在 `System._structure_decisions()` 中，淘汰之后、EXPAND 之前，插入 `_freeze_decisions()`：

```
for each ACTIVE cell:
    variance = var(error_history[-20:])
    if warmup_done and variance < baseline_mean * freeze_ratio:
        _plateau_steps += 1
    else:
        _plateau_steps = 0

    if _plateau_steps >= plateau_patience and FM > 0:
        cell.state = FROZEN
        log: [step=N] FREEZE cell_id (FM=x, plateau=y)
```

冻结效果（已有）：Cell.learn() 跳过权重更新，推理仍正常。

### 涉及文件
- `system.py`：新增 `_freeze_decisions()` 方法
- `cell.py`：新增 `_plateau_steps: int = 0`

## 二、环境切换 Runner

### 核心数据结构

```python
@dataclass
class Phase:
    name: str                    # "ShiftSequence" / "Rule110"
    generator_fn: Callable       # 返回数据生成器的工厂函数
    steps: int                   # 该阶段运行步数
    obs_dim: int                 # 观察维度

@dataclass
class PhaseMetrics:
    phase_name: str
    step_range: tuple[int, int]
    final_error: float
    cell_count: int
    frozen_count: int
    expand_events: int
    recycle_events: int
    freeze_events: int
```

### EvolutionRunner

- `run(phases, system_config, seed_genome)` → 顺序执行各 Phase，**同一个 System 实例贯穿始终**（不重置）
- 每步记录误差、cell 数量
- 监听结构事件（EXPAND/FREEZE/RECYCLE），通过比较 step 前后 cells 列表和状态检测
- Phase 切换时打印分隔线 + 上一阶段 PhaseMetrics 摘要
- 运行结束输出全阶段对比表格

### 事件检测方式

不修改 System 内部，在 runner 层检测：
- EXPAND：step 后 `len(cells)` 增加
- FREEZE：step 后有 Cell 状态变为 FROZEN
- RECYCLE：step 后 `len(cells)` 减少

### 与现有 ExperimentRunner 的关系

独立文件 `experiments/evolution_runner.py`，不修改现有 runner。职责不同：
- ExperimentRunner：参数扫描，每次重建 System
- EvolutionRunner：连续演化，一个 System 贯穿

### 涉及文件
- 新建 `experiments/evolution_runner.py`

## 三、验证实验

### Phase 序列

```
Phase 1: ShiftSequence(width=16) × 500 步
  → 验证：单 Cell 能学会，误差下降

Phase 2: ShiftSequence(width=16) × 500 步（继续同数据）
  → 验证：Cell 冻结触发（已收敛 + FM>0）

Phase 3: Rule110(width=32) × 1000 步
  → 验证：EXPAND 触发 + 新 Cell 适应 + 旧 Cell SI 保护或淘汰
```

### Seed 配置

- width=8（故意小，迫使演化）
- 单层 linear + tanh
- inference_steps=5
- device="auto"

### 成功标准

| # | 标准 | 检测 |
|---|------|------|
| S1 | Phase 1 误差下降 | final_error < initial_error × 0.5 |
| S2 | Phase 2 触发冻结 | frozen_count >= 1 |
| S3 | Phase 3 触发 EXPAND | expand_events >= 1 |
| S4 | Phase 3 误差下降 | 后半段误差 < 前半段 |
| S5 | 无崩溃 | 全程无异常，cells >= 1 |

### 事件日志格式

```
[step=150] FREEZE cell_0 (FM=0.003, plateau=50)
[step=520] EXPAND cell_0 → cell_1 (receptor: 32→16+16)
[step=890] RECYCLE cell_1 (FM=-0.001, SI=0.1, AP=0.002)
```

### 涉及文件
- 新建 `experiments/step34_evolution.py`

## 涉及文件汇总

| 文件 | 改动 |
|------|------|
| `src/system.py` | 新增 `_freeze_decisions()` |
| `src/cell.py` | 新增 `_plateau_steps` |
| `experiments/evolution_runner.py` | 新建 |
| `experiments/step34_evolution.py` | 新建 |
| `tests/test_system.py` | 冻结测试 |
| `tests/test_evolution_runner.py` | runner 测试 |

## 成功标准
- 自动冻结在收敛时触发
- 现有 139 测试不回归
- 验证实验 S1-S5 全部通过
- 事件日志清晰可读
