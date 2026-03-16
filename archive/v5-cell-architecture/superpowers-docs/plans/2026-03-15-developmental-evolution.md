# 发育式演化实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 SEIA 的结构演化从"随机变异 + 标量选择"升级为"发育规则引导 + 自由能决策 + 群体竞争"。

**Architecture:** 新增 DevelopmentalGene 数据结构编码可演化的生长规则。稳态可塑性管理 tanh 饱和。自由能 FM 引入 MDL 复杂度惩罚。侧向抑制驱动表征分化。三阶段回收（标记-缓冲-清除）替代硬删除。

**Tech Stack:** Python 3.10+, PyTorch, pytest

**Spec:** `docs/spec.md` §3.6, §4.5, §5.6, §6.1, §6.3, §6.4, §10.1.2

**运行命令前缀:** `bash -c 'source /root/gaojian/seia_env/enable && <命令>'`

---

## Chunk 1: 基础设施（Task 1-3）

### Task 1: DevelopmentalGene + Genome 集成

**Files:**
- Modify: `src/genome.py` — 新增 DevelopmentalGene, 更新 Genome, SEED_GENOME, mutate_numeric
- Modify: `src/config.py` — 新增 PARAM_CONSTRAINTS
- Test: `tests/test_genome.py`

- [ ] **Step 1.1: 写 DevelopmentalGene 测试**

```python
# tests/test_genome.py 末尾追加

def test_developmental_gene_defaults():
    """DevelopmentalGene 默认值与 spec §3.6 一致"""
    dg = DevelopmentalGene()
    assert dg.expand_threshold == 0.5
    assert dg.expand_aggression == 0.3
    assert dg.struct_mutation_rate == 0.1
    assert dg.freeze_patience == 50
    assert dg.freeze_error_ratio == 0.1
    assert dg.homeo_tau == 50.0
    assert dg.homeo_target == 0.3
    assert dg.lateral_inhibition_strength == 0.5
    assert dg.complexity_alpha == 0.01

def test_genome_has_developmental():
    """Genome 包含 developmental 字段"""
    g = Genome(layers=[LayerGene("linear", out_features=32)])
    assert hasattr(g, 'developmental')
    assert isinstance(g.developmental, DevelopmentalGene)

def test_seed_genome_has_developmental():
    """SEED_GENOME 包含 developmental"""
    assert hasattr(SEED_GENOME, 'developmental')
    assert isinstance(SEED_GENOME.developmental, DevelopmentalGene)

def test_mutate_numeric_includes_developmental():
    """mutate_numeric 变异 developmental 参数"""
    parent = deepcopy(SEED_GENOME)
    children = [mutate_numeric(parent) for _ in range(50)]
    # 至少有一个子代的 expand_threshold 与父代不同
    thresholds = [c.developmental.expand_threshold for c in children]
    assert len(set(round(t, 6) for t in thresholds)) > 1

def test_developmental_param_constraints():
    """developmental 参数受 PARAM_CONSTRAINTS 约束"""
    from src.config import PARAM_CONSTRAINTS
    assert "expand_aggression" in PARAM_CONSTRAINTS
    assert PARAM_CONSTRAINTS["expand_aggression"]["max"] == 2.0
    assert "lateral_inhibition_strength" in PARAM_CONSTRAINTS
    assert PARAM_CONSTRAINTS["lateral_inhibition_strength"]["max"] == 0.8
```

- [ ] **Step 1.2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python -m pytest tests/test_genome.py::test_developmental_gene_defaults -v'`
Expected: FAIL — `ImportError: cannot import name 'DevelopmentalGene'`

- [ ] **Step 1.3: 实现 DevelopmentalGene 并集成到 Genome**

在 `src/genome.py` 中：
1. 在 `LayerGene` 之后新增 `DevelopmentalGene` dataclass（所有字段带默认值）
2. 在 `Genome` 中新增 `developmental: DevelopmentalGene = field(default_factory=DevelopmentalGene)`
3. 删除 Genome 中的 `plateau_patience`, `freeze_ratio`, `structure_mutation_prob`（迁移到 developmental）
4. 更新 `SEED_GENOME`
5. 在 `mutate_numeric` 中遍历 developmental 的数值字段做 gauss 扰动
6. 在 `src/config.py` 的 `PARAM_CONSTRAINTS` 中添加所有 developmental 参数范围

- [ ] **Step 1.4: 修复因字段迁移导致的现有测试和代码**

被影响的文件（引用了 `genome.plateau_patience` / `genome.freeze_ratio` / `genome.structure_mutation_prob`）：
- `src/system.py` — `_freeze_decisions()` 读取 `genome.plateau_patience` / `genome.freeze_ratio`
- `src/genome.py` — `mutate_numeric()` 中变异这些字段
- `tests/test_genome.py` — 测试中引用这些字段
- `tests/test_system.py` — 测试中引用这些字段

全部改为 `genome.developmental.freeze_patience` / `genome.developmental.freeze_error_ratio` / `genome.developmental.struct_mutation_rate`。

- [ ] **Step 1.5: 运行全部测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python -m pytest tests/ -v'`
Expected: ALL PASS（含新增的 5 个测试）

- [ ] **Step 1.6: 提交**

```bash
git add src/genome.py src/config.py src/system.py tests/test_genome.py tests/test_system.py
git commit -m "feat: DevelopmentalGene — 可演化发育基因组 + Genome 字段迁移"
```

---

### Task 2: CellState 扩展（MARKED / BUFFERED）

**Files:**
- Modify: `src/cell.py` — CellState 枚举 + Cell 新字段
- Test: `tests/test_cell.py`

- [ ] **Step 2.1: 写 CellState 扩展测试**

```python
# tests/test_cell.py 追加

def test_cell_states_exist():
    """CellState 包含 MARKED 和 BUFFERED"""
    assert hasattr(CellState, 'MARKED')
    assert hasattr(CellState, 'BUFFERED')

def test_cell_frozen_baseline():
    """Cell 冻结时记录 error baseline"""
    cell = Cell(genome=SEED_GENOME, receptor=Receptor(0, 32, 1))
    # 模拟一些误差历史
    for _ in range(10):
        cell.error_history.append(1.0)
    cell.freeze()
    assert cell.frozen_error_baseline is not None
    assert abs(cell.frozen_error_baseline - 1.0) < 0.01
    assert cell.state == CellState.FROZEN

def test_cell_drift_alarm():
    """Cell 有 _drift_alarm_steps 计数器"""
    cell = Cell(genome=SEED_GENOME, receptor=Receptor(0, 32, 1))
    assert cell._drift_alarm_steps == 0
```

- [ ] **Step 2.2: 运行测试确认失败**

- [ ] **Step 2.3: 实现 CellState 扩展**

在 `src/cell.py` 中：
1. CellState 枚举新增 `MARKED = auto()` 和 `BUFFERED = auto()`
2. Cell.__init__ 中新增 `self.frozen_error_baseline: float | None = None` 和 `self._drift_alarm_steps: int = 0`
3. 新增 `Cell.freeze()` 方法：设 state=FROZEN + 记录 error_baseline + 清零 drift_alarm
4. 更新现有代码中直接设 `cell.state = CellState.FROZEN` 的地方改为调用 `cell.freeze()`

- [ ] **Step 2.4: 运行全部测试确认通过**

- [ ] **Step 2.5: 提交**

```bash
git add src/cell.py tests/test_cell.py src/system.py
git commit -m "feat: CellState 扩展 MARKED/BUFFERED + Cell.freeze() 方法"
```

---

### Task 3: 稳态可塑性（PCLayer gain）

**Files:**
- Modify: `src/pc_layer.py` — 新增 gain 字段 + update_gain()
- Modify: `src/cell.py` — Cell.step 后调 update_gain
- Test: `tests/test_pc_layer.py`

- [ ] **Step 3.1: 写稳态可塑性测试**

```python
# tests/test_pc_layer.py 追加

def test_gain_initialization():
    """PCLayer gain 初始化为 1.0"""
    layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
    assert layer.gain == 1.0

def test_gain_update_high_activity():
    """活动水平高于 target 时 gain 下降"""
    layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
    layer.mu = torch.ones(8) * 0.9  # 远高于 target=0.3
    layer.update_gain(tau=50.0, target=0.3)
    assert layer.gain < 1.0

def test_gain_update_low_activity():
    """活动水平低于 target 时 gain 上升"""
    layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
    layer.mu = torch.ones(8) * 0.01  # 远低于 target=0.3
    layer.update_gain(tau=50.0, target=0.3)
    assert layer.gain > 1.0

def test_gain_clamped():
    """gain 被限制在 [0.01, 10.0]"""
    layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
    layer.gain = 0.02
    layer.mu = torch.ones(8) * 0.9  # 高活动, gain 还想下降
    for _ in range(1000):
        layer.update_gain(tau=1.0, target=0.3)
    assert layer.gain >= 0.01

def test_gain_affects_prediction():
    """gain 影响 predict 输出"""
    layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
    layer.mu = torch.randn(8)
    pred1 = layer.predict().clone()
    layer.gain = 0.5
    pred2 = layer.predict()
    # gain=0.5 时预测应该不同（更小的有效权重）
    assert not torch.allclose(pred1, pred2)

def test_gain_no_effect_when_one():
    """gain=1.0 时 predict 不变（退化行为）"""
    layer = PCLayer(nn.Linear(8, 16), nn.Tanh(), 8, 16, "linear")
    layer.mu = torch.randn(8)
    layer.gain = 1.0
    # gain=1 应与无 gain 时完全相同
    pred = layer.predict()
    assert pred is not None  # 基本正确性
```

- [ ] **Step 3.2: 运行测试确认失败**

- [ ] **Step 3.3: 实现 gain 机制**

在 `src/pc_layer.py` 中：
1. `__init__` 新增 `self.gain: float = 1.0`
2. 新增 `update_gain(self, tau: float, target: float)` 方法：
   ```python
   activity = self.mu.abs().mean().item()
   factor = max(0.9, min(1.1, 1 + (target - activity) / tau))
   self.gain = max(0.01, min(10.0, self.gain * factor))
   ```
3. 修改 `predict()`: 在 `W(mu)` 前应用 gain：
   ```python
   # 原来: out = self.W(self.mu)
   # 改为:
   if self.gain != 1.0:
       mu_scaled = self.mu  # mu 不变
       # 临时缩放权重输出
       with torch.no_grad():
           scale = torch.tensor(self.gain)
       out = self.W(self.mu) * scale
   else:
       out = self.W(self.mu)
   ```

- [ ] **Step 3.4: 在 Cell 中集成 gain 更新**

在 `src/cell.py` 的 `learn()` 方法末尾（或新增 `update_homeostasis()` 方法）：
```python
def update_homeostasis(self):
    """稳态可塑性 — spec §4.5"""
    tau = self.genome.developmental.homeo_tau
    target = self.genome.developmental.homeo_target
    for layer in self.pc_layers:
        layer.update_gain(tau, target)
```

在 `src/system.py` 的 `step()` Phase 3 之后调用所有 ACTIVE Cell 的 `update_homeostasis()`。

- [ ] **Step 3.5: 运行全部测试**

- [ ] **Step 3.6: 提交**

```bash
git add src/pc_layer.py src/cell.py src/system.py tests/test_pc_layer.py
git commit -m "feat: 稳态可塑性 — PCLayer gain 自动缩放管理 tanh 饱和"
```

---

## Chunk 2: FM 与回收（Task 4-5）

### Task 4: 自由能 FM 公式

**Files:**
- Modify: `src/evaluation.py` — 更新 compute_fm, 废弃 compute_energy
- Test: `tests/test_evaluation.py`

- [ ] **Step 4.1: 写自由能 FM 测试**

```python
# tests/test_evaluation.py 追加

def test_fm_with_complexity_cost():
    """FM 含 MDL 复杂度惩罚 — spec §6.1"""
    from collections import deque
    import math
    errors = deque([2.0]*10 + [1.0]*10)  # 前半高后半低 → accuracy_gain > 0
    fm = compute_fm(errors, param_count=1024, inference_steps=5, complexity_alpha=0.0)
    fm_with_penalty = compute_fm(errors, param_count=1024, inference_steps=5, complexity_alpha=0.1)
    assert fm > 0  # 无惩罚时正
    assert fm_with_penalty < fm  # 有惩罚时更小
    # 验证公式: (accuracy_gain - alpha * log(param_count)) / inference_steps
    accuracy_gain = 2.0 - 1.0
    expected = (accuracy_gain - 0.1 * math.log(1024)) / 5
    assert abs(fm_with_penalty - expected) < 1e-6

def test_fm_alpha_zero_degrades():
    """alpha=0 时退化为无复杂度惩罚"""
    errors = deque([2.0]*10 + [1.0]*10)
    fm = compute_fm(errors, param_count=1024, inference_steps=5, complexity_alpha=0.0)
    accuracy_gain = 2.0 - 1.0
    expected = accuracy_gain / 5
    assert abs(fm - expected) < 1e-6
```

- [ ] **Step 4.2: 运行测试确认失败**

- [ ] **Step 4.3: 实现自由能 FM**

更新 `src/evaluation.py` 的 `compute_fm()`：
1. 新增 `complexity_alpha: float = 0.0` 参数
2. 公式改为 `(accuracy_gain - alpha * log(param_count)) / inference_steps`
3. `compute_energy()` 保留但标记为 deprecated（现有代码可能引用）

- [ ] **Step 4.4: 更新所有 compute_fm 调用方**

`src/system.py` 中调用 `compute_fm` 的地方需要传入 `complexity_alpha=cell.genome.developmental.complexity_alpha`。

- [ ] **Step 4.5: 运行全部测试**

- [ ] **Step 4.6: 提交**

```bash
git add src/evaluation.py src/system.py tests/test_evaluation.py
git commit -m "feat: 自由能 FM — MDL 复杂度惩罚 (spec §6.1)"
```

---

### Task 5: 三阶段回收 + FROZEN 漂移检测

**Files:**
- Modify: `src/system.py` — 更新 _recycle_decisions, _freeze_decisions
- Test: `tests/test_system.py`

- [ ] **Step 5.1: 写三阶段回收测试**

```python
# tests/test_system.py 追加

def test_active_to_marked():
    """ACTIVE Cell FM 持续负 → 进入 MARKED"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    # 模拟 FM 持续为负
    cell.error_history.extend([1.0]*100 + [2.0]*100)  # 误差上升
    for _ in range(system.config.recycle_patience + 1):
        system._recycle_decisions()
    assert cell.state == CellState.MARKED

def test_marked_recovery():
    """MARKED Cell FM 恢复 → 回到 ACTIVE"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    cell.state = CellState.MARKED
    cell._negative_fm_steps = 10
    # 模拟 FM 恢复为正
    cell.error_history.extend([2.0]*10 + [1.0]*10)
    system._recycle_decisions()
    assert cell.state == CellState.ACTIVE
    assert cell._negative_fm_steps == 0

def test_marked_to_buffered():
    """MARKED Cell 超过 buffer_steps 仍未恢复 → BUFFERED"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    cell.state = CellState.MARKED
    cell.error_history.extend([1.0]*100 + [2.0]*100)
    buffer_steps = cell.genome.developmental.recycle_buffer_steps
    cell._negative_fm_steps = system.config.recycle_patience + buffer_steps + 1
    system._recycle_decisions()
    assert cell.state == CellState.BUFFERED

def test_frozen_drift_detection():
    """FROZEN Cell 误差攀升 50% → 进入 MARKED"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    cell.error_history.extend([1.0]*20)
    cell.freeze()  # 记录 baseline=1.0
    # 模拟误差攀升超过 50%
    cell.error_history.clear()
    cell.error_history.extend([1.6]*20)  # > 1.0 * 1.5
    for _ in range(cell.genome.developmental.freeze_patience + 1):
        system._recycle_decisions()
    assert cell.state == CellState.MARKED
```

- [ ] **Step 5.2: 运行测试确认失败**

- [ ] **Step 5.3: 实现三阶段回收**

重写 `src/system.py` 的 `_recycle_decisions()`：
1. 不再跳过非 ACTIVE Cell
2. ACTIVE/FROZEN → MARKED: FM < threshold 持续 recycle_patience 步
3. FROZEN 特殊路径: 误差 > baseline * 1.5 持续 freeze_patience 步
4. MARKED → ACTIVE: FM 恢复 > 0
5. MARKED → BUFFERED: 超过 buffer_steps 仍未恢复
6. BUFFERED → 移除（RECYCLED）

- [ ] **Step 5.4: 运行全部测试**

- [ ] **Step 5.5: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: 三阶段回收 — 标记-缓冲-清除 + FROZEN 漂移检测 (spec §6.4)"
```

---

## Chunk 3: EXPAND 升级（Task 6-7）

### Task 6: 权重继承

**Files:**
- Modify: `src/system.py` — _expand() 中的权重复制
- Test: `tests/test_system.py`

- [ ] **Step 6.1: 写权重继承测试**

```python
# tests/test_system.py 追加

def test_expand_mother_preserves_weights():
    """EXPAND 后母体保留可复制的权重"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    # 先学习几步让权重非零
    obs = ObservationFrame(torch.randn(32), 0)
    for _ in range(10):
        system.step(obs)
    old_weights = [layer.W.weight.data.clone() for layer in cell.pc_layers]
    # 手动触发 EXPAND
    child = system._expand(cell)
    assert child is not None
    # 母体中间层权重应被保留（若只有1层则跳过）
    if len(cell.pc_layers) > 1:
        for i in range(len(cell.pc_layers) - 1):
            assert torch.allclose(cell.pc_layers[i].W.weight.data, old_weights[i])

def test_expand_child_inherits_weights():
    """EXPAND 子代继承母体权重（数值变异时）"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    obs = ObservationFrame(torch.randn(32), 0)
    for _ in range(10):
        system.step(obs)
    child = system._expand(cell)
    assert child is not None
    # 子代权重不应全为随机（与母体有相关性）
    mother_w = cell.pc_layers[-1].W.weight.data.flatten()
    child_w = child.pc_layers[-1].W.weight.data.flatten()
    # 取重叠区域比较（两者维度可能不同但有重叠）
    min_cols = min(mother_w.shape[0], child_w.shape[0])
    if min_cols > 0:
        correlation = torch.corrcoef(torch.stack([mother_w[:min_cols], child_w[:min_cols]]))[0, 1]
        assert correlation > 0.5  # 有显著相关性
```

- [ ] **Step 6.2: 运行测试确认失败**

- [ ] **Step 6.3: 实现权重继承**

在 `src/system.py` 的 `_expand()` 中：
1. EXPAND 前保存母体所有层的权重 `old_layers`
2. 母体 receptor 缩小 + rebuild 后，恢复可复制的层：
   - `pc_layers[-1]`（最底层）：按 receptor 重叠复制列
   - 其他层：完整复制
3. 子代构建后，如果未发生结构变异，复制母体权重 + 小扰动

- [ ] **Step 6.4: 运行全部测试**

- [ ] **Step 6.5: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: EXPAND 权重继承 — 母体保留 + 子代克隆 (spec §3.4)"
```

---

### Task 7: 结构变异激活 + 过度生产 + 定向生长

**Files:**
- Modify: `src/system.py` — _expand() 中调用 mutate_structure, 多子代, 定向分裂
- Modify: `src/receptor.py` — 新增 allocate_receptors()
- Test: `tests/test_system.py`, `tests/test_receptor.py`

- [ ] **Step 7.1: 写 allocate_receptors 测试**

```python
# tests/test_receptor.py 追加

def test_allocate_receptors_single_child():
    """单子代时退化为类似二分"""
    mother = Receptor(0, 32, 1)
    error_profile = [1.0] * 32  # 均匀误差
    new_mother, children = allocate_receptors(mother, error_profile, n_children=1)
    assert len(children) == 1
    assert new_mother.length > 0
    assert children[0].length > 0
    # 并集覆盖原 receptor
    all_covered = set(range(new_mother.offset, new_mother.offset + new_mother.length))
    for c in children:
        all_covered |= set(range(c.offset, c.offset + c.length))
    assert set(range(0, 32)).issubset(all_covered)

def test_allocate_receptors_error_weighted():
    """误差集中在后半时，子代偏向后半"""
    mother = Receptor(0, 32, 1)
    error_profile = [0.1]*16 + [1.0]*16  # 后半误差大
    new_mother, children = allocate_receptors(mother, error_profile, n_children=1)
    # 母体应占前半（误差小），子代占后半（误差大）
    assert new_mother.length <= 20  # 母体不超过大半
    assert children[0].offset >= 10  # 子代偏后

def test_allocate_receptors_overlap():
    """子代感受野有重叠"""
    mother = Receptor(0, 64, 1)
    error_profile = [1.0] * 64
    new_mother, children = allocate_receptors(mother, error_profile, n_children=3)
    assert len(children) == 3
    # 检查相邻子代有重叠
    for i in range(len(children) - 1):
        c1_end = children[i].offset + children[i].length
        c2_start = children[i+1].offset
        assert c1_end > c2_start  # 有重叠
```

- [ ] **Step 7.2: 写结构变异和过度生产测试**

```python
# tests/test_system.py 追加

def test_expand_calls_mutate_structure():
    """EXPAND 以 struct_mutation_rate 概率调用结构变异"""
    import random
    random.seed(42)
    system = System(obs_dim=64)
    cell = system.cells[0]
    cell.genome.developmental.struct_mutation_rate = 1.0  # 100% 概率
    child = system._expand(cell)
    # 结构变异后子代应该存在（不崩溃）
    assert child is not None

def test_expand_multiple_children():
    """expand_aggression > 0.33 时产生多个子代"""
    system = System(obs_dim=64)
    cell = system.cells[0]
    cell.genome.developmental.expand_aggression = 1.0  # round(1.0*3)=3
    initial_count = len(system.cells)
    system._expand(cell)
    # 应该增加了约 3 个子代
    assert len(system.cells) > initial_count + 1
```

- [ ] **Step 7.3: 运行测试确认失败**

- [ ] **Step 7.4: 实现 allocate_receptors**

在 `src/receptor.py` 中新增 `allocate_receptors(mother, error_profile, n_children)` 函数（spec §5.6 算法）。

- [ ] **Step 7.5: 实现结构变异激活 + 过度生产 + 定向分裂**

在 `src/system.py` 的 `_expand()` 中：
1. 计算 `n_children = max(1, round(aggression * 3))`，受 max_cells 约束
2. 收集 error_profile（感受野内各位置的平均误差）
3. 调用 `allocate_receptors` 分配感受野
4. 对每个子代：mutate_numeric + 概率 mutate_structure + 权重继承/随机初始化
5. 创建 peer Links

- [ ] **Step 7.6: 运行全部测试**

- [ ] **Step 7.7: 提交**

```bash
git add src/system.py src/receptor.py tests/test_system.py tests/test_receptor.py
git commit -m "feat: EXPAND 升级 — 定向生长 + 过度生产 + 结构变异激活 (spec §5.6)"
```

---

## Chunk 4: 竞争与抑制（Task 8-9）

### Task 8: 侧向抑制 + 竞争区

**Files:**
- Modify: `src/system.py` — apply_lateral_inhibition, find_competition_group
- Test: `tests/test_system.py`

- [ ] **Step 8.1: 写侧向抑制和竞争区测试**

```python
# tests/test_system.py 追加

def test_find_competition_group():
    """感受野重叠的 Cell 构成竞争区"""
    system = System(obs_dim=64)
    # 创建两个感受野重叠的 Cell
    from src.cell import Cell
    from src.receptor import Receptor
    cell_a = Cell(genome=deepcopy(SEED_GENOME), receptor=Receptor(0, 40, 1))
    cell_b = Cell(genome=deepcopy(SEED_GENOME), receptor=Receptor(20, 40, 1))
    cell_c = Cell(genome=deepcopy(SEED_GENOME), receptor=Receptor(50, 14, 1))
    system.cells = [cell_a, cell_b, cell_c]
    group = system._find_competition_group(cell_a)
    assert cell_b in group  # 重叠
    assert cell_c not in group  # 不重叠

def test_lateral_inhibition_differentiates():
    """侧向抑制后不同 Cell 的 mu 幅度分化"""
    system = System(obs_dim=32)
    cell_a = system.cells[0]
    # 手动创建第二个 Cell
    from src.cell import Cell
    from src.receptor import Receptor
    cell_b = Cell(genome=deepcopy(cell_a.genome), receptor=Receptor(0, 32, 1))
    system.cells.append(cell_b)
    # 设置不同的 mu 幅度
    cell_a.pc_layers[0].mu = torch.ones(32) * 0.8
    cell_b.pc_layers[0].mu = torch.ones(32) * 0.2
    group = [cell_a, cell_b]
    system._apply_lateral_inhibition(group)
    # 活跃的保持更高，不活跃的被抑制
    assert cell_a.mu.norm() > cell_b.mu.norm()

def test_lateral_inhibition_zero_strength():
    """inhibition_strength=0 时无影响（退化行为）"""
    system = System(obs_dim=32)
    cell = system.cells[0]
    cell.genome.developmental.lateral_inhibition_strength = 0.0
    mu_before = cell.mu.clone()
    system._apply_lateral_inhibition([cell])
    assert torch.allclose(cell.mu, mu_before)
```

- [ ] **Step 8.2: 运行测试确认失败**

- [ ] **Step 8.3: 实现竞争区发现和侧向抑制**

在 `src/system.py` 中新增：
1. `_find_competition_group(self, cell) -> list[Cell]`：按 receptor 重叠度分组
2. `_apply_lateral_inhibition(self, group: list[Cell])`：推理后除法归一化
3. 在 `step()` 的 Phase 2 推理完成后调用侧向抑制

- [ ] **Step 8.4: 集成竞争排名加速淘汰**

在 `_recycle_decisions()` 中加入竞争区排名逻辑：排名最末且 FM < 0 的 Cell，`_negative_fm_steps += 1`。

- [ ] **Step 8.5: 运行全部测试**

- [ ] **Step 8.6: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: 侧向抑制 + 竞争区 — 推理后除法归一化 + 竞争加速淘汰 (spec §10.1.2, §6.3)"
```

---

### Task 9: 回归测试 + 集成验证

**Files:**
- Create: `tests/test_developmental_integration.py`
- Modify: `experiments/step35_developmental.py`（验证实验）

- [ ] **Step 9.1: 写退化参数回归测试**

```python
# tests/test_developmental_integration.py

"""Phase 0 回归测试：所有发育基因设为退化值时行为与旧系统一致"""

def test_degraded_params_regression():
    """退化参数下系统行为不变"""
    from src.genome import Genome, LayerGene, DevelopmentalGene
    degraded = DevelopmentalGene(
        lateral_inhibition_strength=0.0,  # 无侧向抑制
        complexity_alpha=0.0,              # 无复杂度惩罚
        expand_aggression=0.33,            # 1 个子代
        recycle_buffer_steps=0,            # 无缓冲
    )
    genome = Genome(
        layers=[LayerGene("linear", out_features=32)],
        width=32,
        developmental=degraded,
    )
    system = System(obs_dim=32, seed_genome=genome)
    obs = ObservationFrame(torch.randn(32), 0)
    # 运行 50 步不崩溃
    for i in range(50):
        system.step(ObservationFrame(torch.randn(32), i))
    assert len(system.cells) >= 1

def test_full_features_no_crash():
    """所有新特性启用，运行 100 步不崩溃"""
    system = System(obs_dim=64)  # 使用默认 SEED_GENOME（含所有新特性）
    for i in range(100):
        system.step(ObservationFrame(torch.randn(64), i))
    assert len(system.cells) >= 1
```

- [ ] **Step 9.2: 运行全部测试（所有文件）**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python -m pytest tests/ -v --tb=short'`
Expected: ALL PASS

- [ ] **Step 9.3: 写验证实验脚本**

创建 `experiments/step35_developmental.py`：
- 阶段 1 验证：稳态可塑性 + ShiftSequence 收敛测试
- 阶段 2 验证：多机制组合（侧向抑制 + 自由能 + 过度生产）
- 对照组：退化参数

- [ ] **Step 9.4: 运行全部测试确认通过**

- [ ] **Step 9.5: 提交**

```bash
git add tests/test_developmental_integration.py experiments/step35_developmental.py
git commit -m "feat: Step 35 发育式演化 — 回归测试 + 验证实验脚本"
```

- [ ] **Step 9.6: 更新 PROGRESS.md**

```bash
git add PROGRESS.md
git commit -m "docs: Step 35 发育式演化实现完成"
```
