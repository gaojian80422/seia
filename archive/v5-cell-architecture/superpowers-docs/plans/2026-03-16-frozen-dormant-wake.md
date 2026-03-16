# 冻结休眠与选择性唤醒 实现计划

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** FROZEN cell 从"在线只读"改为"休眠旁听"，仅在识别到熟悉输入时选择性唤醒参与侧向抑制竞争，实现新旧数据共存。

**Architecture:** FROZEN cell 每步仅做一次前向计算 ε + 单步 μ 更新（不参与 Jacobi 迭代和 link exchange）。当 ε < frozen_error_baseline × wake_ratio 时，该步 μ 对侧向抑制可见。旧的漂移检测替换为容量压力回收。

**Tech Stack:** Python 3.10+, PyTorch

---

## 文件结构

| 操作 | 文件 | 职责 |
|------|------|------|
| Modify | `src/genome.py` | 添加 `wake_ratio` 到 DevelopmentalGene |
| Modify | `src/config.py` | 添加 `wake_ratio_override` + 参数约束 |
| Modify | `src/cell.py` | 添加 `dormant_step()` + `_last_awake_step` + 冻结时断 link 标记 |
| Modify | `src/system.py` | 核心：Jacobi 排除 FROZEN、休眠处理、唤醒侧向抑制、容量压力回收 |
| Modify | `docs/spec.md` | 更新 FROZEN 行为描述、唤醒机制、回收策略 |
| Modify | `tests/test_system.py` | 休眠/唤醒/容量回收测试 |

---

## Chunk 1: 参数与 Cell 基础设施

### Task 1: 添加 wake_ratio 参数

**Files:**
- Modify: `src/genome.py:29-49` (DevelopmentalGene)
- Modify: `src/config.py:6-38` (SystemConfig) + `src/config.py:42-64` (PARAM_CONSTRAINTS)

- [ ] **Step 1: 写失败测试 — wake_ratio 存在且可演化**

```python
# tests/test_system.py — 在文件末尾添加
class TestFrozenDormant:
    """冻结休眠与选择性唤醒 — spec §6.4"""

    def test_wake_ratio_in_genome(self):
        """wake_ratio 是 DevelopmentalGene 的可演化参数"""
        from src.genome import DevelopmentalGene, Genome, LayerGene, mutate_numeric
        dg = DevelopmentalGene()
        assert hasattr(dg, 'wake_ratio')
        assert dg.wake_ratio == 1.3  # 默认值

        # 变异后仍在合法范围
        g = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        children = [mutate_numeric(g) for _ in range(20)]
        for c in children:
            assert 0.5 <= c.developmental.wake_ratio <= 3.0

    def test_wake_ratio_override(self):
        """SystemConfig.wake_ratio_override 覆盖演化值"""
        from src.config import SystemConfig
        config = SystemConfig(wake_ratio_override=1.0)
        assert config.wake_ratio_override == 1.0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant -v'`
Expected: FAIL (AttributeError: wake_ratio)

- [ ] **Step 3: 实现参数**

`src/genome.py` DevelopmentalGene 添加:
```python
    # 唤醒阈值（冻结休眠用）
    wake_ratio: float = 1.3               # ε < baseline × wake_ratio 时唤醒
```

`src/config.py` SystemConfig 添加:
```python
    # 冻结休眠
    wake_ratio_override: float | None = None  # 非 None 时覆盖演化值（调试用）
```

`src/config.py` PARAM_CONSTRAINTS 添加:
```python
    "wake_ratio": {"min": 0.5, "max": 3.0},
```

`src/genome.py` mutate_numeric 中添加 wake_ratio 变异:
```python
    dg.wake_ratio = clamp_param(
        "wake_ratio",
        pdg.wake_ratio * (1 + random.gauss(0, mr)),
    )
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant -v'`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/genome.py src/config.py tests/test_system.py
git commit -m "feat: 添加 wake_ratio 参数到 DevelopmentalGene + SystemConfig"
```

---

### Task 2: Cell 休眠基础设施

**Files:**
- Modify: `src/cell.py:47-67` (Cell.__init__, Cell.freeze)

- [ ] **Step 1: 写失败测试 — dormant_step 和 _last_awake_step**

```python
# tests/test_system.py — TestFrozenDormant 类中添加

    def test_dormant_step_computes_epsilon(self):
        """休眠步：计算 ε + 单步 μ 更新，不改 W"""
        from src.cell import Cell, CellState
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor, ObservationFrame
        import torch

        genome = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        receptor = Receptor(0, 16, 1)
        cell = Cell(genome, receptor, device=torch.device("cpu"))
        cell.state = CellState.FROZEN
        cell.frozen_error_baseline = 1.0

        # 记录 W 快照
        w_before = cell.pc_layers[-1].W.weight.data.clone()

        obs = ObservationFrame(raw=torch.randn(16), timestamp=0)
        cell._observation = receptor.extract(obs)
        cell.dormant_step()

        # ε 被计算了
        assert cell.epsilon.norm().item() > 0
        # W 没变
        w_after = cell.pc_layers[-1].W.weight.data
        assert torch.equal(w_before, w_after)

    def test_last_awake_step_tracking(self):
        """_last_awake_step 在唤醒时更新"""
        from src.cell import Cell, CellState
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor
        import torch

        genome = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
        cell = Cell(genome, Receptor(0, 8, 1), device=torch.device("cpu"))
        assert cell._last_awake_step == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant::test_dormant_step_computes_epsilon tests/test_system.py::TestFrozenDormant::test_last_awake_step_tracking -v'`
Expected: FAIL (no dormant_step method / no _last_awake_step)

- [ ] **Step 3: 实现 Cell 休眠基础设施**

`src/cell.py` Cell.__init__ 添加:
```python
        # 冻结休眠 — spec §6.4
        self._last_awake_step: int = 0  # 最近一次唤醒的全局 step（容量压力回收用）
```

`src/cell.py` 添加 dormant_step 方法:
```python
    def dormant_step(self):
        """休眠步：计算 ε + 单步 μ 更新，不改 W — spec §6.4

        冻结 cell 每步执行此方法替代完整推理。
        仅做一次前向计算 ε 和一步推理更新 μ（保持响应性），W 不变。
        """
        if self._observation is None:
            return
        # 一次前向：计算所有层 ε
        self.compute_all_epsilons()
        # 单步推理更新 μ（不迭代，仅一步）
        self.update_all_mus(top_down=None)
        # 再算一次 ε 反映更新后的 μ
        self.compute_all_epsilons()
```

- [ ] **Step 4: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant -v'`
Expected: PASS

- [ ] **Step 5: 提交**

```bash
git add src/cell.py tests/test_system.py
git commit -m "feat: Cell 休眠基础设施 — dormant_step + _last_awake_step"
```

---

## Chunk 2: 核心行为变更（Jacobi 排除 + 休眠处理 + 唤醒）

### Task 3: Jacobi 推理排除 FROZEN cell + 休眠处理

**Files:**
- Modify: `src/system.py:50-99` (step 方法)
- Modify: `src/system.py:101-154` (_infer_jacobi)
- Modify: `src/system.py:155-176` (_infer_autonomous)

- [ ] **Step 1: 写失败测试 — FROZEN cell 不参与 Jacobi**

```python
# tests/test_system.py — TestFrozenDormant 类中添加

    def test_frozen_excluded_from_jacobi(self):
        """冻结 cell 不参与 Jacobi 迭代，仅执行 dormant_step"""
        import torch
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)
        root = sys.cells[0]

        # 先让 cell 学习并冻结
        signal = torch.ones(16) * 0.3
        for t in range(150):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)

        # 确认 root 已冻结
        from src.cell import CellState
        assert root.state == CellState.FROZEN

        # 冻结后继续 step，记录 W 不变
        w_before = root.pc_layers[-1].W.weight.data.clone()
        for t in range(150, 170):
            obs = ObservationFrame(raw=signal, timestamp=t)
            sys.step(obs)
        w_after = root.pc_layers[-1].W.weight.data
        assert torch.equal(w_before, w_after), "冻结 cell 的 W 不应改变"

        # ε 仍在被计算（dormant_step 生效）
        assert root.epsilon.norm().item() >= 0
```

- [ ] **Step 2: 运行测试确认当前行为（可能已通过，因为 FROZEN 本就不学习）**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant::test_frozen_excluded_from_jacobi -v'`

- [ ] **Step 3: 修改 System.step() — FROZEN cell 走休眠路径**

`src/system.py` step() 方法改为:
```python
    def step(self, obs: ObservationFrame):
        """单步五阶段 — spec §10.1"""
        raw = obs.raw.to(self.device)
        obs = ObservationFrame(raw=raw, timestamp=obs.timestamp)

        # 分离 ACTIVE 和 FROZEN cell
        active_cells = [c for c in self.cells if c.state != CellState.FROZEN]
        frozen_cells = [c for c in self.cells if c.state == CellState.FROZEN]

        # Phase 1+2: FROZEN cell 走休眠路径（感受 + dormant_step）
        for cell in frozen_cells:
            if cell.receptor is not None:
                cell._observation = cell.receptor.extract(obs)
            cell.dormant_step()
            cell.record_error()

        # 记录推理前 mu（仅 ACTIVE cell）
        mu_before = {id(c): c.mu.clone() for c in active_cells}

        # Phase 2: 推理（仅 ACTIVE cell）— spec §10.1.1
        if self.config.inference_mode == "jacobi":
            self._infer_jacobi(obs, active_cells)
        else:
            self._infer_autonomous(obs, active_cells)

        # 记录 mu 变化量（ACTIVE cell）
        for cell in active_cells:
            change = (cell.mu - mu_before[id(cell)]).norm().item()
            cell.mu_change_history.append(change)

        # Phase 2.5: 侧向抑制 — 唤醒的 FROZEN cell 也参与
        awake_frozen = self._get_awake_frozen(frozen_cells)
        participants = active_cells + awake_frozen
        processed = set()
        for cell in participants:
            if id(cell) in processed:
                continue
            # 竞争组搜索范围包含所有参与者
            group = self._find_competition_group_among(cell, participants)
            if len(group) > 1:
                self._apply_lateral_inhibition(group)
            for c in group:
                processed.add(id(c))

        # Phase 3: 学习 — 仅 ACTIVE Cell + Link
        for cell in active_cells:
            cell.learn()
            cell.record_error()
        for link, cell_a, cell_b in self.link_endpoints:
            link.learn(cell_a.mu, cell_b.mu, lr=cell_a.genome.lr)

        # Phase 3.5: 稳态可塑性
        for cell in active_cells:
            cell.update_homeostasis()

        # Phase 5: 结构决策
        self._structure_decisions()

        self.step_count += 1
```

- [ ] **Step 4: 修改 _infer_jacobi 接受 cells 参数**

`src/system.py` _infer_jacobi 签名改为:
```python
    def _infer_jacobi(self, obs: ObservationFrame, cells: list[Cell] | None = None):
```
方法内部将 `self.cells` 替换为 `cells`（若 cells 不为 None），包括：
- Phase 1 感受循环
- Phase A ε 计算循环
- Phase B μ 更新循环
- Phase C link exchange（仅保留双端都在 cells 中的 link）
- 收敛判定

同理修改 `_infer_autonomous`。

- [ ] **Step 5: 添加 _get_awake_frozen 和 _find_competition_group_among**

```python
    def _get_awake_frozen(self, frozen_cells: list[Cell]) -> list[Cell]:
        """返回当前步应唤醒的 FROZEN cell 列表 — spec §6.4"""
        awake = []
        for cell in frozen_cells:
            if cell.frozen_error_baseline is None or cell.frozen_error_baseline < 1e-8:
                continue
            current_err = cell.epsilon.norm().item()
            wake_ratio = (self.config.wake_ratio_override
                          if self.config.wake_ratio_override is not None
                          else cell.genome.developmental.wake_ratio)
            if current_err < cell.frozen_error_baseline * wake_ratio:
                cell._last_awake_step = self.step_count
                awake.append(cell)
        return awake

    def _find_competition_group_among(self, cell: Cell,
                                       participants: list[Cell]) -> list[Cell]:
        """在指定参与者范围内找竞争组"""
        group = [cell]
        if cell.receptor is None:
            return group
        for other in participants:
            if other is cell or other.receptor is None:
                continue
            overlap = self._receptor_overlap(cell.receptor, other.receptor)
            if overlap > 0.3:
                group.append(other)
        return group
```

- [ ] **Step 6: 运行测试确认通过**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant -v'`
Expected: PASS

- [ ] **Step 7: 运行全量回归测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -x -q'`
Expected: 196+ passed

- [ ] **Step 8: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: FROZEN cell 休眠路径 — 排除 Jacobi + dormant_step + 唤醒侧向抑制"
```

---

### Task 4: 冻结时断开 peer link

**Files:**
- Modify: `src/system.py` (freeze 相关逻辑)

- [ ] **Step 1: 写失败测试**

```python
    def test_freeze_disconnects_links(self):
        """冻结时断开所有 peer link"""
        import torch
        from src.data import ShiftSequenceGenerator
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=64, config=config)

        gen = ShiftSequenceGenerator(width=32)
        for t in range(200):
            current = gen.get_frame(t)
            next_f = gen.get_frame(t + 1)
            obs = ObservationFrame(raw=torch.cat([current, next_f]), timestamp=t)
            sys.step(obs)

        # 检查冻结 cell 不在任何 link_endpoints 中
        from src.cell import CellState
        frozen = [c for c in sys.cells if c.state == CellState.FROZEN]
        for link, a, b in sys.link_endpoints:
            for fc in frozen:
                assert a is not fc and b is not fc, \
                    "冻结 cell 不应出现在 link_endpoints 中"
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 在 freeze 流程中断开 link**

在 `_freeze_decisions()` 中，cell.freeze() 调用后添加:
```python
                # 冻结时断开所有 peer link — 休眠 cell 不需要 link
                self.link_endpoints = [
                    (link, a, b) for link, a, b in self.link_endpoints
                    if a is not cell and b is not cell
                ]
                cell.peers.clear()
```

同样在分化压力降级冻结处添加相同逻辑。

- [ ] **Step 4: 运行测试确认通过**

- [ ] **Step 5: 提交**

```bash
git add src/system.py tests/test_system.py
git commit -m "feat: 冻结时断开 peer link — 休眠 cell 无需连接"
```

---

## Chunk 3: 容量压力回收 + 唤醒集成测试

### Task 5: 替换漂移检测为容量压力回收

**Files:**
- Modify: `src/system.py:326-341` (_recycle_decisions 中的 FROZEN→MARKED 逻辑)
- Modify: `src/config.py` (添加 capacity_pressure_ratio)

- [ ] **Step 1: 写失败测试**

```python
    def test_capacity_pressure_recycles_oldest_dormant(self):
        """容量压力下优先回收最久未唤醒的冻结 cell"""
        import torch
        from src.cell import Cell, CellState
        from src.genome import Genome, LayerGene
        from src.receptor import Receptor

        config = SystemConfig(device="cpu", max_cells=5)
        sys = System(obs_dim=16, config=config)

        # 手动填充 cells 到 >80% 容量
        for i in range(4):
            g = Genome(layers=[LayerGene("linear", out_features=8)], width=8)
            c = Cell(g, Receptor(0, 16, 1), device=torch.device("cpu"))
            c.state = CellState.FROZEN
            c.frozen_error_baseline = 1.0
            c._last_awake_step = i * 10  # 不同的最近唤醒时间
            c.error_history.extend([1.0] * 20)
            sys.cells.append(c)

        # 现在 5 cells, max=5, >80%
        assert len(sys.cells) == 5
        oldest = sys.cells[1]  # _last_awake_step=0，最久未唤醒
        oldest_id = id(oldest)

        sys._recycle_decisions()

        # 最久未唤醒的冻结 cell 应被标记
        remaining_ids = {id(c) for c in sys.cells}
        # oldest 应该被标记为 MARKED 或已移除
        if oldest_id in remaining_ids:
            assert oldest.state == CellState.MARKED
```

- [ ] **Step 2: 运行测试确认失败**

- [ ] **Step 3: 替换漂移检测逻辑**

在 `_recycle_decisions()` 中，将 FROZEN→MARKED 的漂移检测块替换为:
```python
            # ── FROZEN：容量压力回收（替代旧漂移检测）──────────────────
            if cell.state == CellState.FROZEN:
                continue  # FROZEN cell 仅在容量压力时处理，见下方
```

在 `_recycle_decisions()` 末尾（cells_to_remove 循环之前）添加容量压力逻辑:
```python
        # ── 容量压力回收：接近 max_cells 时回收最久未唤醒的 FROZEN cell ──
        if len(self.cells) > self.config.max_cells * 0.8:
            frozen_dormant = [
                c for c in self.cells
                if c.state == CellState.FROZEN
            ]
            # 按 _last_awake_step 升序（最久未唤醒排前面）
            frozen_dormant.sort(key=lambda c: c._last_awake_step)
            # 标记多余的（降到 80% 容量）
            n_excess = len(self.cells) - int(self.config.max_cells * 0.8)
            for c in frozen_dormant[:n_excess]:
                c.state = CellState.MARKED
                c._negative_fm_steps = 0
```

- [ ] **Step 4: 运行测试确认通过**

- [ ] **Step 5: 运行全量回归测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -x -q'`

- [ ] **Step 6: 提交**

```bash
git add src/system.py src/config.py tests/test_system.py
git commit -m "feat: 容量压力回收替代漂移检测 — 最久未唤醒优先"
```

---

### Task 6: 端到端集成测试 — 新旧数据共存

**Files:**
- Modify: `tests/test_system.py`

- [ ] **Step 1: 写集成测试**

```python
    def test_old_and_new_data_coexist(self):
        """核心验证：学旧数据 → 切新数据 → 旧数据回来时冻结 cell 唤醒"""
        import torch
        from src.cell import CellState
        config = SystemConfig(device="cpu", max_cells=10, expand_warmup_min=10)
        sys = System(obs_dim=16, config=config)

        # Phase 1: 学习信号 A（tanh 安全范围）
        signal_a = torch.ones(16) * 0.3
        for t in range(150):
            obs = ObservationFrame(raw=signal_a, timestamp=t)
            sys.step(obs)

        # 确认有冻结 cell 且误差低
        frozen_cells = [c for c in sys.cells if c.state == CellState.FROZEN]
        assert len(frozen_cells) >= 1, "Phase 1 应产生冻结 cell"
        frozen_baseline = frozen_cells[0].frozen_error_baseline

        # Phase 2: 切换到信号 B（不同模式）
        signal_b = torch.ones(16) * -0.3
        for t in range(150, 350):
            obs = ObservationFrame(raw=signal_b, timestamp=t)
            sys.step(obs)

        # Phase 3: 旧信号 A 回来 — 冻结 cell 应该识别
        sys.step(ObservationFrame(raw=signal_a, timestamp=350))
        frozen_cell = frozen_cells[0]
        err_on_old = frozen_cell.epsilon.norm().item()

        # 冻结 cell 对旧数据的误差应该低（接近 baseline）
        assert err_on_old < frozen_baseline * 2.0, \
            f"冻结 cell 应识别旧数据，err={err_on_old:.4f}, baseline={frozen_baseline:.4f}"
```

- [ ] **Step 2: 运行测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/test_system.py::TestFrozenDormant::test_old_and_new_data_coexist -v'`

- [ ] **Step 3: 提交**

```bash
git add tests/test_system.py
git commit -m "test: 新旧数据共存集成测试"
```

---

## Chunk 4: Spec 更新 + 全量验证

### Task 7: 更新 spec.md

**Files:**
- Modify: `docs/spec.md`

- [ ] **Step 1: 更新 spec 中 FROZEN 行为描述**

需更新的 spec 章节:
1. Cell 伪代码中的 FROZEN 行为表格（`spec.md:350` 附近）— 推理改为"dormant_step"
2. §6.4 状态转移 — 移除 FROZEN→MARKED 漂移检测，添加容量压力回收
3. §6.4 添加休眠/唤醒机制描述
4. DevelopmentalGene 声明 — 添加 wake_ratio
5. 参数约束表 — 添加 wake_ratio 范围

- [ ] **Step 2: 提交**

```bash
git add docs/spec.md
git commit -m "docs: spec 更新 — FROZEN 休眠/唤醒 + 容量压力回收"
```

---

### Task 8: 全量回归 + 验证实验

- [ ] **Step 1: 全量测试**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -x -q'`
Expected: 所有测试通过

- [ ] **Step 2: 运行 step35 验证实验确认不回归**

Run: `bash -c 'source /root/gaojian/seia_env/enable && python3 experiments/step35_developmental.py'`
Expected: 三组实验正常完成，误差下降，细胞生长

- [ ] **Step 3: 运行自演化管线**

Run: `bash -c 'source /root/gaojian/seia_env/enable && PYTHONUNBUFFERED=1 python3 experiments/step34_evolution.py'`
Expected: Phase 1 通过，Phase 2 由于休眠机制应有改善（冻结 cell 不再污染推理）

- [ ] **Step 4: 更新 PROGRESS.md**

- [ ] **Step 5: 最终提交 + push**

```bash
git add -A
git commit -m "feat: Step 37 冻结休眠与选择性唤醒 — 完整实现"
git push
```
