# v2 分层预测编码 + 双模式推理 + 自适应生长 设计文档

## 目标

解决 v2 实现中三个待解决问题，使系统从单 Cell 演示器升级为可工作的多 Cell 层级架构：

1. **#21 P2**: `_multi_layer_learn()` 使用全局反向传播 → 改为真正的分层局部 Hebbian（spec §4.3）
2. **#22 P2**: Link 未集成到 System.step() → 实现 Jacobi/Autonomous 双模式推理（spec §10.1.1）
3. **#23 P3**: EXPAND 阈值硬编码 → 自适应 Z·σ 阈值（spec §5.1）

## 设计决策记录

| 决策 | 选择 | 原因 |
|------|------|------|
| 多层学习实现方式 | 显式 PCLayer 对象（方案 2） | 与 spec §4.3 一一映射，概念最纯粹 |
| Cell.mu 对外语义 | 保持指向最高层 μₙ | 不破坏对外接口，Link/System/public_mu 不受影响 |
| 推理控制权 | 混合方案：配置切换 jacobi/autonomous | 软件阶段用 jacobi 确定性测试，未来芯片用 autonomous |
| EXPAND warmup | 最小值 + 自适应结束条件 | 不同数据域自动适配，不需人为猜固定值 |
| Cell 内部推理 | 逐层 PCLayer 迭代（扩展 spec §4.3） | 理论上更正确的分层 PC，需同步更新 spec §4.3 末尾说明 |

## Spec 变更声明

本设计对 spec v5.0 做出一处修改：

**spec §4.3 末尾说明**原文："推理阶段（Phase 2）的迭代发生在 Cell 之间；学习阶段（Phase 3）的局部更新发生在 Cell 内部"。

**变更**：推理阶段 Cell 内部也执行逐层 PCLayer 迭代（标准分层 PC）。即 Cell 的推理和学习都在 PCLayer 层面操作，区别仅在于推理更新 μ、学习更新 W。这是更纯粹的 Rao & Ballard 分层 PC 实现。

修改后 §4.3 末尾应改为："推理阶段：Cell 之间的迭代由 System 协调（§10.1.1），Cell 内部的逐层 μ 迭代由 PCLayer 执行。学习阶段：Cell 内部的逐层 Hebbian 更新由 PCLayer 执行。两者都是局部操作。"

## §1 PCLayer — 分层预测编码基本单元

### 1.1 新增文件: `src/pc_layer.py`

```python
class PCLayer:
    """单层预测编码单元 — spec §4.3

    持有: Wₙ (权重), μₙ (激活), εₙ (局部误差)
    生成方向: 高层→低层, Wₙ 从 μₙ 预测 μₙ₋₁
    """
    W: nn.Module          # 该层权重（Linear / Conv1dWrapper 等）
    activation_fn: Callable  # 激活函数（tanh / identity）
    mu: Tensor            # 该层表征 μₙ，初始化为零，缓存上次推理收敛值
    epsilon: Tensor       # 局部误差 εₙ = μₙ₋₁ - Wₙ(μₙ)
    out_features: int     # 输出维度（μₙ₋₁ 的维度）
    in_features: int      # 输入维度（μₙ 的维度）
```

**μ 初始化策略**: 新创建时初始化为零。推理收敛后缓存当前值，下次推理从缓存值开始（非归零）。Cell.mu.zero_() 会清零所有层的 mu。

### 1.2 核心方法

- `predict() → Tensor`: 返回 `activation_fn(W(μₙ))`，即对 μₙ₋₁ 的预测
- `compute_epsilon(mu_below: Tensor)`: 计算 `εₙ = mu_below - predict()`，结果存入 `self.epsilon`
- `inference_grad(epsilon_above: Tensor | None) → Tensor`: 返回 `Wₙᵀ·εₙ - εₙ₊₁`
  - **前置条件**: 必须先调用 `compute_epsilon()`，本方法读取 `self.epsilon`
  - 顶层（epsilon_above=None）: 只有 `Wₙᵀ·εₙ` 项
  - 对 Linear: 解析 `W.weight.T @ self.epsilon`（spec §4.2a）
  - 对 Conv1d 等: autograd fallback（spec §4.2b），仅对推理梯度用 autograd，不对学习用
- `learn(lr: float)`: 纯 Hebbian 更新，使用推理收敛后的 `self.mu` 和 `self.epsilon`
  - `ΔWₙ = lr · εₙ · μₙᵀ`
  - Linear: `W.weight.data += lr * outer(self.epsilon, self.mu)`
  - 非 Linear: 通过 OPERATOR_REGISTRY 的对应学习方法，或 Hebbian 近似
  - **此方法替换旧的 `_multi_layer_learn()` 全局 autograd 方案**

### 1.3 与 OPERATOR_REGISTRY 的关系

PCLayer 构建时查询 OPERATOR_REGISTRY 获取 build 函数和 inference_grad 函数。现有 `src/operators/linear.py` 和 `src/operators/conv.py` 不变。

### 1.4 边界条件

- μ₀ = observation，固定不更新（由 Cell 的 Receptor 或 parent 提供）
- 顶层 μₙ 无上层误差: inference_grad 只有 bottom_up 项
- 激活函数作用在 predict() 输出上，非线性时 inference_grad 需通过 autograd fallback

## §2 Cell 重构

### 2.1 内部结构变化

```
旧: self.W = nn.Sequential(Linear, Tanh, Linear, ...)
新: self.pc_layers = [PCLayer_0, PCLayer_1, ..., PCLayer_{N-1}]  # 0-based 索引
     # PCLayer_0 = 最高层（μ 维度 = genome.width）
     # PCLayer_{N-1} = 最底层（输出维度 = obs_dim）
```

**索引约定**（0-based，与 Python 一致）:
- `pc_layers[0]` = 最高层，其 `mu` 即 Cell 的 μ
- `pc_layers[-1]` = 最底层，其 `epsilon` 即 Cell 对 observation 的误差
- 生成方向: `pc_layers[0].predict()` → ... → `pc_layers[-1].predict()` → 预测 observation

### 2.2 属性映射

- `self.mu` — property，指向 `self.pc_layers[0].mu`（最高层 μ）
- `self.mu.setter` — 设置最高层 μ
- `self.epsilon` — property，指向 `self.pc_layers[-1].epsilon`（最底层 ε，observation 级误差）
- `self._observation` — 保持不变，即 μ₀（外部输入，固定）
- `self.W` — 兼容 property，调用 `self.predict()` 返回 callable（供 System.predict() 等外部代码过渡使用）

### 2.3 方法重写

**单步推理原语（供 System Jacobi 模式调用）**:

```python
def compute_all_epsilons(self):
    """计算所有层的 εₙ（Phase A 原语）"""
    N = len(self.pc_layers)
    for i in range(N):  # 从最高层到最底层
        if i < N - 1:
            mu_below = self.pc_layers[i + 1].mu
        else:
            mu_below = self._observation
        self.pc_layers[i].compute_epsilon(mu_below)

def update_all_mus(self, top_down: Tensor | None = None):
    """更新所有层的 μₙ（Phase B 原语）

    Args:
        top_down: 来自 parent Cell 的 top-down 信号（作用于最高层）
    """
    alpha = self.genome.inference_alpha
    N = len(self.pc_layers)
    for i in range(N):
        # epsilon_above: 对最高层，来自 parent 的 top_down；对其他层，来自上一层的 epsilon
        if i == 0:
            epsilon_above = top_down  # 最高层：parent 的 top-down 信号（可为 None）
        else:
            epsilon_above = self.pc_layers[i - 1].epsilon
        grad = self.pc_layers[i].inference_grad(epsilon_above)
        self.pc_layers[i].mu = self.pc_layers[i].mu + alpha * grad
```

**完整推理循环（Autonomous 模式 + 单 Cell 测试使用）**:

```python
def infer(self, obs=None, steps=None, observation=None, top_down=None):
    """完整推理循环 — 多步迭代至收敛

    Autonomous 模式和单 Cell 测试调用此方法。
    Jacobi 模式不调用此方法，而是由 System 调用单步原语。
    """
    if steps is None:
        steps = self.genome.inference_steps
    # 确定 observation（μ₀）
    if observation is not None:
        self._observation = observation
    elif obs is not None and self.receptor is not None:
        self._observation = self.receptor.extract(obs)
    elif self._observation is None:
        return
    for t in range(steps):
        self.compute_all_epsilons()
        self.update_all_mus(top_down=top_down)
```

**learn()**:
```python
def learn(self):
    """学习阶段：每个 PCLayer 独立 Hebbian 更新（替换旧 _multi_layer_learn）"""
    if self.state == CellState.FROZEN:
        return
    if self._observation is None:
        return
    for layer in self.pc_layers:
        layer.learn(lr=self.genome.lr)
```

**predict() → Tensor**:
```python
def predict(self) -> Tensor:
    """链式生成预测: 从 μ 逐层向下预测 observation

    每层使用自己的 mu（非上层预测输出），因为标准 PC 中
    各层 mu 是独立的表征，非链式 forward 传播。
    """
    # 最底层的 predict() 即对 observation 的预测
    return self.pc_layers[-1].predict()
    # 注意: 这仅返回最底层的预测。如果需要中间层预测，
    # 可通过 self.pc_layers[i].predict() 访问。
```

**删除的方法**: `_inference_grad()`, `_multi_layer_learn()`

### 2.4 单层等价性

当 `len(pc_layers) == 1` 时:
- ε = observation - W(μ)
- μ ← μ + α · Wᵀ · ε（无 top_down 项）
- ΔW = lr · ε · μᵀ

与旧实现数值完全一致。

### 2.5 construct 入口

`build_generative_model(genome, obs_dim)` 改为返回 `list[PCLayer]`。Genome/LayerGene 数据结构不变。

## §3 System 双模式推理 + Link 集成

### 3.1 SystemConfig 新增字段

```python
inference_mode: str = "jacobi"          # "jacobi" | "autonomous"
max_inference_steps: int = 50           # 全局推理步数上限（jacobi 模式）
convergence_threshold: float = 1e-4    # 收敛判定阈值
```

### 3.2 System.step() 五阶段

```
Phase 1: 感受 — 叶子 Cell 通过 Receptor 提取视野，设置 _observation
Phase 2: 推理 — 根据 inference_mode 分派到 _infer_jacobi() 或 _infer_autonomous()
Phase 3: 学习 — 所有 ACTIVE Cell 调用 cell.learn()；所有 Link 调用 link.learn()（仅更新 W，不修改 μ）
Phase 4: 元学习（预留，暂不集成）
Phase 5: 结构决策（自适应 EXPAND）
```

### 3.3 System 数据结构增强

System 需要知道每个 Link 连接的两个 Cell。增加映射：

```python
self.link_endpoints: list[tuple[Link, Cell, Cell]] = []
```

`_expand()` 创建 Link 时同时记录端点。

### 3.4 Jacobi 模式 — _infer_jacobi() (spec §10.1.1)

```python
def _infer_jacobi(self, obs: ObservationFrame):
    for t in range(self.config.max_inference_steps):
        # 快照所有 Cell 的最高层 mu
        mu_old = {id(cell): cell.mu.clone() for cell in self.cells}

        # Phase A: 设置 observation + 计算所有 ε（仅读 mu_old，顺序无关）
        for cell in self.cells:
            if cell.receptor is not None:  # 叶子 Cell
                cell._observation = cell.receptor.extract(obs)
            elif cell.children:  # 协调者 Cell
                cell._observation = torch.cat([
                    mu_old[id(c)][:c.genome.pi_bandwidth]
                    for c in cell.children
                ])
            cell.compute_all_epsilons()

        # Phase B: 更新所有 μ（读 mu_old + ε，顺序无关）
        for cell in self.cells:
            # 计算 top_down 信号
            top_down = None
            if cell.parent is not None:
                parent = cell.parent
                bw = cell.genome.pi_bandwidth
                offset = parent.child_offset(cell)
                top_down = torch.zeros(cell.genome.width)
                # parent.epsilon 是 observation 级误差
                top_down[:bw] = parent.epsilon[offset : offset + bw]
            # 恢复为快照值再更新（Jacobi 语义）
            cell.mu = mu_old[id(cell)]
            cell.update_all_mus(top_down=top_down)

        # Phase C: Peer Link 交换（读 mu_old，顺序无关）
        # 注: Jacobi 快照仅覆盖 Cell 对外可见的最高层 μ。内部 PCLayer 的
        # 中间层 μ 不快照——它们对其他 Cell 不可见，不影响 Jacobi 顺序无关性保证。
        for link, cell_a, cell_b in self.link_endpoints:
            bw = link.genome.bandwidth
            mu_a_new, mu_b_new = link.exchange(
                mu_a=mu_old[id(cell_a)],
                mu_b=mu_old[id(cell_b)],
            )
            # 将 exchange 返回的修正应用到当前（Phase B 后）的 mu
            cell_a.mu[:bw] = mu_a_new[:bw]
            cell_b.mu[:bw] = mu_b_new[:bw]

        # 收敛判定
        max_change = max(
            (cell.mu - mu_old[id(cell)]).norm().item()
            for cell in self.cells
        )
        if max_change < self.config.convergence_threshold:
            break
```

### 3.5 Autonomous 模式 — _infer_autonomous()

```python
def _infer_autonomous(self, obs: ObservationFrame):
    for cell in self.cells:
        if cell.receptor is not None:  # 叶子 Cell
            cell.infer(obs, steps=cell.genome.inference_steps)
        elif cell.children:  # 协调者 Cell
            child_obs = torch.cat([
                c.public_mu() for c in cell.children
            ])
            cell.infer(observation=child_obs, steps=cell.genome.inference_steps)

    # 推理后一次 peer 交换（用当前 μ，非快照）
    for link, cell_a, cell_b in self.link_endpoints:
        bw = link.genome.bandwidth
        mu_a_new, mu_b_new = link.exchange(
            mu_a=cell_a.mu,
            mu_b=cell_b.mu,
        )
        cell_a.mu[:bw] = mu_a_new[:bw]
        cell_b.mu[:bw] = mu_b_new[:bw]
```

### 3.6 Link 接口

保持 `link.exchange()` 接受 Tensor 参数（与现有实现一致）。System 负责提取并传入正确的 mu。

新增 `link.learn()` 方法：仅更新 Link 内部的 W_ab/W_ba 权重（Hebbian），不修改 Cell 的 mu。Phase 3 学习阶段调用此方法。

```python
def learn(self, mu_a: Tensor, mu_b: Tensor, lr: float):
    """仅更新预测权重，不修改 mu — Phase 3 学习阶段"""
    pred_ab = self.W_ab(mu_a)
    pred_ba = self.W_ba(mu_b)
    eps_ab = mu_b - pred_ab
    eps_ba = mu_a - pred_ba
    with torch.no_grad():
        self.W_ab.weight.data += lr * torch.outer(eps_ab, mu_a)
        self.W_ba.weight.data += lr * torch.outer(eps_ba, mu_b)
```

现有 `exchange_and_learn()` 保留用于向后兼容，但 System.step() 不再调用——Phase 2C 调用 `exchange()`，Phase 3 调用 `learn()`。

### 3.7 对比实验价值

同一数据、同一 SEED_GENOME，切换 `inference_mode` 即可对比：
- 收敛速度差异
- 最终精度差异
- 如果结果接近 → 验证异步迭代收敛，硬件方案可行

## §4 自适应 EXPAND 阈值

### 4.1 Cell 新增自监控字段

```python
self._warmup_variances: list[float] = []    # warmup 期收集的方差样本
self._baseline_mean: float | None = None    # warmup 后的方差基线均值
self._baseline_std: float | None = None     # warmup 后的方差基线标准差
self._warmup_done: bool = False             # warmup 是否完成
```

### 4.2 SystemConfig 新增字段

```python
expand_warmup_min: int = 50          # warmup 最少步数
expand_z_threshold: float = 2.0     # Z 值（越大越保守）
```

### 4.3 自适应 warmup 结束逻辑

**方差样本收集**: 当 `error_history` 积累 ≥ 20 步后，开始每步计算最近 20 步的误差方差并追加到 `_warmup_variances`。（前 19 步不收集，避免不完整窗口拉偏基线。）

**Warmup 结束条件**（同时满足）:
1. 已收集 ≥ `expand_warmup_min` 个方差样本
2. 最近 10 个方差样本的 CV（coefficient of variation = std/mean）< 0.2
3. **fallback**: 若方差均值 < 1e-6（数据极简单），直接认为趋稳

Warmup 结束时:
```python
self._baseline_mean = mean(self._warmup_variances)
self._baseline_std = std(self._warmup_variances)
self._warmup_done = True
```

### 4.4 EXPAND 触发条件

```python
if self._warmup_done:
    recent_variance = var(error_history[-20:])
    threshold = self._baseline_mean + config.expand_z_threshold * self._baseline_std
    if recent_variance > threshold:
        trigger_expand()
```

**Warmup 期间不触发 EXPAND**（完全替换旧的硬编码逻辑）。

### 4.5 优势

- 每个 Cell 根据自身误差历史建立基线，不同数据域不同阈值
- 简单数据 ~50 步建立基线，复杂数据自动延长
- Z 值可通过 config 调整，未来可由 MetaLearner 自动调优

## §5 测试策略

### 5.1 新增测试

| 测试文件 | 测试项 | 验证什么 |
|---------|--------|---------|
| `test_pc_layer.py` | 创建 / predict / compute_epsilon / learn | 分层局部学习基本正确性 |
| `test_pc_layer.py` | 单层 Hebbian 等价旧实现 | 回归验证 |
| `test_pc_layer.py` | 多层局部 ε 逐层独立 | εₙ = μₙ₋₁ - Wₙ(μₙ) |
| `test_pc_layer.py` | 多层学习无 autograd | 确认学习路径不调用 torch.autograd |
| `test_system.py` | jacobi μ_old 快照 | 顺序无关性 |
| `test_system.py` | autonomous 基本运行 | 不崩溃 + 误差下降 |
| `test_system.py` | jacobi vs autonomous 单 Cell 结果一致 | 两种模式等价验证 |
| `test_system.py` | Link exchange 在 step() 中生效 | peer μ 被修改 |
| `test_system.py` | 自适应 EXPAND 触发 | warmup 后高方差触发分裂 |

### 5.2 需适配的现有测试

- `test_cell.py` (10) — 构造方式适配，公开接口（mu, epsilon, infer, learn）语义不变
- `test_genome.py` (10) — `build_generative_model` 返回类型变化
- `test_system.py` (6) — step() 行为变化
- `test_integration.py` (4) — 必要时适配

### 5.3 成功标准

1. 所有新旧测试通过（目标 ~90+ 测试）
2. 单层 Cell 行为与旧实现数值等价
3. 多层 Cell 学习路径不使用 autograd（可用 `torch.autograd.set_grad_enabled(False)` 包裹验证）
4. Jacobi 和 autonomous 单 Cell 场景结果一致
5. MNIST 实验中 EXPAND 触发后 Cell 数 > 1

## §6 文件变更总览

### 6.1 新增文件

| 文件 | 职责 |
|------|------|
| `src/pc_layer.py` | PCLayer 类 |
| `tests/test_pc_layer.py` | PCLayer 测试 |

### 6.2 修改文件

| 文件 | 变更 |
|------|------|
| `src/genome.py` | `build_generative_model()` 返回 `list[PCLayer]` |
| `src/cell.py` | W→pc_layers，mu/epsilon 改属性，删除 `_inference_grad` + `_multi_layer_learn`，新增 `compute_all_epsilons` + `update_all_mus`，重写 infer/learn/predict |
| `src/system.py` | step() 重构为双模式推理 + Link 集成 + 自适应 EXPAND；新增 `link_endpoints` 映射；新增 `_infer_jacobi` + `_infer_autonomous` |
| `src/config.py` | 新增 inference_mode、max_inference_steps、convergence_threshold、expand_warmup_min、expand_z_threshold |
| `src/link.py` | 新增 `learn()` 方法（仅更新权重不修改 mu） |
| `src/__init__.py` | 导出 PCLayer |
| `tests/test_cell.py` | 适配新 Cell 内部结构 |
| `tests/test_genome.py` | 适配 build_generative_model 返回类型 |
| `tests/test_system.py` | 新增双模式 + Link + EXPAND 测试 |
| `tests/test_integration.py` | 必要时适配 |
| `experiments/step30_v2_mnist.py` | 更新：验证 EXPAND 触发 |
| `docs/spec.md` | 更新 §4.3 末尾说明（推理阶段也执行逐层 PCLayer 迭代） |

### 6.3 不变文件

`src/receptor.py`, `src/evaluation.py`, `src/meta.py`, `src/library.py`, `src/adapters/`, `src/operators/` — 与 Cell 内部结构解耦。

### 6.4 实现顺序（依赖链）

```
pc_layer.py（无依赖）
  → genome.py（依赖 PCLayer）
    → cell.py（依赖 PCLayer + genome）
      → config.py（无依赖，可并行）
      → link.py（新增 learn 方法，可并行）
        → system.py（依赖 cell + config + link）
          → __init__.py + 全量测试
            → spec.md 更新 + MNIST 实验更新
```

## §7 与 spec v5.0 的一致性

| spec 章节 | 本设计覆盖 | 说明 |
|-----------|-----------|------|
| §4.3 多层局部学习 | PCLayer + Cell 重构 | 从 autograd 改为真正分层 Hebbian |
| §4.3 末尾说明 | **修改** | 推理阶段也执行逐层 PCLayer 迭代（见 Spec 变更声明） |
| §5.1 EXPAND 阈值 | 自适应 Z·σ | 从硬编码改为自适应 |
| §9.2 Link 通信 | System Phase 2C + Phase 3 集成 | Phase 2C 做 exchange（推理），Phase 3 做 learn（学习） |
| §10.1.1 Jacobi 推理 | System._infer_jacobi() | 完整实现 μ_old + Phase A/B/C |
| §10.1.1 扩展 | System._infer_autonomous() | 新增硬件友好模式（spec 未覆盖，作为扩展） |

## §8 未来硬件迁移说明

Autonomous 模式是面向可重构芯片的设计验证：
- 每个 Cell 是独立处理单元，有本地存储（μ, W, ε per layer）
- Link 映射为物理连线，exchange() 是点对点通信
- 无全局同步屏障，异步迭代
- 如果 jacobi 和 autonomous 结果接近，证明异步收敛可行

对比实验直接验证这一假设，为后续芯片设计提供数据支撑。
