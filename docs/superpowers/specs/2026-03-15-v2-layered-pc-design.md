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
    mu: Tensor            # 该层表征 μₙ
    epsilon: Tensor       # 局部误差 εₙ = μₙ₋₁ - Wₙ(μₙ)
    out_features: int     # 输出维度（μₙ₋₁ 的维度）
    in_features: int      # 输入维度（μₙ 的维度）
```

### 1.2 核心方法

- `predict() → Tensor`: 返回 `activation_fn(W(μₙ))`，即对 μₙ₋₁ 的预测
- `compute_epsilon(mu_below: Tensor)`: 计算 `εₙ = mu_below - predict()`
- `inference_grad(epsilon_above: Tensor | None) → Tensor`: 返回 `Wₙᵀ·εₙ - εₙ₊₁`
  - 顶层（epsilon_above=None）: 只有 `Wₙᵀ·εₙ` 项
  - 对 Linear: 解析 `W.weight.T @ epsilon`（spec §4.2a）
  - 对 Conv1d 等: autograd fallback（spec §4.2b）
- `learn(lr: float)`: 纯 Hebbian 更新 `ΔWₙ = lr · εₙ · μₙᵀ`
  - Linear: `W.weight.data += lr * outer(epsilon, mu)`
  - 非 Linear: 通过 OPERATOR_REGISTRY 的对应学习方法，或 Hebbian 近似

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
新: self.pc_layers = [PCLayer₁, PCLayer₂, ..., PCLayerₙ]
```

### 2.2 属性映射

- `self.mu` — property，指向 `self.pc_layers[-1].mu`（最高层 μₙ）
- `self.mu.setter` — 设置最高层 μₙ
- `self.epsilon` — property，指向 `self.pc_layers[0].epsilon`（最底层 ε₁，observation 级误差）
- `self._observation` — 保持不变，即 μ₀

### 2.3 方法重写

**infer(obs, steps, observation)**:
```
确定 observation（μ₀）
for t in range(steps):
    # 自顶向下计算 prediction + epsilon
    for n in range(N, 0, -1):  # 从顶层到底层
        mu_below = pc_layers[n-1].mu if n > 1 else observation
        pc_layers[n].compute_epsilon(mu_below)

    # 自底向上更新 mu
    for n in range(1, N+1):
        epsilon_above = pc_layers[n+1].epsilon if n < N else None
        grad = pc_layers[n].inference_grad(epsilon_above)
        pc_layers[n].mu = pc_layers[n].mu + alpha * grad
```

**learn()**:
```
if FROZEN: return
for layer in self.pc_layers:
    layer.learn(lr=self.genome.lr)
```

**predict() → Tensor**: 链式调用，从 μₙ 逐层向下生成 μ₀ 的预测。

### 2.4 单层等价性

当 `len(pc_layers) == 1` 时:
- ε₁ = observation - W₁(μ₁)
- μ₁ ← μ₁ + α · W₁ᵀ · ε₁
- ΔW₁ = lr · ε₁ · μ₁ᵀ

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
Phase 1: 感受 — 叶子 Cell 通过 Receptor 提取视野
Phase 2: 推理 — 根据 inference_mode 分派到 _infer_jacobi() 或 _infer_autonomous()
Phase 3: 学习 — 所有 ACTIVE Cell 调用 cell.learn() + 所有 Link 调用 link.exchange_and_learn()
Phase 4: 元学习（预留，暂不集成）
Phase 5: 结构决策（自适应 EXPAND）
```

### 3.3 Jacobi 模式 — _infer_jacobi() (spec §10.1.1)

```
for t in range(max_inference_steps):
    μ_old = {cell: cell.mu.clone() for cell in all_cells}

    # Phase A: 计算所有 ε（仅读 μ_old，顺序无关）
    for cell in all_cells:
        if cell.is_leaf():
            cell._observation = cell.receptor.extract(obs)
        else:
            cell._observation = concat([μ_old[c][:π] for c in cell.children])
        # 逐层计算 εₙ，使用 μ_old 中的值
        for layer in cell.pc_layers (从顶到底):
            layer.compute_epsilon(mu_below)

    # Phase B: 更新所有 μ（读 μ_old + ε，顺序无关）
    for cell in all_cells:
        α = cell.genome.inference_alpha
        for layer in cell.pc_layers:
            bottom_up = layer.inference_grad(epsilon_above)
        top_down = zeros(cell.genome.width)
        if cell.parent:
            bw = cell.genome.pi_bandwidth
            offset = parent.child_offset(cell)
            top_down[:bw] = parent.epsilon[offset : offset + bw]
        cell.mu = μ_old[cell] + α · (bottom_up_top_layer - top_down)

    # Phase C: Peer Link 交换（读 μ_old，顺序无关）
    for link in all_links:
        link.exchange(cell_a, cell_b, mu_override_a=μ_old[a], mu_override_b=μ_old[b])

    # 收敛判定
    if max(‖cell.mu - μ_old[cell]‖ for all cells) < threshold:
        break
```

### 3.4 Autonomous 模式 — _infer_autonomous()

```
# 每个 Cell 独立运行自己的推理循环
for cell in all_cells:
    cell.infer(obs, steps=cell.genome.inference_steps)

# 推理后一次 peer 交换（用当前 μ，非快照）
for link in all_links:
    link.exchange(cell_a, cell_b)
```

### 3.5 Link 接口微调

`link.exchange()` 增加可选参数:
```python
def exchange(self, cell_a, cell_b,
             mu_override_a=None, mu_override_b=None):
    mu_a = mu_override_a if mu_override_a is not None else cell_a.public_mu()
    mu_b = mu_override_b if mu_override_b is not None else cell_b.public_mu()
    ...
```

### 3.6 对比实验价值

同一数据、同一 SEED_GENOME，切换 `inference_mode` 即可对比：
- 收敛速度差异
- 最终精度差异
- 如果结果接近 → 验证异步迭代收敛，硬件方案可行

## §4 自适应 EXPAND 阈值

### 4.1 Cell 新增自监控字段

```python
self._baseline_mean: float | None = None    # warmup 期方差基线均值
self._baseline_std: float | None = None     # warmup 期方差基线标准差
self._warmup_variances: list[float] = []    # warmup 期收集的方差样本
self._warmup_done: bool = False             # warmup 是否完成
```

### 4.2 SystemConfig 新增字段

```python
expand_warmup_min: int = 50          # warmup 最少步数
expand_z_threshold: float = 2.0     # Z 值（越大越保守）
```

### 4.3 自适应 warmup 结束逻辑

每步记录最近 20 步误差方差到 `_warmup_variances`。

Warmup 结束条件（同时满足）:
1. 已收集 ≥ `expand_warmup_min` 个方差样本
2. 最近 10 个方差样本的变化率趋稳（标准差 / 均值 < 0.2）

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
    threshold = self._baseline_mean + self.config.expand_z_threshold * self._baseline_std
    if recent_variance > threshold:
        trigger_expand()
```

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
| `test_pc_layer.py` | 多层学习无 autograd | 确认不调用 torch.autograd |
| `test_system.py` | jacobi μ_old 快照 | 顺序无关性 |
| `test_system.py` | autonomous 基本运行 | 不崩溃 + 误差下降 |
| `test_system.py` | jacobi vs autonomous 单 Cell 结果一致 | 两种模式等价验证 |
| `test_system.py` | Link exchange 在 step() 中生效 | peer μ 被修改 |
| `test_system.py` | 自适应 EXPAND 触发 | warmup 后高方差触发分裂 |

### 5.2 需适配的现有测试

- `test_cell.py` (10) — 构造方式适配，公开接口不变
- `test_genome.py` (10) — build_generative_model 返回类型变化
- `test_system.py` (6) — step() 行为变化
- `test_integration.py` (4) — 必要时适配

### 5.3 成功标准

1. 所有新旧测试通过（目标 ~90+ 测试）
2. 单层 Cell 行为与旧实现数值等价
3. 多层 Cell 学习路径不使用 autograd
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
| `src/cell.py` | W→pc_layers，mu/epsilon 改属性，infer/learn 重写 |
| `src/system.py` | 双模式推理 + Link 集成 + 自适应 EXPAND |
| `src/config.py` | 新增 inference_mode 等字段 |
| `src/link.py` | exchange() 增加 mu_override 参数 |
| `src/__init__.py` | 导出 PCLayer |
| `tests/test_cell.py` | 适配 |
| `tests/test_genome.py` | 适配 |
| `tests/test_system.py` | 新增 + 适配 |
| `tests/test_integration.py` | 必要时适配 |
| `experiments/step30_v2_mnist.py` | 可选：验证 EXPAND 触发 |

### 6.3 不变文件

`src/receptor.py`, `src/evaluation.py`, `src/meta.py`, `src/library.py`, `src/adapters/`, `src/operators/` — 与 Cell 内部结构解耦。

### 6.4 实现顺序（依赖链）

```
pc_layer.py（无依赖）
  → genome.py（依赖 PCLayer）
    → cell.py（依赖 PCLayer + genome）
      → config.py（无依赖，可并行）
      → link.py（微调，可并行）
        → system.py（依赖 cell + config + link）
          → __init__.py + 全量测试
            → MNIST 实验更新
```

## §7 与 spec v5.0 的一致性

| spec 章节 | 本设计覆盖 | 说明 |
|-----------|-----------|------|
| §4.3 多层局部学习 | PCLayer + Cell 重构 | 从 autograd 改为真正分层 Hebbian |
| §5.1 EXPAND 阈值 | 自适应 Z·σ | 从硬编码改为自适应 |
| §9.2 Link 通信 | System Phase 3 + Phase 2C 集成 | 从未调用改为正确集成 |
| §10.1.1 Jacobi 推理 | System._infer_jacobi() | 完整实现 μ_old + Phase A/B/C |
| §10.1.1 扩展 | System._infer_autonomous() | 新增硬件友好模式（spec 未覆盖，作为扩展） |

## §8 未来硬件迁移说明

Autonomous 模式是面向可重构芯片的设计验证：
- 每个 Cell 是独立处理单元，有本地存储（μ, W, ε per layer）
- Link 映射为物理连线，exchange() 是点对点通信
- 无全局同步屏障，异步迭代
- 如果 jacobi 和 autonomous 结果接近，证明异步收敛可行

对比实验直接验证这一假设，为后续芯片设计提供数据支撑。
