# CUDA 支持 + EXPAND 修复 + SI/AP 实现设计

## 目标
三项基础设施改进：
1. 全链路 CUDA 支持，加速实验
2. EXPAND 过度分裂修复（#20），用自适应 receptor 下限防止碎片化
3. SI/AP 评价维度实现，补齐三维评价体系

## 一、CUDA 支持

### 策略：集中式 device 管理

`SystemConfig` 新增 `device: str = "auto"` 字段。System 初始化时解析为 `torch.device`，向下传播给所有组件。

### device 传播路径

```
SystemConfig.device ("auto" | "cuda" | "cpu")
  → System.__init__: 解析 device，传给 seed Cell
    → Cell.__init__(device=device): self.device，传给 build_generative_model
      → PCLayer: mu/epsilon 在 device 上创建，W.to(device)
      → AdversarialWrapper: W_pos/W_neg.to(device)
    → Link.__init__(device=device): W_ab/W_ba.to(device)
```

### 需要修改的文件

| 文件 | 改动 |
|------|------|
| `config.py` | `SystemConfig` 新增 `device: str = "auto"` |
| `system.py` | `__init__` 中解析 device，传给 Cell/Link 构造；内部 `torch.zeros` 加 `device=` |
| `cell.py` | `__init__` 接收 `device` 参数，传给 `build_generative_model`；内部 tensor 加 `device=` |
| `pc_layer.py` | `__init__` 接收 `device` 参数，mu/epsilon 创建时加 `device=`；W.to(device) |
| `link.py` | `__init__` 接收 `device` 参数，W_ab/W_ba.to(device) |
| `adversarial.py` | 无需修改（由 PCLayer 统一处理 device） |
| `genome.py` | `build_generative_model` 接收 `device` 参数，PCLayer 构造时传入 |
| `runner.py` | observation `.to(device)` 后传入 system |

### device 处理细节

- **System 内部所有 `torch.zeros` 调用**必须加 `device=self.device`（如 `system.py:91` 的 top_down 向量）
- **PCLayer 构造时**对 W 执行 `self.W = W.to(device)`，包括 AdversarialWrapper（PCLayer 非 nn.Module，不存在自动 `.to()` 调用链）
- **observation 的 device 统一**在 `System.step()` 入口处理：`obs.raw = obs.raw.to(self.device)`，避免外部调用者遗漏
- **算子构建器**（`operators/linear.py`, `operators/conv.py`）返回的 nn.Module 在 PCLayer 层面通过 `W.to(device)` 处理，无需改动算子本身

### 不改的部分
- `data.py` 内部数据生成保持 CPU（数据量小，传输开销可忽略）

## 二、EXPAND 过度分裂修复

### 问题（#20）
width≥128 时 EXPAND 在 epoch 0 即触顶 max_cells，每个 Cell 的 receptor 太小（~15 像素），无法泛化。

### 方案：自适应 receptor 下限

`SystemConfig` 新增 `min_receptor_length: int = 0`。0 表示自动计算。

System.__init__ 中解析：
```python
if config.min_receptor_length == 0:
    self.min_receptor_length = max(obs_dim // 16, 4)
else:
    self.min_receptor_length = config.min_receptor_length
```

MNIST(784) → 49，CIFAR(3072) → 192，自动适配不同输入规模。

`System._expand()` 开头加检查（检查分裂后子代是否满足下限）：
```python
if cell.receptor.length < 2 * self.min_receptor_length:
    return None  # 分裂后子代 receptor 太小
```

### 长期定位
此为安全阀，最终由 FM/SI/AP 三维评价驱动淘汰决策取代硬限制。

## 三、SI/AP 实现

### SI（结构健全度）— spec §6.2

`SI = 冗余覆盖率 × 推理稳定性`

**冗余覆盖率**：该 Cell 的 receptor 区域被其他 peer Cell 覆盖的比例。
```
coverage = overlap_pixels_with_any_peer / receptor.length
```
- 高覆盖 = 淘汰该 Cell 不丢失信息
- 无 peer 时 coverage = 0（不可淘汰）

**推理稳定性**：最近 N 步 mu 变化量的倒数。
```
stability = 1 / (1 + mean(mu_change_history[-20:]))
```
- Cell 新增 `mu_change_history: deque[float]`（maxlen=200）
- 记录时机：在 `System.step()` Phase 2 推理结束后统一记录（Jacobi/Autonomous 两种模式一致），计算 `||mu_after - mu_before||`

实现位置：`evaluation.py` 新增 `compute_si(cell, all_cells) -> float`

### AP（适应潜力）— spec §6.2

`AP = 新数据上的误差下降速率`

实现为最近 K 步误差的线性回归斜率（取负，正值 = 误差在下降）：
```
errors = error_history[-window:]
slope = linear_regression_slope(errors)
AP = -slope  # 正值表示误差在下降
```

复用 Cell 已有的 `error_history`，不需要额外状态。

实现位置：`evaluation.py` 新增 `compute_ap(error_history, window=20) -> float`

### 淘汰决策 — spec §6.4

在 `System._structure_decisions()` 中集成三维评价。注意：当前代码 `max_cells` 检查会 early return 跳过整个函数，实现时需将 `max_cells` 检查下沉到 EXPAND 分支，淘汰逻辑始终执行（达到上限时更应淘汰以回收资源）：

```
FM > 0                              → KEEP
FM ≤ 0 但 SI > si_threshold        → KEEP_REDUNDANCY
FM ≤ 0 但 AP > ap_threshold        → KEEP_POTENTIAL
FM < 0 持续 recycle_patience 步
  且 SI ≤ si_threshold
  且 AP ≤ ap_threshold              → RECYCLE
```

RECYCLE 操作（spec §6.4）：
1. 解除 `link_endpoints` 中相关 Link 引用
2. 子 Cell 重新挂载：被淘汰 Cell 的 children 变为无 parent 状态（orphan）
3. 冻结过的 genome 归档到算子库（`library.archive()`，如 archive_enabled）
4. 从 `self.cells` 中移除

FM=0（新生 Cell warmup 期）不参与淘汰判定。

### 新增 SystemConfig 参数

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| si_threshold | float | 0.3 | SI 保护阈值 |
| ap_threshold | float | 0.01 | AP 保护阈值 |

`recycle_patience` 已存在（默认 100）。

## 涉及文件汇总

| 文件 | CUDA | EXPAND | SI/AP |
|------|------|--------|-------|
| config.py | device 字段 | min_receptor_length | si/ap_threshold |
| system.py | device 解析/传播 | _expand 检查 | 淘汰逻辑 |
| cell.py | device 参数 | — | mu_change_history |
| pc_layer.py | device 参数 | — | — |
| link.py | device 参数 | — | — |
| genome.py | device 传递 | — | — |
| evaluation.py | — | — | compute_si, compute_ap |
| runner.py | obs.to(device) | — | — |

## 成功标准
- 所有现有测试通过（device=cpu 兼容）
- 新增 CUDA 测试（如 GPU 可用则在 GPU 上跑）
- EXPAND 在 width=128 时不再崩溃（cells 数量受控）
- SI/AP 可计算，淘汰逻辑在多 Cell 场景下正确触发
