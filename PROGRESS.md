# SEIA 项目进度

## 当前阶段
Phase 1：PyTorch 纯算法验证。**Step 0 已完成。**

## 当前状态
- Step 0（1D 位移预测）验证通过：512 步训练，100% argmax 准确率，FM 为正
- 核心代码：`src/config.py`、`src/data.py`、`src/node.py`、`src/fm.py`
- 42 个测试全部通过
- 上次更新：2026-03-08

## 关键发现

### 预测接口带宽瓶颈
8 维预测接口对 16 维 one-hot 存在固有重建误差（平均 MSE ~0.028）。
所有 16 个模式 argmax 正确，但 MSE 无法降至零。
这是预测接口带宽约束的正常表现——将在 Step 1（Rule 110）中推动横向分裂扩视野。

### 在线学习收敛速度
- 256 步：15/16 正确（93.75%）
- 512 步：16/16 正确（100%）
- 原计划 256 步目标在纯在线逐帧学习下偏紧，调整为 512 步

## 已解决的阻塞项

### #1 预测编码更新规则 → 局部梯度下降
**决策**：`Δw = -lr × ∂(prediction_error²)/∂w`，逐节点局部计算，独立 optimizer。
**理由**：Rao & Ballard 1999 标准实现，PyTorch autograd 天然支持。
**代码**：`src/node.py:SEIANode.local_update()`

### #4 FM 时间窗口 → 100 步
**实现**：`src/fm.py:FMTracker(window_size=100)`

## 待解决问题（按优先级）

### 优先级 2：Phase 1 实验需要

#### #3 横向连接的数学定义（spec §5.2）
**行动**：在实现 Rule 110 步骤（首次需要横向分裂）前定义数学公式。

#### #5 分裂触发阈值（spec §4.1）
**行动**：初始值 α=1e-4, β=2.0（bits）, N=50。经验调优。

#### #6 挑战胜出阈值（spec §8.3）
**行动**：初始值为低 10%、持续 50 步。经验调优。

#### #7 生成代价 C_spawn 的值（spec §4.4）
**行动**：设为等价于 100 训练步计算量的 FM 值。经验调优。

### 优先级 3：Phase 2+ 需要

#### #8 公共基金税率（spec §11.2）
**行动**：初始值为每笔专利交易的 5%。

#### #9 Phase 1 FM 退化（spec §9.3）
**已记录**：Phase 1 带宽和延迟项为零，FM = ΔAccuracy / (params × activations)。

#### #10 备份/持久化策略（spec §16）
**行动**：Phase 1 每次关键事件保存 state dict。

#### #11 变异到独立的边界（spec §7.5）
**行动**：节点首次 FM > 0 时成为独立个体。

#### #12 变量命名映射表
代码已使用与 spec 一致的命名：`prediction_interface`、`observation_frame`、`prediction_error`、`fm_value` 等。

## 已完成
- [x] 项目初始化
- [x] 设计文档 principles.md v3.1 + spec.md v3.1
- [x] Claude Code 配置（rules、skills、agents）
- [x] #2 方向约定统一（2026-03-08）
- [x] 文档中文化与工作流重构（2026-03-08）
- [x] #1 预测编码更新规则 → 局部梯度下降（2026-03-08）
- [x] Step 0: 种子节点 + 1D 位移预测验证通过（2026-03-08）

## 下一步行动
1. 实现分裂机制（`src/bifurcation.py`）——需要先解决 #3、#5、#7
2. Step 1: Rule 110 数据 → 触发横向分裂
