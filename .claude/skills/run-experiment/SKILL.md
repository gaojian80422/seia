---
name: run-experiment
description: Run a SEIA experiment and collect FM curves. Use when testing a data step (1D shift, Rule 110, etc.) or validating a mechanism.
allowed-tools: Read, Bash, Write
---

# 运行实验

## 实验前检查
0. 阅读 `.claude/rules/testing.md` 中的"Step 开始前的检查清单"，逐项执行：

### 0.1 核心模块零修改假设
- 运行 `git diff HEAD src/` 确认核心模块无未提交修改
- 列出本 Step 对核心模块的计划改动（如有），记录理由到 devlog
- 判断标准：改动越少越好，被迫改动 = 架构缺陷信号

### 0.2 理论上限估算
- 读取目标数据维度和结构（如 Gray-Scott 2D、双通道 u/v）
- 估算 PI 8 维对目标数据的压缩比
- 记录预期 MSE 范围（参考 architecture.md PI 压缩效率决策树）
- 判断标准：有预期值才能判断实验结果好坏

### 0.3 阈值适配检查
- 读取 `src/config.py` 当前阈值
- 对比新数据域的预期误差量级（参考各 Step 的误差范围）
- 如需调整，列出建议值及理由
- 判断标准：优先使用自适应策略（参考 freezing.md 阈值自适应策略）

### 0.4 数据时间特性
- 判断数据源是持续动态型（如自复制斑图）还是趋稳态型（如热传导、均匀灭绝）
- 如趋稳态型，确认 reset 间隔策略
- 判断标准：无数据死区（参考 observation-frame.md 数据新鲜度检测）

### 0.5 PI 压缩预判
- 估算目标数据信息冗余度（高冗余=空间平滑、低冗余=局部高频）
- 预判 PI 8 维是否足够，或是否期待分裂驱动
- 判断标准：参考 architecture.md PI 压缩效率决策树

## 执行步骤
1. 确定测试的数据步骤和机制
2. 检查所有前置机制已实现并通过测试
3. 从 `experiments/` 运行实验脚本
4. 收集并展示：
   - FM 曲线（逐节点 + 汇总）
   - 预测误差随时间变化
   - 节点数量和拓扑变化
   - 所有分裂、冻结、挑战事件
5. 与 `.claude/rules/testing.md` 中的成功标准对比
6. 报告：通过/失败，附具体指标
7. 如果实验通过（尤其是一个 Step 完成），**主动建议运行 `/distill-insights`** 提炼方法论洞见

## 实验后检查
8. 检查新发现是否验证/挑战了 `devlog/methodology.md` 中的已有洞见
9. 如果修改了核心模块，记录修改原因——这可能暗示架构改进方向

## 收尾提示
10. 实验完成后，提醒用户运行 `/checkpoint` 保存发现并更新进度
11. 如果是独立调用（非 `/next-step` 流程内），明确提示："实验结果需要 `/checkpoint` 保存，否则发现可能丢失"
