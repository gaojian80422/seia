---
name: run-experiment
description: Run a SEIA experiment and collect FM curves. Use when testing a data step (1D shift, Rule 110, etc.) or validating a mechanism.
allowed-tools: Read, Bash, Write
---

# 运行实验

## 实验前检查（Phase 2 新增，来自方法论洞见）
0. 阅读 `.claude/rules/testing.md` 中的"Step 开始前的检查清单"
   - 核心模块零修改假设
   - 理论上限估算
   - 阈值适配检查
   - 数据时间特性
   - PI 压缩预判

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

## 实验后检查（Phase 2 新增）
8. 检查新发现是否验证/挑战了 `devlog/methodology.md` 中的已有洞见
9. 如果修改了核心模块，记录修改原因——这可能暗示架构改进方向
