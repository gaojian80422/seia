---
name: next-step
description: |
  开始下一个 Step 的完整工作流：读取进度 → 计划模式 → 执行 → 测试 → 记录 → 提炼 → 提交。
  新会话开始时、或用户说"开始下一步"/"继续"时使用。
allowed-tools: Read, Write, Edit, Bash, Glob, Grep, Agent, EnterPlanMode, ExitPlanMode
---

# 下一步工作流

当用户触发 `/next-step` 时，按以下阶段依次执行。每个阶段完成后简要告知用户状态。

## 阶段 1：读取进度

1. 读取 `PROGRESS.md`，确认：
   - 当前已完成的 Step
   - 下一步的目标（"下一步"部分）
   - 待解决的问题
   - Phase 路线图中的位置
2. 读取最近的 `devlog/stepN-findings.md`（上一个 Step 的发现），了解上下文
3. 读取 `devlog/methodology.md` 的关键洞见，作为设计约束
4. 简要告知用户："当前在 Step X，下一步是 Step Y（目标：...）"

## 阶段 2：进入计划模式

1. 调用 `EnterPlanMode` 进入计划模式
2. 在计划模式中执行：
   - 阅读 `docs/spec.md` 中与下一步相关的章节
   - 阅读 `.claude/rules/testing.md` 中的成功标准
   - 执行 `/run-experiment` skill 中的"Step 开始前的检查清单"（5 项检查）
   - 设计实现方案：
     - 需要新建/修改的文件列表
     - 每个文件的变更概述
     - 测试策略
     - 实验验证方案
     - 预期的验证标准
   - 将完整计划写入计划文件
3. 调用 `ExitPlanMode` 提交计划，等待用户审批

## 阶段 3：执行实现

用户批准计划后，按计划逐步实现：

1. **编写代码**：按计划中的文件列表和变更概述实现
2. **编写测试**：每个新机制必须有独立测试
3. **运行测试**：确保新测试和旧测试全部通过
   ```bash
   bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'
   ```
4. **实验中发现重要现象**：立即写入 `devlog/stepN-findings.md`，不攒到最后

## 阶段 3.5：轻量架构审查

测试全部通过后，对本次变更执行快速架构对齐检查：

1. 列出本次新增/修改的 `src/` 文件
2. 对每个文件检查：
   - 命名是否符合 `coding-style.md` 术语规范
   - 实现是否与 spec 对应章节一致
   - 是否违反核心原则（禁止反向传播、PI 不可变等）
3. 如发现偏差：修复后重跑测试
4. 如无偏差：进入阶段 4

注意：这是精简版审查（仅审查本次变更），非全量 `/review-architecture`。

## 阶段 4：运行实验

1. 编写/修改实验脚本 `experiments/stepN_xxx.py`
2. 运行实验，收集结果：
   - FM 曲线、预测误差、节点拓扑变化
   - 所有分裂/冻结/挑战事件
3. 对比 `testing.md` 中的成功标准
4. 如果实验失败，分析原因 → 修复 → 重新运行（循环直到通过）
5. 实验通过后，将结果写入 `devlog/stepN-findings.md`

## 阶段 5：收尾（自动）

实验通过后，依次自动执行：

1. **更新 PROGRESS.md**：刷新状态、结果、下一步计划
2. **自动提交代码和文档**：
   - `git add` 所有代码和文档变更
   - 提交信息格式：`Step N 完成：<简要描述> + M 测试通过`
   - `git push`
3. **执行 `/distill-insights`**（Step 完成 = 必然触发）：
   - 提炼方法论洞见 → 更新 methodology.md
   - **同步下游文档**（rules/*.md、PROGRESS.md 等，详见 distill-insights skill）
   - 自动提交并推送（distill-insights 内置）
4. **汇报完成**：
   - 本 Step 的关键发现
   - 验证通过的标准
   - 同步更新了哪些文档
   - 下一步预告
   - 提交哈希

## 中断恢复

如果工作流在任一阶段被中断（/clear、上下文压缩、用户离开）：
- 阶段 1-2：无损，重新执行即可
- 阶段 3-4：先运行 `/checkpoint` 保存当前发现，再恢复
- 阶段 5：检查哪些收尾步骤未完成，补充执行

## 注意事项

- 每个阶段之间可以有用户交互（讨论、调整方向）
- 计划模式中的方案需要用户审批才能执行
- 实验发现要**立即记录**，不要等到最后
- 核心模块零修改优先：被迫修改 = 架构缺陷信号，需记录到 devlog
