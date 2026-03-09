---
name: checkpoint
description: 保存当前实验发现到 devlog 并更新 PROGRESS.md。在长实验中、/clear 前、感觉上下文快满时使用。
allowed-tools: Read, Write, Edit, Bash, Glob
---

# 实验检查点保存

当用户触发 `/checkpoint` 时，执行以下步骤：

## 1. 盘点当前会话的发现

回顾本次会话中的所有重要发现，包括：
- 非预期的实验现象
- 违反直觉的结论
- 影响后续设计的发现
- 做出的设计决策及理由
- 遇到的 bug 和解决方案

## 2. 写入 devlog

- 如果当前 Step 已有 `devlog/stepN-findings.md`，追加新发现（避免重复）
- 如果是新 Step，创建新文件
- 如果是跨 Step 的通用发现，写入 `devlog/decision-{topic}.md`
- 每条发现包含：现象、分析、意义、后续行动

## 3. 更新 PROGRESS.md

- 刷新"当前状态"部分
- 更新"待解决问题"（新增/已解决）
- 确保"下一步行动"准确

## 4. 检查是否需要方法论提炼

对比本次保存的发现与 `devlog/methodology.md` 已有洞见：
- 是否有发现触及 principles.md 原则的验证或证伪？
- 是否有同一类问题在多个 Step 中反复出现（如阈值调整、信号方向）？
- 是否有违反直觉的结论暗示更深层的设计规律？

如果满足以上任一条件，**主动建议用户运行 `/distill-insights`**。

## 5. 确认输出

告知用户：
- 保存了哪些发现（列表）
- 更新了哪些文件
- 是否建议运行 `/distill-insights`（附理由）
- 如果没有新发现需要保存，也明确说明
