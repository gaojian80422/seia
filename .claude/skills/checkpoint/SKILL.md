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

## 3. 更新项目文档

**PROGRESS.md**：
- 刷新"当前状态"部分
- 更新"待解决问题"（新增/已解决）
- 确保"下一步行动"准确

**MEMORY.md**（`/root/.claude/projects/-root-gaojian-working-seia/memory/MEMORY.md`）：
- 更新项目状态（当前 Step、测试数量等）
- 如有新的关键技术经验，添加到对应章节
- 保持简洁，避免与 PROGRESS.md 重复

## 4. 自动触发方法论提炼

运行检测脚本判断是否需要提炼：
```bash
bash /root/gaojian/working/seia/.claude/hooks/check-distill-needed.sh
```

**自动执行条件**（满足任一即自动运行 `/distill-insights`，无需询问用户）：
- 检测脚本输出了提醒（有未提炼的新发现）
- 本次 checkpoint 保存了 3 条以上新发现
- 某个 Step 刚完成（里程碑时刻）
- 有发现明确验证或证伪了 principles.md 原则

**仅建议但不自动执行的条件**：
- 检测脚本无输出但本次有 1-2 条新发现
- 不确定发现是否足够成熟

## 5. 自动提交

将所有变更提交到 git 并推送：
- `git add` 本次修改的文件（`devlog/`、`PROGRESS.md` 及其他更新的文档）
- 提交信息格式：`checkpoint：<简要描述保存的内容>`
- 提交后 `git push`
- 注意：如果 step 4 自动触发了 `/distill-insights`，其变更会包含在同一次或紧接的提交中

## 6. 确认输出

告知用户：
- 保存了哪些发现（列表）
- 更新了哪些文件
- 是否自动执行了 `/distill-insights`（附理由）
- 提交哈希
- 如果没有新发现需要保存，也明确说明
