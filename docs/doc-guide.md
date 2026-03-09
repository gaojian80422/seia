# SEIA 文档架构指南

## 设计原则

1. **按性质组织，非按时间**：文档按"它是什么"归类，不按"什么时候写的"
2. **单一事实源**：每条信息只在一个地方维护，其他地方引用
3. **可恢复性**：`PROGRESS.md` 是恢复入口，/clear 后读它就能接上
4. **随项目生长**：结构支持从单节点到多 Tile 集群的演化

## 目录结构

```
PROGRESS.md          ← 当前状态（只保留最新，是恢复入口）
CLAUDE.md            ← Claude Code 指令（不放项目内容）

docs/
  principles.md      ← 总体原则手册（为什么）
  spec.md            ← 技术设计规格（是什么 & 怎么做）
  doc-guide.md       ← 本文件：文档架构说明
  conversation_history.md ← 设计对话记录

.claude/rules/       ← 操作规则与经验（怎么用 & 踩过什么坑）
  architecture.md    ← 架构约束 + PI 压缩经验
  freezing.md        ← 冻结/挑战操作规则 + 阈值经验
  mutation.md        ← 变异原语约束 + μ 值经验
  fm-metrics.md      ← FM 计算规则 + 数据域敏感度经验
  predictive-coding.md ← 预测编码核心约束
  observation-frame.md ← 观察帧接口 + 数据新鲜度经验
  coding-style.md    ← 代码风格与命名约定
  testing.md         ← 测试规则 + 成功标准 + 检查清单

devlog/
  step0-findings.md  ← Step 0 实验发现与调试结论
  step1-findings.md  ← （未来）Step 1 实验发现
  ...
  methodology.md     ← 方法论与哲学洞见提炼（跨 Step 高层经验）
  decision-*.md      ← （未来）跨 Step 的重要设计决策
```

### .claude/rules/ 与 spec.md 的关系
- **spec.md** 定义"是什么"：技术设计规格（单一事实源）
- **rules/** 定义"怎么用"和"踩过什么坑"：操作约束 + 实验经验 + 洞见引用
- rules 不重述 spec 内容，只引用 spec 章节号（如"详见 spec §8"）
- 新经验写入 rules，设计变更写入 spec

## 各文档职责

### PROGRESS.md — 项目状态快照
- **内容**：当前阶段、当前状态、待解决问题、已完成列表、下一步
- **写入时机**：每个 Step 完成时、/clear 前
- **不放什么**：详细分析、调试过程、历史决策理由（这些在 devlog）
- **保持简洁**：只放最新状态，过期内容移到 devlog 或删除

### docs/spec.md — 技术规格（单一事实源）
- **内容**：所有已确认的技术设计
- **写入时机**：设计决策确定后
- **不放什么**：实验数据、调试过程
- **更新规则**：实验发现可能推翻或修正 spec，此时更新 spec 并在 devlog 记录原因

### devlog/*.md — 调试结论与设计决策
- **命名规则**：
  - `step{N}-findings.md`：每个 Step 的实验发现（现象、分析、影响、预判）
  - `decision-{topic}.md`：跨 Step 的重要设计决策（当决策影响多个 Step 时）
- **内容**：非显而易见的结论——仅记录"下次再遇到类似问题，我需要知道什么"
- **不放什么**：流水账、显而易见的事情（如"安装了 pytest"）

## 信息流向

```
实验 → devlog/stepN-findings.md（原始发现）
                ↓
        影响设计？ → 是 → 更新 docs/spec.md + devlog/decision-*.md
                ↓
        更新进度 → PROGRESS.md（状态快照）
```

## 随项目增长的扩展策略

### Phase 1（当前）：单目录足够
- 5-10 个 devlog 文件，手动浏览即可

### Phase 2（多节点/虚拟 Tile）：按子系统分类
```
devlog/
  learning/          ← 预测编码、学习规则相关
  growth/            ← 分裂、变异、冻结相关
  fm/                ← FM 度量、贡献分配相关
  infra/             ← 硬件映射、Tile 管理相关
```

### Phase 3+（硬件协同）：独立文档仓库
- 硬件相关文档可能需要与固件/RTL 代码仓库同步
- 考虑将 `docs/` 提升为独立仓库或 submodule

## 什么时候写文档

**必须记录**：
- 实验中非预期的现象（如瓶颈层的不可消除误差）
- 违反直觉的结论（如简单架构优于复杂架构）
- 影响后续设计的发现（如在线学习的遗忘振荡）
- 做出的设计决策及其理由

**不必记录**：
- 按计划顺利完成的常规操作
- 已写在代码注释/docstring 中的信息
- 临时的调试尝试（除非结论有长期价值）
