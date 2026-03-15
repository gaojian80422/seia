# SEIA - Self-Evolving Intelligence Architecture（自演化智能架构）

## 语言要求
- 交互语言用中文
- 除代码外其他用中文，文档，代码注释等

## 分级
- 从上到下为 principles.md → spec.md → 代码 → 测试实验
- **上级中绝对要避免引入下级的内容，防止内容膨胀** 核心约束

## Superpowers 优先级
- 本文档定义**项目特有流程**（WHAT to do）
- Superpowers skills 提供**通用工程方法**（HOW to do）
- 冲突时以本文档为准（用户指令优先于 skill 默认行为）

## 工作流

- 新会话先读 `PROGRESS.md`
- 复杂任务使用 superpowers skills（brainstorming → writing-plans → executing-plans）
- 重要发现立即写入 `devlog/stepN-findings.md`
- Step 完成后更新 `PROGRESS.md` + 如有值得记录的方法论洞见，更新 `devlog/methodology.md`

## 问题管理

实验验证后必须显式执行问题识别与分级，确保重要问题不被埋没在 findings 中。

| 级别 | 含义 | 处理时机 | 示例 |
|------|------|---------|------|
| **P0 阻塞** | 阻止当前 Step 继续 | 立即解决 | 核心机制不工作、测试无法通过 |
| **P1 重要** | 影响设计/架构 | 当前 Step 内解决 | 阈值跨域失效、机制触发条件不合理 |
| **P2 改进** | 设计债务 | 记录到 PROGRESS.md | 性能优化、边界情况处理 |
| **P3 观察** | 有价值的观察 | 记录到 devlog | 非预期但不影响功能的现象 |

## PROGRESS.md 防膨胀规则

PROGRESS.md 是状态快照，不是 devlog 副本。

**只允许包含**：当前阶段、每 Step 一行状态摘要、待解决问题（P2+）、已完成列表、下一步规划。

**禁止包含**：详细发现、数据表格、文件列表、已解决问题的历史。超过 200 行需审查。

## 项目简介
自演化神经架构，从最小种子生长，通过预测编码（局部预测误差，无反向传播）学习，冻结成熟参数，持续演化永不重置。最终目标是在可重构芯片上实现软硬件协同演化。

## 技术栈
- Python 3.10+, PyTorch

## 文档架构
- `PROGRESS.md` — 项目状态快照（/clear 后的恢复入口）
- `docs/principles.md` — 总体原则手册（为什么）
- `docs/spec.md` — 技术设计规格（是什么 & 怎么做）
- `docs/doc-guide.md` — 文档架构指南
- `devlog/stepN-findings.md` — 各 Step 的实验发现与调试结论
- `devlog/methodology.md` — 方法论洞见汇总

## 开发环境
- enable 脚本是 bash 格式，zsh 下不能直接 source，需用 bash -c 包裹
- 运行命令：`bash -c 'source /root/gaojian/seia_env/enable && <命令>'`
- Python 3.10.18, PyTorch 2.7.1, CUDA 可用

## 代码风格
- 小而聚焦的模块，一个机制一个文件
- 每个机制必须独立可测
- 变量名与 spec 术语一致（如 `prediction`、`epsilon`、`fm_balance`、`genome`、`receptor`）

## 测试规则
- 每个机制必须独立可测
- 实验日志必须记录：FM 曲线、预测误差、拓扑变化、冻结事件
- 回归测试

## 入库相关
- 使用 git mv 可跟踪，该文件确实要删除除外
- 永远不要使用 git push -f
- 入库时候 commit 代码然后 push
