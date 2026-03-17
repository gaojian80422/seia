# SEIA - Self-Evolving Intelligence Architecture（自演化智能架构）

## 当前阶段：v6 架构探索 — 粒子介质 + 公理驱动的自生长框架

v5 Cell 架构（39 步实验）已归档至 `archive/v5-cell-architecture/`。
当前处于理论验证和新 spec 设计阶段。

## 语言要求
- 交互语言用中文
- 除代码外其他用中文，文档，代码注释等

## 任何时候忽略 `archive` 归档目录

## 分级
- 从上到下为 principles.md → spec.md → 代码 → 测试实验
- **上级中绝对要避免引入下级的内容，防止内容膨胀** 核心约束

## 工作流

- 新会话先读 `PROGRESS.md`
- 复杂任务使用 superpowers skills（brainstorming → writing-plans → executing-plans）
- 重要发现立即写入 `devlog/stepN-findings.md`
- Step 完成后更新 `PROGRESS.md` + 如有值得记录的方法论洞见，简洁描述进入 `devlog/methodology.md`
- findings 文件超过 20 个时，确认洞见已进 methodology.md 后清理旧文件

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
自演化智能架构，基于三条基础公理（自由能最小化、对称性、重整化）驱动粒子介质上的自生长。从最小种子出发，通过局部学习 + 稀疏全局信号训练，结构从动力学中涌现。最终目标是在可重构芯片上实现软硬件协同演化。

## 技术栈
- Python 3.10+, PyTorch

## 文档架构
- `PROGRESS.md` — 项目状态快照（/clear 后的恢复入口）
- `docs/principles.md` — 总体原则手册（为什么）
- `docs/spec.md` — 技术设计规格（是什么 & 怎么做）（待新建）
- `devlog/methodology.md` — 方法论洞见汇总（v5 时期积累，大部分跨架构适用）
- `docs/Claude-自生长演化模型中的先验设置.md` — 与 Claude 的架构探索对话记录（参考）
- `archive` — 所有归档文件存放在此

## 开发环境
- enable 脚本是 bash 格式，zsh 下不能直接 source，需用 bash -c 包裹
- 运行命令：`bash -c 'source /root/gaojian/seia_env/enable && <命令>'`
- Python 3.10.18, PyTorch 2.7.1, CUDA 可用

## 代码风格
- 小而聚焦的模块，一个机制一个文件
- 每个机制必须独立可测
- 变量名与 spec 术语一致

## CUDA 规则
- **所有模型和实验代码必须默认使用 CUDA**（`device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`）
- 模型创建后必须 `.to(device)`
- 数据加载后必须 `.to(device)`
- `register_buffer` 的 tensor 会自动跟随模型设备，无需额外处理
- 单元测试可以在 CPU 上运行（速度快），但实验脚本（experiments/）必须用 GPU

## 测试规则
- 每个机制必须独立可测
- 实验日志记录关键指标并保存到 `devlog/log/stepN-name.xxx` 文件中，结束后给出每个文件路径和简要说明其作用

## 入库相关
- 使用 git mv 可跟踪，该文件确实要删除除外
- 永远不要使用 git push -f
- 入库时候 commit 代码然后 push
