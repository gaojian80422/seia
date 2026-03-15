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

## 标准工作流

开始新 Step 的完整流程

### 阶段 1：读取进度
- 读取 `PROGRESS.md`：当前状态、待解决问题
- 读取最近的 `devlog/stepN-findings.md`：上一步发现与上下文
- 告知用户当前位置和下一步目标

### 阶段 2：计划
- 使用 `superpowers:writing-plans` 生成实现计划
- **项目上下文**（计划前必须读取）：`docs/spec.md` 相关章节 + `devlog/methodology.md` 精炼汇总
- 每个机制必须独立可测
- **自动流转**：计划完成后**默认直接执行**，无需等待用户确认

### 阶段 3：执行实现
- 使用 `superpowers:executing-plans` 或 `superpowers:subagent-driven-development` 执行计划
- 遇到 bug 时使用 `superpowers:systematic-debugging`
- 运行全量测试：`bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`
- 重要发现**立即写入 devlog**，不攒到最后

### 阶段 4：运行实验

**执行与收集**：运行实验脚本 `experiments/stepN_xxx.py`，收集 FM 曲线、预测误差、拓扑变化、生长/灭亡/冻结/挑战事件。

**预测回顾**：对比实际结果与开始前的预测。准确项 → 记录"验证了洞见 X"；偏差大的项 → 分析偏差原因，可能产生新洞见。对比结论写入 `devlog/stepN-findings.md`。

### 阶段 5：问题识别与解决
- 对所有发现**显式分级**（P0-P3），参见下方"问题管理"
- P0/P1 必须在收尾前解决：分析根因 → 找解决方案 → 重跑测试/实验验证 → 将完整解决过程（问题→根因→方案→验证）写入 devlog
- P2 写入 PROGRESS.md "待解决问题"
- P3 写入 devlog

### 阶段 6：更新
1. 使用 `superpowers:verification-before-completion` 确认工作完成
2. 更新 `PROGRESS.md`（严格遵守下方"PROGRESS.md 防膨胀规则"）：
   - "当前状态"：更新一行状态摘要
   - "下一步预告"：更新下一步要做什么
   - "已完成"：追加一行 `[x]` 条目
   - "待解决问题"：追加发现的新问题，已经解决的问题项删除
   - **禁止**在 PROGRESS.md 中写入其他内容
3. 提交推送，格式：`Step N 完成：<描述> + M 测试通过`
4. **方法论提炼**（三维分析框架）：
   - **方法论层**：通用设计方法、可复用实验模式、可泛化的教训
   - **哲学层**：验证/挑战了 `principles.md` 哪条原则、更深层设计直觉
   - **预测层**：对后续 Step 的预判和注意事项
   - 更新对应 `devlog/methodology/XX-*.md` 洞见文件（每条含：提炼/指导意义）+ 同步 `devlog/methodology.md` 精炼汇总, 洞见文件和精炼汇总都禁止写入哲学方法论层面外的内容。
5. 提炼变更单独提交，格式：`更新方法论提炼：<描述>`

### 阶段 7: 逆向挑战
- 逆向审查对抗挑战上层: 测试实验 → spec.md → principles.md
- 使用哲学层面，方法论，数学上，物理的方法进行指导。不限于本工程提炼出的洞见
- 生成逆向挑战的总结报告，保存到文件，`devlog/review/`每实验一个，不要直接修改spec.md和principles.md
- review中需要实验验证的更新到 `PROGRESS.md`
- review中确实需要更改spec设计和principles的，写入 `PROGRESS.md` 入库后给出报告等我审批
- 汇报：关键发现、验证标准、同步的文档、下一步预告、提交哈希

## 问题管理

实验验证后必须显式执行问题识别与分级，确保重要问题不被埋没在 findings 中。

### 问题分级

| 级别 | 含义 | 处理时机 | 示例 |
|------|------|---------|------|
| **P0 阻塞** | 阻止当前 Step 继续 | 立即解决，解决前不进入下一阶段 | 核心机制不工作、测试无法通过 |
| **P1 重要** | 影响设计/架构，不解决会累积风险 | 当前 Step 内解决或制定明确方案 | 阈值跨域失效、机制触发条件不合理 |
| **P2 改进** | 设计债务，可延后但需追踪 | 记录到 PROGRESS.md，在后续 Step 解决 | 性能优化、边界情况处理 |
| **P3 观察** | 有价值的观察，暂不需行动 | 记录到 devlog，可能在未来升级 | 非预期但不影响功能的现象 |

## PROGRESS.md 防膨胀规则

PROGRESS.md 是状态快照，不是 devlog 副本。详细内容的唯一事实源是 `devlog/stepN-findings.md`。

**PROGRESS.md 只允许包含**：
- "当前阶段"：1-2 行当前 Phase/Step
- "当前状态"：每 Step 一行摘要（`Step N（主题）状态：M/N 标准达成`），加测试总数
- "待解决问题"：活跃的 P2+ 问题（已解决的移入"已完成"或直接删除）
- "已完成"：每 Step 一行 `[x]` 条目
- "下一步"：当前规划

**PROGRESS.md 禁止包含**：
- Step 关键发现段落（→ devlog）
- 实验结果数据表格（→ devlog）
- 新增文件/API 列表（→ devlog）
- 已解决阻塞项的历史记录（→ devlog 或删除）
- 已完成 Phase 的路线图（删除）

**写入检查**：每次更新 PROGRESS.md 后，检查总行数。若超过 200 行，审查是否有内容应该只存在于 devlog。

## 文档与发现记录
- 重要发现 = 非预期现象、违反直觉的结论、影响设计的发现、决策及理由
- 发现中的问题必须**显式分级**（P0-P3），不能只记录现象不评估影响

## 项目简介
自演化神经架构，从最小种子生长，通过预测编码（局部预测误差，无反向传播）学习，冻结成熟参数，持续演化永不重置。最终目标是在可重构芯片上实现软硬件协同演化。

## 技术栈
- Python 3.10+, PyTorch

## 文档架构
- `PROGRESS.md` — 项目状态快照（/clear 后的恢复入口，只保留最新状态）
- `docs/principles.md` — 总体原则手册（为什么）
- `docs/spec.md` — 技术设计规格（是什么 & 怎么做）
- `docs/doc-guide.md` — 文档架构指南（详细的组织规则）
- `devlog/stepN-findings.md` — 各 Step 的实验发现与调试结论
- `devlog/methodology.md` — 方法论与哲学洞见精炼汇总（详情见 `devlog/methodology/` 各文件）
- `docs/conversation_history.md` — 设计对话记录

各文档的详细组织规则见 `docs/doc-guide.md`。

## 开发环境
- enable 脚本是 bash 格式，zsh 下不能直接 source，需用 bash -c 包裹
- 运行命令：`bash -c 'source /root/gaojian/seia_env/enable && <命令>'`
- 示例：`bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`
- Python 3.10.18, PyTorch 2.7.1, CUDA 可用

## 代码风格
- 小而聚焦的模块，一个机制一个文件
- 每个机制必须独立可测
- 变量名与 spec 术语一致（如 `prediction`、`epsilon`、`fm_balance`、`genome`、`receptor`）
- 每次实验必须记录 FM 曲线和预测误差

## 测试规则

- 每个机制必须独立可测
- 实验日志（必须记录）
  - FM 曲线（逐节点 + 汇总）
  - 预测误差随时间变化
  - 节点数量、拓扑结构、冻结事件
  - 每次分裂和冻结事件保存 checkpoint
- 成功标准（全部通过）
- 回归测试

## 入库相关

- 使用git mv可跟踪，该文件确实要删除除外
- 永远不要使用git push -f
- 入库时候commit代码然后push

