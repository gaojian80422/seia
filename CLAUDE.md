# SEIA - Self-Evolving Intelligence Architecture（自演化智能架构）

## 语言要求
- 交互语言用中文
- 除代码外其他用中文，文档，代码注释等

## 标准工作流

开始新 Step 的完整流程（使用 `/next-step` 一键启动）：

```
读取 PROGRESS.md → 计划模式（设计方案）→ 用户审批 → 执行实现 → 运行测试
→ 运行实验 → 记录发现(devlog) → 更新 PROGRESS.md → 提炼方法论 → 提交推送
```

**自动化触发点**：
- **SessionStart**：显示项目状态 + 提醒 `/next-step`
- **Stop**（每次工作完成后）：检测是否有未提炼的发现
- **PreCompact**（上下文压缩前）：检测并提醒未完成的提炼
- **`/checkpoint`**：保存发现 → 自动检测并执行 `/distill-insights` → 自动提交推送
- **`/distill-insights`**：提炼方法论 → 自动提交推送

## 文档与发现记录
- 实验中产生重要发现时，**立即写入 devlog**，不要攒到实验结束
- 重要发现 = 非预期现象、违反直觉的结论、影响设计的发现、决策及理由
- 用 `/checkpoint` 显式保存当前所有发现并更新 PROGRESS.md（自动触发提炼和提交）
- 用 `/distill-insights` 提炼方法论和哲学层面的经验（自动检测触发 + 手动调用）

## 主动提示
- 在必要时候提示架构，设计，文档，代码，工作流，claude code 相关 agent, skills, rules 等是否要更新和重构
- **方法论提炼**由自动化检测脚本触发，以下场景也应主动提议：
  - 调试过程中产生了违反直觉的结论，暗示更深层的设计规律时
  - 同一类问题（如阈值调整、信号方向）在不同 Step 中反复出现时

## 项目简介
自演化神经架构，从最小种子生长，通过预测编码（局部预测误差，无反向传播）学习，冻结成熟参数，持续演化永不重置。最终目标是在可重构芯片上实现软硬件协同演化。

## 当前阶段
Phase 2 进行中。Step 4（反应扩散方程 + 纵向分裂）已完成。下一步 Step 5（变异原语）。

## 技术栈
- Python 3.10+, PyTorch

## 文档架构
- `PROGRESS.md` — 项目状态快照（/clear 后的恢复入口，只保留最新状态）
- `docs/principles.md` — 总体原则手册（为什么）
- `docs/spec.md` — 技术设计规格（是什么 & 怎么做）
- `docs/doc-guide.md` — 文档架构指南（详细的组织规则）
- `devlog/stepN-findings.md` — 各 Step 的实验发现与调试结论
- `devlog/methodology.md` — 方法论与哲学洞见提炼（跨 Step 的高层经验）
- `docs/conversation_history.md` — 设计对话记录

实现任何机制前**先读对应的 spec 章节**。spec 共 20 章，覆盖种子结构、分裂、连接、FM 度量、路由等。
实验完成后**先写 devlog 记录发现**，再更新 PROGRESS.md，最后检查是否需要 `/distill-insights` 提炼方法论。

## 核心约束
1. **只用预测编码** — 禁止反向传播。每个节点最小化自己的局部预测误差。
2. **单节点种子** — 从一个带预测接口的 MLP 节点起步。三元结构可涌现，不强制。
3. **预测接口宽度 = 物理带宽** — 硬件常量，禁止变异。
4. **FM 分母 = 能量（焦耳）** — 模拟阶段用三维代理（算力×激活 + 数据传输量 + 深度）。
5. **永不归零** — 参数从首次训练起持续演化。冻结不是删除。
6. **观察帧 = 环境快照** — 由感知区域（原始数据）+ 可选语义区域（标签/元信息）组成。无独立"输出层"，输出即预测的下一帧。掩码区分"有观察值"和"需预测"的位置。详见 spec §14。

## 代码风格
- 小而聚焦的模块，一个机制一个文件
- 每个机制必须独立可测
- 变量名与 spec 术语一致（如 `prediction_error`、`fm_value`、`spawn_cost`）
- 每次实验必须记录 FM 曲线和预测误差

## 入库相关
- 使用git mv可跟踪，该文件确实要删除除外
- 永远不要使用git push -f
- 入库时候commit代码然后push

## 开发环境
- enable 脚本是 bash 格式，zsh 下不能直接 source，需用 bash -c 包裹
- 运行命令：`bash -c 'source /root/gaojian/seia_env/enable && <命令>'`
- 示例：`bash -c 'source /root/gaojian/seia_env/enable && python3 -m pytest tests/ -v'`
- Python 3.10.18, PyTorch 2.7.1, CUDA 可用
