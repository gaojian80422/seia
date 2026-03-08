# SEIA 项目结构

```
seia/
├── CLAUDE.md                          # 项目配置，每次 Claude Code 会话自动加载
├── PROGRESS.md                        # 项目进度与待解决问题
├── docs/
│   ├── principles.md                  # 总体原则手册 v3.1
│   ├── spec.md                        # 技术设计规格 v3.1
│   └── conversation_history.md        # 完整对话记录
├── devlog/                            # 调试结论与设计决策记录
├── .claude/
│   ├── rules/                         # 自动加载的项目规则
│   │   ├── architecture.md            # 架构规则（种子、分裂、连接、冻结、家族）
│   │   ├── predictive-coding.md       # 预测编码规则
│   │   ├── fm-metrics.md              # FM 度量规则
│   │   ├── mutation.md                # 变异规则
│   │   ├── testing.md                 # 测试规则和成功标准
│   │   └── coding-style.md            # 代码风格和命名规范
│   ├── skills/                        # 可调用的工作流
│   │   ├── run-experiment/SKILL.md    # 运行实验并收集 FM 曲线
│   │   ├── validate-mechanism/SKILL.md # 验证机制是否符合规格
│   │   └── review-architecture/SKILL.md # 架构对齐审查
│   └── agents/                        # 子 agent
│       └── codebase-explorer.md       # 代码探索 agent（只读）
├── src/                               # 核心源码（待实现）
├── tests/                             # 测试（待实现）
├── experiments/                       # 实验脚本（待实现）
└── data/                              # 数据（待生成）
```

## 使用方式

1. 第一个任务：解决 PROGRESS.md 中的 #1（预测编码更新规则），然后实现种子节点并在 1D 位移数据上验证
