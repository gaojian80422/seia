# SEIA Project Structure

```
seia_project/
├── CLAUDE.md                          # 项目记忆文件，每次Claude Code会话自动加载
├── docs/
│   ├── principles_v3.1.md             # 总体原则手册 v3.1（已修复全部错误）
│   ├── spec_v3.1.md                   # 技术设计规格 v3.1（已修复全部错误）
│   ├── TODO.md                        # 12个待解决问题（按优先级排序）
│   └── conversation_history.md        # 完整对话记录（需你手动放入）
├── .claude/
│   ├── rules/                         # 自动加载的项目规则
│   │   ├── architecture.md            # 架构规则（种子、分裂、连接、冻结、家族）
│   │   ├── predictive-coding.md       # 预测编码规则
│   │   ├── fm-metrics.md              # FM度量衡规则
│   │   ├── mutation.md                # 变异规则
│   │   ├── testing.md                 # 测试规则和成功标准
│   │   └── coding-style.md            # 代码风格和命名规范
│   ├── skills/                        # 可调用的工作流
│   │   ├── run-experiment/SKILL.md    # 运行实验并收集FM曲线
│   │   ├── validate-mechanism/SKILL.md # 验证机制是否符合规格
│   │   └── review-architecture/SKILL.md # 架构审查（在子agent中运行）
│   └── agents/                        # 子agent
│       └── codebase-explorer.md       # 代码探索agent（只读）
├── src/                               # 核心源码（待实现）
├── tests/                             # 测试（待实现）
├── experiments/                       # 实验脚本（待实现）
└── data/                              # 数据（待生成）
```

## 使用方式

1. 解压 seia_project.tar.gz 到你的工作目录
2. 将完整对话记录放入 docs/conversation_history.md
3. 在项目目录下启动 Claude Code
4. 第一个任务：解决 TODO.md 中的 #1（预测编码更新规则），然后实现种子节点并在1D位移数据上验证
