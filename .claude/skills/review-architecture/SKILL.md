---
name: review-architecture
description: Review code against SEIA design spec and principles. Use when checking if implementation aligns with architecture or after major changes.
allowed-tools: Read, Grep, Glob
context: fork
agent: Explore
---

# 架构对齐审查

1. 阅读 `docs/spec.md` 和 `docs/principles.md`
2. 扫描 `src/` 中所有机制的实现
3. 逐机制验证：
   - 是否与 spec 章节一致（交叉引用 § 编号）
   - 是否违反核心原则（禁止反向传播、不强制三元、预测接口不可变）
   - FM 计算在所有使用处是否一致
   - 命名是否符合代码风格规则
4. 检查 spec 中尚未实现的项目
5. 输出总结：一致 / 不一致 / 缺失项
