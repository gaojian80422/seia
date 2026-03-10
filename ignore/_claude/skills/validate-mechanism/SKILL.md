---
name: validate-mechanism
description: Validate that a specific SEIA mechanism works correctly. Use when implementing or debugging predictive coding, bifurcation, freezing, FM, routing, or challenge.
allowed-tools: Read, Bash, Write, Grep
---

# 验证机制

1. 阅读相关 spec 章节（参考 docstring 或询问用户）
2. 阅读 `src/` 中的实现代码
3. 检查 spec 与代码的一致性：
   - 所有 spec 要求是否已实现？
   - 是否有偏离 spec 的地方？
   - 边界情况是否处理？
4. 运行 `tests/` 中的相关单元测试
5. 如果单元测试通过，运行最小集成测试
6. 报告：实现与 spec 一致 / 发现偏差 / 测试通过/失败

## 收尾提示
7. 如果发现了偏差或 bug，提醒用户运行 `/checkpoint` 保存发现
8. 如果是独立调用（非 `/next-step` 流程内），明确提示："验证结果需要 `/checkpoint` 保存，否则发现可能丢失"
