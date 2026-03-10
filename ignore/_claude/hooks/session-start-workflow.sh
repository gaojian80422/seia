#!/bin/bash
# SessionStart hook: 新会话开始时提醒标准工作流
# matcher 为空 = 所有新会话都触发（包括 compact 恢复）

PROJECT_ROOT="/root/gaojian/working/seia"

# 读取当前进度摘要
if [ -f "$PROJECT_ROOT/PROGRESS.md" ]; then
    # 提取"当前阶段"和"下一步"信息
    CURRENT=$(grep -A1 "^## 当前阶段" "$PROJECT_ROOT/PROGRESS.md" 2>/dev/null | tail -1)
    NEXT_STEP=$(grep -A5 "^## 下一步" "$PROJECT_ROOT/PROGRESS.md" 2>/dev/null | head -5)

    echo "[工作流提醒] 项目状态：$CURRENT"
    if [ -n "$NEXT_STEP" ]; then
        echo "$NEXT_STEP"
    fi
    echo ""
    echo "可用命令："
    echo "  /next-step    — 开始下一步的完整工作流（读取进度→计划→执行→测试→记录→提炼→提交）"
    echo "  /checkpoint   — 保存当前发现（自动触发提炼和提交）"
fi

# 检查是否有未提炼的发现
DISTILL_CHECK=$(bash "$PROJECT_ROOT/.claude/hooks/check-distill-needed.sh" 2>/dev/null)
if [ -n "$DISTILL_CHECK" ]; then
    echo ""
    echo "$DISTILL_CHECK"
fi
