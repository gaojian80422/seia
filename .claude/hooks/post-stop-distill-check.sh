#!/bin/bash
# Stop hook: 工作完成后检查是否需要 distill-insights
# 只在 devlog/ 有未提交变更或 findings 提交晚于 methodology 提交时才输出提醒

PROJECT_ROOT="/root/gaojian/working/seia"

# 条件 1: devlog/ 有未提交的变更（正在写 findings）
HAS_UNSTAGED=$(git -C "$PROJECT_ROOT" diff --name-only -- "devlog/step*-findings.md" 2>/dev/null)
HAS_STAGED=$(git -C "$PROJECT_ROOT" diff --cached --name-only -- "devlog/step*-findings.md" 2>/dev/null)

# 条件 2: findings 最后提交晚于 methodology 最后提交
METH_COMMIT_TIME=$(git -C "$PROJECT_ROOT" log -1 --format="%ct" -- devlog/methodology.md devlog/methodology/ 2>/dev/null || echo 0)
FINDINGS_COMMIT_TIME=$(git -C "$PROJECT_ROOT" log -1 --format="%ct" -- "devlog/step*-findings.md" 2>/dev/null || echo 0)
FINDINGS_NEWER=false
if [ "$FINDINGS_COMMIT_TIME" -gt "$METH_COMMIT_TIME" ] 2>/dev/null; then
    FINDINGS_NEWER=true
fi

if [ -n "$HAS_UNSTAGED" ] || [ -n "$HAS_STAGED" ] || [ "$FINDINGS_NEWER" = true ]; then
    DISTILL_CHECK=$(bash /root/gaojian/working/seia/.claude/hooks/check-distill-needed.sh 2>/dev/null)
    if [ -n "$DISTILL_CHECK" ]; then
        echo "$DISTILL_CHECK"
    fi
fi
