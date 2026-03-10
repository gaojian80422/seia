#!/bin/bash
# 检测是否需要运行 /distill-insights
# 输出提醒文本（如需要）或空（不需要）
# 检测逻辑（按优先级）：
#   1. findings 有未提交的变更（正在写新发现）
#   2. git 中 findings 最后提交晚于 methodology.md 最后提交
#   3. findings 文件存在但 methodology.md 不存在

PROJECT_ROOT="/root/gaojian/working/seia"
METHODOLOGY="$PROJECT_ROOT/devlog/methodology.md"
METHODOLOGY_DIR="$PROJECT_ROOT/devlog/methodology"

# 如果 methodology.md 和 methodology/ 都不存在，肯定需要
if [ ! -f "$METHODOLOGY" ] && [ ! -d "$METHODOLOGY_DIR" ]; then
    echo "[distill-insights 提醒] methodology.md 不存在，建议运行 /distill-insights 创建方法论文档。"
    exit 0
fi

NEEDS_DISTILL=false
REASONS=""

# 检查 1: findings 有未提交的变更
UNSTAGED=$(git -C "$PROJECT_ROOT" diff --name-only -- "devlog/step*-findings.md" 2>/dev/null)
STAGED=$(git -C "$PROJECT_ROOT" diff --cached --name-only -- "devlog/step*-findings.md" 2>/dev/null)
UNTRACKED=$(git -C "$PROJECT_ROOT" ls-files --others --exclude-standard -- "devlog/step*-findings.md" 2>/dev/null)

if [ -n "$UNSTAGED" ] || [ -n "$STAGED" ] || [ -n "$UNTRACKED" ]; then
    NEEDS_DISTILL=true
    CHANGED_FILES=$(echo "$UNSTAGED $STAGED $UNTRACKED" | tr ' ' '\n' | sort -u | xargs)
    REASONS="$REASONS\n  - findings 有未提交的变更: $CHANGED_FILES"
fi

# 检查 2: git 提交时间比较（可靠，不受文件系统 mtime 影响）
METH_COMMIT_TIME=$(git -C "$PROJECT_ROOT" log -1 --format="%ct" -- devlog/methodology.md devlog/methodology/ 2>/dev/null || echo 0)
FINDINGS_COMMIT_TIME=$(git -C "$PROJECT_ROOT" log -1 --format="%ct" -- "devlog/step*-findings.md" 2>/dev/null || echo 0)

if [ "$FINDINGS_COMMIT_TIME" -gt "$METH_COMMIT_TIME" ] 2>/dev/null; then
    NEEDS_DISTILL=true
    METH_LAST_COMMIT=$(git -C "$PROJECT_ROOT" log -1 --format="%H" -- devlog/methodology.md devlog/methodology/ 2>/dev/null)
    if [ -n "$METH_LAST_COMMIT" ]; then
        NEW_COMMITS=$(git -C "$PROJECT_ROOT" log --oneline "$METH_LAST_COMMIT"..HEAD -- "devlog/step*-findings.md" 2>/dev/null)
        COMMIT_COUNT=$(echo "$NEW_COMMITS" | grep -c . 2>/dev/null || echo 0)
        REASONS="$REASONS\n  - devlog/ 有 $COMMIT_COUNT 个提交晚于 methodology 最后更新"
    fi
fi

# 输出
if [ "$NEEDS_DISTILL" = true ]; then
    echo "[distill-insights 提醒] 检测到未提炼的实验发现："
    echo -e "$REASONS"
    echo "  → 建议运行 /distill-insights 提炼方法论洞见"
fi
