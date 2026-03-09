#!/bin/bash
# 检测是否需要运行 /distill-insights
# 输出提醒文本（如需要）或空（不需要）
# 检测逻辑：
#   1. devlog/step*-findings.md 比 devlog/methodology.md 更新
#   2. 新发现数量 >= 3（通过 git diff 统计新增的 "## 发现" 条目）

PROJECT_ROOT="/root/gaojian/working/seia"
METHODOLOGY="$PROJECT_ROOT/devlog/methodology.md"
DEVLOG_DIR="$PROJECT_ROOT/devlog"

# 如果 methodology.md 不存在，肯定需要
if [ ! -f "$METHODOLOGY" ]; then
    echo "[distill-insights 提醒] methodology.md 不存在，建议运行 /distill-insights 创建方法论文档。"
    exit 0
fi

METH_MTIME=$(stat -c %Y "$METHODOLOGY" 2>/dev/null || echo 0)

# 检查是否有比 methodology.md 更新的 findings 文件
NEWER_FILES=""
NEWER_COUNT=0
for f in "$DEVLOG_DIR"/step*-findings.md; do
    [ -f "$f" ] || continue
    FILE_MTIME=$(stat -c %Y "$f" 2>/dev/null || echo 0)
    if [ "$FILE_MTIME" -gt "$METH_MTIME" ]; then
        NEWER_FILES="$NEWER_FILES $(basename "$f")"
        NEWER_COUNT=$((NEWER_COUNT + 1))
    fi
done

# 通过 git 检查 devlog/ 中未被 methodology.md 反映的提交数
METH_LAST_COMMIT=$(git -C "$PROJECT_ROOT" log -1 --format="%H" -- devlog/methodology.md 2>/dev/null)
if [ -n "$METH_LAST_COMMIT" ]; then
    NEW_DEVLOG_COMMITS=$(git -C "$PROJECT_ROOT" log --oneline "$METH_LAST_COMMIT"..HEAD -- "devlog/step*-findings.md" 2>/dev/null | wc -l)
else
    NEW_DEVLOG_COMMITS=0
fi

# 决策
if [ "$NEWER_COUNT" -gt 0 ] || [ "$NEW_DEVLOG_COMMITS" -gt 0 ]; then
    echo "[distill-insights 提醒] 检测到未提炼的实验发现："
    if [ "$NEWER_COUNT" -gt 0 ]; then
        echo "  - $NEWER_COUNT 个 findings 文件比 methodology.md 更新:$NEWER_FILES"
    fi
    if [ "$NEW_DEVLOG_COMMITS" -gt 0 ]; then
        echo "  - devlog/ 有 $NEW_DEVLOG_COMMITS 个新提交未反映到 methodology.md"
    fi
    echo "  → 建议运行 /distill-insights 提炼方法论洞见"
fi
