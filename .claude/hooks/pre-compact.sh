#!/bin/bash
# PreCompact hook: 压缩前保存转录路径，供压缩后恢复使用
# 读取 stdin 中的 JSON 输入，提取 transcript_path 和 trigger

INPUT=$(cat)
TRANSCRIPT_PATH=$(echo "$INPUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('transcript_path',''))" 2>/dev/null)
TRIGGER=$(echo "$INPUT" | python3 -c "import sys,json; d=json.load(sys.stdin); print(d.get('trigger','unknown'))" 2>/dev/null)
TIMESTAMP=$(date '+%Y-%m-%d %H:%M:%S')

# 保存到项目的临时文件，供 SessionStart hook 读取
STATE_FILE="/root/gaojian/working/seia/.claude/last_compact_state.json"
cat > "$STATE_FILE" << EOF
{
  "timestamp": "$TIMESTAMP",
  "trigger": "$TRIGGER",
  "transcript_path": "$TRANSCRIPT_PATH"
}
EOF

echo "上下文即将压缩（触发方式：$TRIGGER）。转录已保存，压缩后会提醒检查未记录的发现。"

# 检查是否需要 distill-insights
DISTILL_CHECK=$(bash /root/gaojian/working/seia/.claude/hooks/check-distill-needed.sh 2>/dev/null)
if [ -n "$DISTILL_CHECK" ]; then
    echo ""
    echo "$DISTILL_CHECK"
    echo "⚠ 压缩前建议先完成方法论提炼，否则上下文中的发现细节可能丢失。"
fi
