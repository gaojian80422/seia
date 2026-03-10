#!/bin/bash
# SessionStart(compact) hook: 压缩后注入提醒，检查是否有未记录的发现
# 输出到 stdout 的内容会被注入到新的上下文中

STATE_FILE="/root/gaojian/working/seia/.claude/last_compact_state.json"
PROGRESS="/root/gaojian/working/seia/PROGRESS.md"

cat << 'REMINDER'
[上下文刚被压缩] 请在继续工作前执行以下检查：
1. 读 PROGRESS.md 恢复项目状态
2. 回忆压缩前是否有重要发现尚未记录到 devlog/
3. 如有未记录的发现，先运行 /checkpoint 保存，再继续工作
REMINDER

# 如果有上次压缩的状态信息，一并输出
if [ -f "$STATE_FILE" ]; then
    TIMESTAMP=$(python3 -c "import json; print(json.load(open('$STATE_FILE')).get('timestamp','未知'))" 2>/dev/null)
    TRIGGER=$(python3 -c "import json; print(json.load(open('$STATE_FILE')).get('trigger','未知'))" 2>/dev/null)
    TRANSCRIPT=$(python3 -c "import json; print(json.load(open('$STATE_FILE')).get('transcript_path',''))" 2>/dev/null)
    echo ""
    echo "上次压缩时间: $TIMESTAMP (触发: $TRIGGER)"
    if [ -n "$TRANSCRIPT" ] && [ -f "$TRANSCRIPT" ]; then
        echo "完整转录可在此查看: $TRANSCRIPT"
    fi
fi

# 检查是否需要 distill-insights
DISTILL_CHECK=$(bash /root/gaojian/working/seia/.claude/hooks/check-distill-needed.sh 2>/dev/null)
if [ -n "$DISTILL_CHECK" ]; then
    echo ""
    echo "$DISTILL_CHECK"
fi
