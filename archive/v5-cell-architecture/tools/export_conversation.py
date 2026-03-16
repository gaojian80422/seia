#!/usr/bin/env python3
"""将 Claude Code .jsonl 转录转为结构化 Markdown。

用法:
    python3 tools/export_conversation.py <session_id_or_jsonl_path> [-o output.md]
        [--include-thinking] [--include-system] [--max-result-lines 50]

默认在 ~/.claude/projects/-root-gaojian-working-seia/ 下查找 session。
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


# 默认搜索路径
DEFAULT_PROJECT_DIR = Path.home() / ".claude" / "projects" / "-root-gaojian-working-seia"

# 截断限制
DEFAULT_MAX_RESULT_LINES = 50
DEFAULT_MAX_CODE_LINES = 20


def find_jsonl(session_id_or_path: str) -> Path:
    """根据 session ID 或路径找到 .jsonl 文件。"""
    p = Path(session_id_or_path)
    if p.exists() and p.suffix == ".jsonl":
        return p

    # 在默认项目目录下查找
    candidate = DEFAULT_PROJECT_DIR / f"{session_id_or_path}.jsonl"
    if candidate.exists():
        return candidate

    # 递归搜索
    for f in DEFAULT_PROJECT_DIR.rglob(f"*{session_id_or_path}*.jsonl"):
        return f

    raise FileNotFoundError(
        f"找不到会话文件: {session_id_or_path}\n"
        f"搜索路径: {DEFAULT_PROJECT_DIR}"
    )


def parse_timestamp(ts_str: str) -> datetime:
    """解析 ISO 时间戳。"""
    # 处理 Z 后缀和毫秒
    ts_str = ts_str.replace("Z", "+00:00")
    return datetime.fromisoformat(ts_str)


def format_time(ts_str: str) -> str:
    """格式化时间戳为可读格式 (本地时间)。"""
    dt = parse_timestamp(ts_str)
    # 转为 UTC+8
    from datetime import timedelta
    dt_local = dt + timedelta(hours=8)
    return dt_local.strftime("%H:%M")


def format_datetime(ts_str: str) -> str:
    """格式化为完整日期时间。"""
    dt = parse_timestamp(ts_str)
    from datetime import timedelta
    dt_local = dt + timedelta(hours=8)
    return dt_local.strftime("%Y-%m-%d %H:%M")


def truncate_lines(text: str, max_lines: int) -> str:
    """截断文本到指定行数。"""
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    truncated = "\n".join(lines[:max_lines])
    remaining = len(lines) - max_lines
    return f"{truncated}\n\n... ({remaining} 行已省略)"


def summarize_tool_input(name: str, inp: dict, max_code_lines: int) -> str:
    """生成工具调用的摘要描述。"""
    if name == "Read":
        path = inp.get("file_path", "?")
        parts = [path]
        if "offset" in inp:
            parts.append(f"offset={inp['offset']}")
        if "limit" in inp:
            parts.append(f"limit={inp['limit']}")
        return f"Read: {', '.join(parts)}"

    elif name == "Write":
        path = inp.get("file_path", "?")
        content = inp.get("content", "")
        lines = content.split("\n")
        preview = truncate_lines(content, max_code_lines)
        return f"Write: {path} ({len(lines)} 行)\n\n```\n{preview}\n```"

    elif name == "Edit":
        path = inp.get("file_path", "?")
        old = inp.get("old_string", "")
        new = inp.get("new_string", "")
        old_preview = truncate_lines(old, max_code_lines)
        new_preview = truncate_lines(new, max_code_lines)
        return f"Edit: {path}\n\n```diff\n- {old_preview}\n+ {new_preview}\n```"

    elif name == "Bash":
        desc = inp.get("description", "")
        cmd = inp.get("command", "")
        if desc:
            return f"Bash: {desc}\n\n```bash\n{cmd}\n```"
        return f"Bash\n\n```bash\n{cmd}\n```"

    elif name == "Glob":
        pattern = inp.get("pattern", "?")
        path = inp.get("path", "")
        if path:
            return f"Glob: {pattern} in {path}"
        return f"Glob: {pattern}"

    elif name == "Grep":
        pattern = inp.get("pattern", "?")
        path = inp.get("path", "")
        if path:
            return f"Grep: `{pattern}` in {path}"
        return f"Grep: `{pattern}`"

    elif name == "Agent":
        desc = inp.get("description", "?")
        prompt = inp.get("prompt", "")
        prompt_preview = truncate_lines(prompt, 5)
        return f"Agent: {desc}\n\n{prompt_preview}"

    elif name == "Skill":
        skill = inp.get("skill", "?")
        args = inp.get("args", "")
        if args:
            return f"Skill: /{skill} {args}"
        return f"Skill: /{skill}"

    else:
        # 通用处理
        summary = json.dumps(inp, ensure_ascii=False, indent=2)
        return f"{name}\n\n```json\n{truncate_lines(summary, max_code_lines)}\n```"


def extract_tool_result_text(content) -> str:
    """从 tool_result 的 content 中提取文本。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    texts.append(item.get("text", ""))
                elif item.get("type") == "tool_reference":
                    texts.append(f"[工具引用: {item.get('tool_name', '?')}]")
        return "\n".join(texts)
    return str(content)


def build_tool_use_map(records: list) -> dict:
    """构建 tool_use_id → tool name 的映射。"""
    mapping = {}
    for rec in records:
        if rec.get("type") == "assistant":
            for c in rec.get("message", {}).get("content", []):
                if isinstance(c, dict) and c.get("type") == "tool_use":
                    mapping[c.get("id")] = c.get("name", "?")
    return mapping


def convert_to_markdown(
    records: list,
    include_thinking: bool = False,
    include_system: bool = False,
    max_result_lines: int = DEFAULT_MAX_RESULT_LINES,
    max_code_lines: int = DEFAULT_MAX_CODE_LINES,
) -> str:
    """将记录列表转为 Markdown。"""

    # 过滤掉 progress 和 file-history-snapshot
    filtered = [r for r in records if r.get("type") not in ("progress", "file-history-snapshot")]

    if not filtered:
        return "# 空会话\n"

    # 获取会话信息
    session_id = None
    first_ts = None
    last_ts = None
    for r in filtered:
        if "sessionId" in r:
            session_id = r["sessionId"]
        ts = r.get("timestamp")
        if ts:
            if first_ts is None:
                first_ts = ts
            last_ts = ts

    # 构建 tool_use_id → tool name 映射
    tool_map = build_tool_use_map(records)

    # 头部
    lines = ["# Claude Code 对话记录"]
    if session_id:
        lines.append(f"会话: {session_id}")
    if first_ts and last_ts:
        lines.append(f"时间: {format_datetime(first_ts)} ~ {format_datetime(last_ts)}")
    lines.append("")
    lines.append("---")
    lines.append("")

    for rec in filtered:
        rec_type = rec.get("type")
        ts = rec.get("timestamp", "")
        time_str = format_time(ts) if ts else ""
        message = rec.get("message", {})
        content = message.get("content", [])

        if rec_type == "system":
            if not include_system:
                continue
            # 系统消息：折叠显示
            subtype = rec.get("subtype", "system")
            lines.append(f"<details><summary>系统: {subtype} ({time_str})</summary>")
            lines.append("")
            lines.append(f"```json\n{json.dumps(rec, ensure_ascii=False, indent=2)[:500]}\n```")
            lines.append("")
            lines.append("</details>")
            lines.append("")
            continue

        if rec_type == "user":
            # 用户消息可以是字符串或列表
            if isinstance(content, str):
                # 纯文本用户消息
                lines.append(f"## 用户 ({time_str})")
                lines.append("")
                lines.append(content)
                lines.append("")
                continue

            if isinstance(content, list):
                for c in content:
                    if not isinstance(c, dict):
                        continue
                    c_type = c.get("type")

                    if c_type == "text":
                        text = c.get("text", "")
                        # 跳过中断消息和空文本
                        if not text.strip() or text.strip() == "[Request interrupted by user for tool use]":
                            continue
                        lines.append(f"## 用户 ({time_str})")
                        lines.append("")
                        lines.append(text)
                        lines.append("")

                    elif c_type == "tool_result":
                        tool_use_id = c.get("tool_use_id", "")
                        tool_name = tool_map.get(tool_use_id, "?")
                        is_error = c.get("is_error", False)
                        result_text = extract_tool_result_text(c.get("content", ""))

                        if not result_text.strip():
                            # 空结果，简短显示
                            lines.append(f"<details><summary>📋 结果: {tool_name} (无输出)</summary>")
                            lines.append("")
                            lines.append("（空）")
                            lines.append("")
                            lines.append("</details>")
                            lines.append("")
                            continue

                        # 截断长输出
                        result_preview = truncate_lines(result_text, max_result_lines)

                        error_marker = " ❌" if is_error else ""
                        lines.append(f"<details><summary>📋 结果: {tool_name}{error_marker}</summary>")
                        lines.append("")
                        lines.append("```")
                        lines.append(result_preview)
                        lines.append("```")
                        lines.append("")
                        lines.append("</details>")
                        lines.append("")

        elif rec_type == "assistant":
            if isinstance(content, list):
                # 先收集本消息中所有 text 块
                text_blocks = []
                tool_blocks = []
                thinking_blocks = []

                for c in content:
                    if not isinstance(c, dict):
                        continue
                    c_type = c.get("type")

                    if c_type == "text":
                        text = c.get("text", "").strip()
                        if text:
                            text_blocks.append(text)

                    elif c_type == "tool_use":
                        tool_blocks.append(c)

                    elif c_type == "thinking":
                        if include_thinking:
                            thinking_text = c.get("thinking", "").strip()
                            if thinking_text:
                                thinking_blocks.append(thinking_text)

                # 输出 thinking（如果启用）
                for t in thinking_blocks:
                    lines.append(f"<details><summary>💭 思考过程 ({time_str})</summary>")
                    lines.append("")
                    lines.append(truncate_lines(t, max_result_lines))
                    lines.append("")
                    lines.append("</details>")
                    lines.append("")

                # 输出文本
                if text_blocks:
                    lines.append(f"## Claude ({time_str})")
                    lines.append("")
                    for tb in text_blocks:
                        lines.append(tb)
                        lines.append("")

                # 输出工具调用
                for tc in tool_blocks:
                    tool_name = tc.get("name", "?")
                    tool_input = tc.get("input", {})
                    summary = summarize_tool_input(tool_name, tool_input, max_code_lines)
                    emoji = "🔧"
                    # 第一行作为折叠标题
                    summary_lines = summary.split("\n", 1)
                    title = summary_lines[0]
                    body = summary_lines[1] if len(summary_lines) > 1 else ""

                    lines.append(f"<details><summary>{emoji} {title}</summary>")
                    lines.append("")
                    if body.strip():
                        lines.append(body)
                        lines.append("")
                    lines.append("</details>")
                    lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="将 Claude Code .jsonl 转录转为结构化 Markdown"
    )
    parser.add_argument(
        "session",
        help="Session ID 或 .jsonl 文件路径",
    )
    parser.add_argument(
        "-o", "--output",
        help="输出文件路径（默认输出到 stdout）",
    )
    parser.add_argument(
        "--include-thinking",
        action="store_true",
        help="包含 thinking 过程（默认跳过）",
    )
    parser.add_argument(
        "--include-system",
        action="store_true",
        help="包含系统消息（默认跳过）",
    )
    parser.add_argument(
        "--max-result-lines",
        type=int,
        default=DEFAULT_MAX_RESULT_LINES,
        help=f"工具结果最大行数（默认 {DEFAULT_MAX_RESULT_LINES}）",
    )
    parser.add_argument(
        "--max-code-lines",
        type=int,
        default=DEFAULT_MAX_CODE_LINES,
        help=f"代码输入最大行数（默认 {DEFAULT_MAX_CODE_LINES}）",
    )

    args = parser.parse_args()

    try:
        jsonl_path = find_jsonl(args.session)
    except FileNotFoundError as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    # 读取所有记录
    records = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    # 转换
    md = convert_to_markdown(
        records,
        include_thinking=args.include_thinking,
        include_system=args.include_system,
        max_result_lines=args.max_result_lines,
        max_code_lines=args.max_code_lines,
    )

    if args.output:
        output_path = Path(args.output)
        output_path.write_text(md, encoding="utf-8")
        print(f"已导出到: {output_path}", file=sys.stderr)
    else:
        print(md)


if __name__ == "__main__":
    main()
