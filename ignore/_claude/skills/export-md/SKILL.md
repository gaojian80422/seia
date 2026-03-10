# export-md

导出当前或指定会话为结构化 Markdown。

## 用法

用户可以通过 `/export-md` 或 `/export-md <session_id>` 调用。

## 执行步骤

1. 确定要导出的会话：
   - 如果用户提供了 session ID，使用该 ID
   - 如果没有提供，使用当前会话的 session ID（从 conversation transcript 路径中获取）
   - 当前项目的转录目录: `~/.claude/projects/-root-gaojian-working-seia/`

2. 运行导出脚本：
```bash
python3 tools/export_conversation.py <session_id> -o exports/<session_id_short>.md
```

3. 可选参数（用户可在 `/export-md` 后追加）：
   - `--include-thinking` — 包含思考过程
   - `--include-system` — 包含系统消息
   - `--max-result-lines N` — 设置工具结果最大行数

4. 创建 `exports/` 目录（如果不存在）：
```bash
mkdir -p exports
```

5. 告知用户导出文件的路径和大小。

## 注意
- exports/ 目录已加入 .gitignore，不会被提交
- 导出文件包含可能敏感的对话内容，注意不要意外分享
