# 代码风格

## 结构
- 一个机制一个文件（如 `particle.py`、`kernel.py`、`energy.py`）
- 单文件不超过 300 行，超出则拆分
- `src/` 核心代码，`tests/` 测试，`experiments/` 实验脚本

## 命名（必须与 spec 术语一致）
- 类名：PascalCase
- 函数名：snake_case

## 文档
- Docstring 引用 spec 章节
- 所有公开函数必须有类型注解
- 注释解释"为什么"，代码解释"是什么"

## 设备管理
- 模型和实验代码默认使用 CUDA：`device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')`
- 模型 `.to(device)`，数据 `.to(device)`
- `register_buffer` 的 tensor 自动跟随设备
- 单元测试可用 CPU，实验脚本必须用 GPU

## 实验日志
- 所有实验脚本（experiments/）必须同时输出到 stdout 和日志文件（`devlog/log/<实验名>.log`）
- 使用 logging 或 tee 方式确保即使进程被杀也有部分输出
- 标准模式：脚本开头设置 `tee_logger`，所有 print 同时写文件
- JSON 数据文件保存到 `devlog/log/<实验名>.json`
- 图表保存到 `devlog/log/<实验名>.png`

## 依赖
- PyTorch 是核心框架
- 不使用自定义 CUDA kernel
- 可考虑安装使用外部第三方工具使代码简化（如 PyTorch Geometric）
