# 代码风格

## 结构
- 一个机制一个文件（如 `node.py`、`bifurcation.py`、`freezing.py`、`fm.py`）
- 单文件不超过 300 行，超出则拆分
- `src/` 核心代码，`tests/` 测试，`experiments/` 实验脚本

## 命名（必须与 spec 术语一致）
- `prediction_error`（非 `loss` / `error`）
- `fm_value`（非 `score` / `merit`）
- `spawn_cost`（非 `split_cost`）
- `prediction_interface`（非 `bottleneck`，bottleneck 是 v1 术语）
- `observation_frame`（非 `input_data`）
- `feature_identity_code`（非 `embedding`）
- 类名：PascalCase（`SEIANode`、`FMTracker`、`BifurcationTrigger`）
- 函数名：snake_case（`calculate_fm`、`try_spawn`、`freeze_node`）

## 文档
- Docstring 引用 spec 章节（如 "详见 spec §4.1.1 触发逻辑"）
- 所有公开函数必须有类型注解
- 注释解释"为什么"，代码解释"是什么"

## 依赖
- 最小化外部依赖，PyTorch 是唯一必需框架
- Phase 1 不使用自定义 CUDA kernel
- 优先使用标准库而非第三方工具
