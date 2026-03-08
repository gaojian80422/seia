# SEIA - Self-Evolving Intelligence Architecture (自演化智能架构)

## 语言要求
- 交互语言用中文
- 除代码外其他用中文，文档，代码注释等

## 文档
- 在必要的时候生成文档保存在项目目录

## 主动提示
- 在必要时候提示架构，设计，文档，代码，工作流，claude code相关agent, skills, rules等是否要更新和重构

## Project Overview
A self-evolving neural architecture that grows from a minimal seed, learns via predictive coding (local prediction errors, no backpropagation), freezes mature parameters, and continuously evolves without resetting. The system is designed for eventual software-hardware co-evolution on reconfigurable chips.

## Current Phase
Phase 1: Pure algorithm verification in PyTorch. Starting with 1D shift sequence data.

## Tech Stack
- Python 3.10+, PyTorch

## Key Design Documents
- `docs/principles.md` — General Principles Manual (WHY)
- `docs/spec.md` — Technical Design Specification (WHAT & HOW)
- `docs/TODO.md` — Open issues and items to resolve during implementation
- `docs/conversation_history.md` — Full design discussion history

Read the relevant doc sections BEFORE implementing any mechanism. The spec has 20 chapters covering seed structure, bifurcation, connectivity, FM metrics, routing, and more.

## Critical Constraints
1. **Predictive coding only** — No backpropagation. Each node minimizes its own local prediction error.
2. **Single node seed** — Start with one MLP node with prediction interface. Ternary structures may emerge, not forced.
3. **Prediction interface width = physical bandwidth** — This is a hardware constant, never mutated.
4. **FM denominator = energy in Joules** — In simulation, use three-proxy (compute × activations + data transferred + depth).
5. **Never reset to zero** — Parameters evolve continuously from first training. Freezing is not deletion.
6. **Observation frame = input** — No separate "output layer". Output is the predicted next frame.

## Coding Style
- Small, focused modules. One mechanism per file.
- Every mechanism must be independently testable.
- Use descriptive variable names matching spec terminology (e.g., `prediction_error`, `fm_value`, `spawn_cost`).
- Log FM curves and prediction errors for every experiment.

## 开发环境
- cd /root/gaojian/seia_env/ && source enable  设置GPU开发环境
- 回到seia工程目录