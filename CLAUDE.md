# SEIA - Self-Evolving Intelligence Architecture (自演化智能架构)

## Project Overview
A self-evolving neural architecture that grows from a minimal seed, learns via predictive coding (local prediction errors, no backpropagation), freezes mature parameters, and continuously evolves without resetting. The system is designed for eventual software-hardware co-evolution on reconfigurable chips.

## Current Phase
Phase 1: Pure algorithm verification in PyTorch. Starting with 1D shift sequence data.

## Tech Stack
- Python 3.10+, PyTorch
- Language: Code in English, comments bilingual (Chinese/English) OK

## Key Design Documents
- `docs/principles_v3.1.md` — General Principles Manual (WHY)
- `docs/spec_v3.1.md` — Technical Design Specification (WHAT & HOW)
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
