# Coding Style

## Structure
- One mechanism per file (e.g., `node.py`, `bifurcation.py`, `freezing.py`, `fm.py`)
- Keep files under 300 lines. Split if larger.
- Use `src/` for core code, `tests/` for tests, `experiments/` for experiment scripts

## Naming
- Match spec terminology exactly:
  - `prediction_error` not `loss` or `error`
  - `fm_value` not `score` or `merit`
  - `spawn_cost` not `split_cost`
  - `prediction_interface` not `bottleneck` (bottleneck is v1 terminology)
  - `observation_frame` not `input_data`
  - `feature_identity_code` not `embedding`
- Classes: PascalCase (`SEIANode`, `FMTracker`, `BifurcationTrigger`)
- Functions: snake_case (`calculate_fm`, `try_spawn`, `freeze_node`)

## Documentation
- Docstrings reference spec chapter/section (e.g., "See spec §4.1.1 for trigger logic")
- Type hints required on all public functions
- Comments explain WHY, code explains WHAT

## Dependencies
- Minimize external dependencies. PyTorch is the only required framework.
- No custom CUDA kernels in Phase 1
- Standard library preferred over third-party for utilities
