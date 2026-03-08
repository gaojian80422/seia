# Mutation Rules

## Four Primitives
1. Widen: add neurons to a layer
2. Narrow: remove low-activity neurons
3. Deepen/Reduce: add or remove layers
4. Add/Remove Connection: create or prune skip connections

## Constraints
- Prediction interface width is IMMUTABLE (physical constant)
- Encoder side and decoder side mutate INDEPENDENTLY
- In multi-child structures, each child mutates independently

## Trigger & Validation
- Trigger: prediction error stagnation
- Validate: compare FM before and after mutation
  - FM improved → keep mutation
  - FM worsened → revert mutation
- Revert is for undecided structures, NOT for killing independent offspring

## Initial Clone + Variation
- Child inherits ~90-95% of parent weights
- 5-10% random perturbation injected
- W_child = W_parent × (1 - μ) + N(0, σ²) × μ, where μ ≈ 0.1
