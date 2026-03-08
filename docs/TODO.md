# SEIA Open Issues & TODO

Items discovered during design review. Must be resolved during implementation.

## Priority 1: Blocking (must resolve before first code)

### #1 Predictive Coding Update Rule (spec §2.1)
**Problem**: Spec says "local prediction error drives learning" but doesn't specify the actual parameter update formula.
**Options**:
- (a) Local gradient descent: `Δw = -lr × ∂(prediction_error²)/∂w` computed locally per node
- (b) Hebbian-like: `Δw ∝ pre × error` without explicit gradients
- (c) Variational free energy minimization (Meta-PCN style)
**Decision needed**: Pick one for Phase 1, can evolve later per learning mechanism openness principle.
**Reference**: Meta-PCN paper, Rao & Ballard 1999, Friston Free Energy

### #2 Prediction Direction Convention (spec §5.1)
**Problem**: "Top-down = mother→child" in our spec, but in standard PC literature "top-down = higher→lower layer". Our mother is at bottom, child on top. Direction labels are inverted vs literature.
**Action**: Define our convention explicitly and consistently. Suggest: use "parent→child" and "child→parent" instead of "top-down/bottom-up" to avoid confusion.

## Priority 2: Needed for Phase 1 experiments

### #3 Horizontal Connection Math (spec §5.2)
**Problem**: Three-step process described in prose but no formulas. What exactly does each neighbor predict about the other?
**Action**: Define mathematically before implementing Rule 110 step (when horizontal bifurcation is first needed).

### #4 Time Window for FM Calculation
**Problem**: FM is computed over "a time window" but window size not defined.
**Action**: Start with N=100 steps, make it configurable, observe sensitivity.

### #5 Bifurcation Trigger Thresholds (spec §4.1)
**Problem**: α (error plateau threshold) and β (entropy spike threshold) and N (patience steps) not defined.
**Action**: Start with α=1e-4, β=2.0 (bits), N=50. Tune empirically.

### #6 Challenge Victory Threshold (spec §8.3)
**Problem**: "Prediction error persistently lower" — how much lower, for how long?
**Action**: Start with 10% lower for 50 consecutive steps. Tune empirically.

### #7 Spawn Cost C_spawn Value (spec §4.4)
**Problem**: No initial value defined.
**Action**: Set to FM equivalent of 100 training steps of compute. Tune empirically.

## Priority 3: Needed for Phase 2+

### #8 Public Fund Tax Rate (spec §11.2)
**Action**: Start with 5% of each patent transaction. Tune based on diversity metrics.

### #9 Phase 1 FM Degeneracy (spec §9.3)
**Problem**: In Phase 1 (single node), bandwidth and latency terms are zero. FM = pure compute efficiency.
**Action**: Document this explicitly. Bandwidth/latency terms activate when virtual Tiles are introduced in Phase 2.

### #10 Backup/Persistence Strategy (spec §16)
**Problem**: "Never reset to zero" requires state persistence, but no backup strategy defined.
**Action**: For Phase 1, save full state dict at every freeze/bifurcation event. Design distributed backup for Phase 2+.

### #11 Mutation-to-Independence Boundary (spec §7.5)
**Problem**: When does a mutating structure become an "independent offspring" that can't be reverted?
**Action**: Proposal: a node becomes independent when it first achieves FM > 0 (self-sustaining). Before that, mutation revert is allowed.

### #12 Variable Name Mapping
Ensure all code uses spec-consistent naming. Key mappings:
- `prediction_interface` (not `bottleneck`)
- `observation_frame` (not `input`)
- `prediction_error` (not `loss`)
- `feature_identity_code` (not `embedding`)
- `fm_value` (not `score`)
- `spawn_cost` (not `split_cost`)
- Scaling coefficient: `s` (not `α`, to avoid conflict with trigger threshold)
- Contribution decay: `γ` (gamma)
- Energy weights: `w_c, w_b, w_l`
