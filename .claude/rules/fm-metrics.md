# FM (Functional Merit) Metrics Rules

## Core Formula
FM_i = ΔPredictionAccuracy_i / E_i (Joules)

## Energy Proxy (Phase 1 - PyTorch Simulation)
E_i ≈ w_c × (param_count × activation_count) + w_b × data_transferred + w_l × depth

- w_c, w_b, w_l: weighting coefficients for compute, bandwidth, latency
- In Phase 1 (single node, no Tiles), bandwidth and latency terms are zero
- FM degenerates to pure compute efficiency: ΔAccuracy / (params × activations)

## Contribution Attribution
- Decay-based backtracking: parent gets γ × child's contribution, grandparent gets γ² × ...
- Initial γ = 0.3, γ itself is trainable
- Note: γ here is the CONTRIBUTION decay coefficient, not the energy weight

## FM Incompleteness
- FM is primary but not sole metric
- Nodes that don't directly predict but optimize system behavior (arbiters, routers) get INDIRECT FM credit
- Originality tracking: ratio of novel operators contributed to operator library

## FM Uses
- Spawn eligibility (FM balance > C_spawn)
- Hibernation/pruning trigger (FM persistently negative)
- Challenge trigger (frozen node's prediction error rising)
- Patent valuation, routing priority, resource allocation
