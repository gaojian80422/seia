# Testing Rules

## Every Mechanism Must Be Independently Testable
- Predictive coding learning: test on trivial 1D shift before anything else
- Bifurcation trigger: test with synthetic loss curves
- Freezing: test that frozen nodes stop updating but still produce predictions
- In-place challenge: test that challenger can replace frozen node
- FM calculation: test with known inputs and verify ranking correctness

## Experiment Logging
- Always log FM curves (per node and aggregate)
- Always log prediction error over time
- Always log node count, structure topology, freezing events
- Save checkpoints at every bifurcation and freeze event

## Success Criteria (Phase 1)
- Step 0 (1D shift): single node learns to predict shift within 256 steps
- Step 1 (Rule 110): system triggers horizontal bifurcation to expand view
- Step 2 (Game of Life): 2D expansion + at least one freeze + challenge cycle
- Step 3 (Heat equation): successful domain adaptation from binary to continuous

## Regression Tests
- After each new mechanism, re-run all previous step verifications
- Persistent evolution: never reset. Each step builds on previous.
