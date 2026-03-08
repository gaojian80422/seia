---
name: run-experiment
description: Run a SEIA experiment and collect FM curves. Use when testing a data step (1D shift, Rule 110, etc.) or validating a mechanism.
allowed-tools: Read, Bash, Write
---

# Run Experiment

1. Identify which data step and mechanisms are being tested
2. Check that all prerequisite mechanisms are implemented and tested
3. Run the experiment script from `experiments/`
4. Collect and display:
   - FM curve (per node and aggregate)
   - Prediction error over time
   - Node count and topology changes
   - Any bifurcation, freeze, or challenge events
5. Compare against success criteria from `.claude/rules/testing.md`
6. Report: PASS/FAIL with specific metrics
