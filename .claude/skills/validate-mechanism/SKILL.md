---
name: validate-mechanism
description: Validate that a specific SEIA mechanism works correctly. Use when implementing or debugging predictive coding, bifurcation, freezing, FM, routing, or challenge.
allowed-tools: Read, Bash, Write, Grep
---

# Validate Mechanism

1. Read the relevant spec section (referenced in docstrings or ask user)
2. Read the implementation in `src/`
3. Check alignment between spec and code:
   - Are all spec requirements implemented?
   - Are there any deviations from spec?
   - Are edge cases handled?
4. Run the relevant unit tests from `tests/`
5. If tests pass, run a minimal integration test
6. Report: implementation matches spec / deviations found / tests pass/fail
