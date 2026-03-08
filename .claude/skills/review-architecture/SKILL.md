---
name: review-architecture
description: Review code against SEIA design spec and principles. Use when checking if implementation aligns with architecture or after major changes.
allowed-tools: Read, Grep, Glob
context: fork
agent: Explore
---

# Review Architecture Alignment

1. Read `docs/spec_v3.1.md` and `docs/principles_v3.1.md`
2. Scan all files in `src/` for mechanism implementations
3. For each mechanism, verify:
   - Matches spec chapter (cross-reference §numbers)
   - No violations of principles (especially: no backprop, no forced ternary, prediction interface immutable)
   - FM calculation consistent across all uses
   - Naming follows coding-style rules
4. Check for spec items that are NOT yet implemented
5. Produce a summary: aligned / misaligned / missing items
