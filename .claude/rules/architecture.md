# Architecture Rules

## Seed Structure
- Seed is a single MLP node with prediction interface (encoder → bottleneck → decoder)
- Prediction interface width is a constant (simulated physical bandwidth), NEVER mutated
- Ternary structures (conservative + radical + arbiter) may emerge but are NOT forced

## Bifurcation
- Vertical (same Tile, deepen): triggered by prediction error plateau
- Horizontal (adjacent Tile, expand view): triggered by prediction interface entropy spike
- Default output is a SINGLE child node, not a ternary unit
- Spawn cost paid from parent's FM balance

## Connectivity
- Vertical: prediction (top-down) + prediction error (bottom-up), with scaling coefficient s (init ~0.01)
- Horizontal: bidirectional prediction error exchange through prediction interface bandwidth
- Physical connections are PERMANENT. Only data semantics change, never topology.

## Freezing
- Bottom-up layer-by-layer freezing within a Tile
- Freeze condition: prediction error below threshold for sustained period
- Snapshot prediction pattern as feature identity code on freeze
- In-place challenge mechanism: FM-triggered, time-shared on same hardware

## Family
- Family = all vertical nodes within one Tile (direct lineage)
- Horizontal children are founders of new families on adjacent Tiles
- Family size limited by Tile physical capacity
