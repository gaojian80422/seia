# Predictive Coding Rules

## Core Principle
Each node predicts its input signal and passes only the prediction error.
Learning is purely local — no global loss backpropagation.

## Signal Flow
- Top-down: node sends prediction of what it expects to receive
- Bottom-up: receiver sends back prediction error (actual - predicted)
- Each node updates its parameters to minimize its own prediction error

## Key Implementation Notes
- Prediction error serves THREE roles simultaneously:
  1. Learning signal (drives parameter updates)
  2. Growth signal (plateau triggers bifurcation)
  3. Routing signal (magnitude determines activation depth/breadth)
- Communication is adaptive: accurate predictions → small errors → low bandwidth usage
- Frozen nodes still PRODUCE predictions; they just don't UPDATE parameters

## Open Item (TODO)
- Specific parameter update rule not yet defined (see docs/TODO.md #1)
- Options: gradient descent on local error, Hebbian-like rule, variational free energy minimization
- Must be resolved before writing first training loop
