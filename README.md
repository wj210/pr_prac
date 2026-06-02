# Monte Carlo RL Review Drill

This repository is a small Python project for practicing GitHub pull request
review. The code models a minimal Monte Carlo reinforcement-learning workflow
around a vectorized environment interface.

The baseline on `main` contains simple, correct building blocks:

- rollout dataclasses for steps and completed trajectories
- a small vectorized counting environment used for examples and tests
- discounted-return helpers
- episode-level metric helpers

The feature branch adds a PR-sized Monte Carlo rollout and training pipeline.
Review that branch as if it were a real contribution to a small RL library.

## Setup

```bash
python -m pip install -e ".[dev]"
```

## Test

```bash
python -m pytest
```

## Package Layout

```text
mc_rl/
  env_types.py   # environment protocols and rollout dataclasses
  rollout.py     # toy vector environment and rollout collection
  returns.py     # discounted return helpers
  train.py       # small policy and training utilities
  metrics.py     # episode metrics
tests/
  test_returns.py
  test_metrics.py
```
