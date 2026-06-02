# Add Monte Carlo Rollout Training Pipeline

## Summary

This PR adds a fixed-horizon Monte Carlo rollout path for vectorized
environments and a small REINFORCE-style training step for the toy policy.

## Motivation

The baseline repo had single-trajectory helpers, but it did not model the shape
of a realistic vectorized RL training loop. This change introduces the minimal
batch structures and helper functions needed to collect rollout chunks, compute
reward-to-go targets, update a policy, and report rollout-level metrics.

## Implementation Notes

- Adds `RolloutBatch`, a time-major container for observations, actions,
  log probabilities, rewards, termination flags, truncation flags, and infos.
- Adds `collect_rollouts` for collecting `T` steps from all environments.
- Adds `batch_discounted_returns` for reward-to-go values over rollout chunks.
- Adds `ScalarBernoulliPolicy` and `train_reinforce_step` for a simple policy
  gradient update.
- Adds `rollout_metrics` for mean return, episode length, success rate, and
  completed-episode count.

## Test Plan

- `python -m pytest`
- Added coverage for batch discounted returns.
- Added coverage for rollout metrics on a simple vectorized batch.

## Known Limitations

- The policy and environment are intentionally small and are meant for review
  practice rather than benchmark training.
- The trainer is a compact reference implementation and does not include value
  baselines, entropy bonuses, checkpointing, or device placement.
- Rollout collection assumes the environment follows the small protocol in this
  repository.
