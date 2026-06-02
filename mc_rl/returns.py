from __future__ import annotations

from array import array
from collections.abc import Sequence

from mc_rl.env_types import RolloutBatch, Trajectory


def discounted_returns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Compute reward-to-go returns for a complete episode."""

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    returns = [0.0 for _ in rewards]
    running = 0.0
    for index in range(len(rewards) - 1, -1, -1):
        running = float(rewards[index]) + gamma * running
        returns[index] = running
    return returns


def trajectory_returns(trajectory: Trajectory, gamma: float) -> list[float]:
    return discounted_returns(trajectory.rewards, gamma)


def batch_discounted_returns(batch: RolloutBatch, gamma: float) -> list[list[float]]:
    """Compute reward-to-go returns for a time-major rollout batch."""

    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")
    if batch.num_steps == 0:
        return []

    returns = [array("f", [0.0] * batch.num_envs) for _ in range(batch.num_steps)]
    running = [0.0 for _ in range(batch.num_envs)]

    for step_index in range(batch.num_steps - 1, -1, -1):
        for env_id in range(batch.num_envs):
            if batch.terminated[step_index][env_id]:
                running[env_id] = float(batch.rewards[step_index][env_id])
            else:
                running[env_id] = float(batch.rewards[step_index][env_id]) + gamma * running[env_id]
            returns[step_index][env_id] = running[env_id]

    return [list(row) for row in returns]
