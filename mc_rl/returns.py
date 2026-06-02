from __future__ import annotations

from collections.abc import Sequence

from mc_rl.env_types import Trajectory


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
