from __future__ import annotations

from collections.abc import Sequence

from mc_rl.env_types import Trajectory


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def mean_return(trajectories: Sequence[Trajectory]) -> float:
    return mean([trajectory.total_return for trajectory in trajectories])


def mean_episode_length(trajectories: Sequence[Trajectory]) -> float:
    return mean([float(trajectory.length) for trajectory in trajectories])


def success_rate(trajectories: Sequence[Trajectory]) -> float:
    if not trajectories:
        return 0.0
    successes = 0
    for trajectory in trajectories:
        successes += int(any(step.info.get("success", False) for step in trajectory.steps))
    return successes / len(trajectories)
