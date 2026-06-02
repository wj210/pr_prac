from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from mc_rl.env_types import RolloutBatch, Trajectory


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


@dataclass(frozen=True)
class RolloutMetrics:
    mean_return: float
    mean_episode_length: float
    success_rate: float
    episodes: int


def rollout_metrics(batch: RolloutBatch) -> RolloutMetrics:
    """Summarize completed episodes observed inside a rollout batch."""

    if batch.num_steps == 0 or batch.num_envs == 0:
        return RolloutMetrics(0.0, 0.0, 0.0, 0)

    running_returns = [0.0 for _ in range(batch.num_envs)]
    running_lengths = [0 for _ in range(batch.num_envs)]
    completed_returns: list[float] = []
    completed_lengths: list[float] = []
    successes = 0

    for step_index in range(batch.num_steps):
        for env_id in range(batch.num_envs):
            running_returns[env_id] += batch.rewards[step_index][env_id]
            running_lengths[env_id] += 1
            successes += int(batch.infos[step_index][env_id].get("success", False))

            done = batch.terminated[step_index][env_id] or batch.truncated[step_index][env_id]
            if done:
                completed_returns.append(running_returns[env_id])
                completed_lengths.append(float(running_lengths[env_id]))
                running_returns[env_id] = 0.0
                running_lengths[env_id] = 0

    if not completed_returns:
        completed_returns = list(running_returns)
        completed_lengths = [float(length) for length in running_lengths]

    return RolloutMetrics(
        mean_return=mean(completed_returns),
        mean_episode_length=mean(completed_lengths),
        success_rate=successes / max(1, batch.num_envs),
        episodes=len(completed_returns),
    )
