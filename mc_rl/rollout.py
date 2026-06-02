from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Protocol

from mc_rl.env_types import (
    Action,
    Info,
    Observation,
    RolloutBatch,
    RolloutStep,
    Trajectory,
    VectorEnv,
)


class Policy(Protocol):
    def act(self, observation: Observation) -> tuple[Action, float]:
        """Return an action and log probability for one observation."""


@dataclass
class BernoulliPolicy:
    """Tiny stochastic policy over two actions."""

    probability_one: float = 0.5
    seed: int | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.probability_one <= 1.0:
            raise ValueError("probability_one must be in [0, 1]")
        self._rng = random.Random(self.seed)

    def act(self, observation: Observation) -> tuple[Action, float]:
        del observation
        action = 1 if self._rng.random() < self.probability_one else 0
        probability = self.probability_one if action else 1.0 - self.probability_one
        return action, math.log(max(probability, 1e-12))


@dataclass
class CountingVectorEnv:
    """A deterministic vectorized environment for smoke tests and examples."""

    num_envs: int = 1
    target: int = 3
    max_steps: int = 10

    def __post_init__(self) -> None:
        if self.num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self._positions = [0 for _ in range(self.num_envs)]
        self._steps = [0 for _ in range(self.num_envs)]

    def reset(self, seed: int | None = None) -> list[Observation]:
        del seed
        self._positions = [0 for _ in range(self.num_envs)]
        self._steps = [0 for _ in range(self.num_envs)]
        return [float(position) for position in self._positions]

    def step(
        self, actions: list[Action] | tuple[Action, ...]
    ) -> tuple[list[Observation], list[float], list[bool], list[bool], list[Info]]:
        if len(actions) != self.num_envs:
            raise ValueError(f"expected {self.num_envs} actions, got {len(actions)}")

        observations: list[Observation] = []
        rewards: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        infos: list[Info] = []

        for env_id, action in enumerate(actions):
            self._steps[env_id] += 1
            self._positions[env_id] += int(action)

            reached_target = self._positions[env_id] >= self.target
            timed_out = self._steps[env_id] >= self.max_steps and not reached_target
            reward = 1.0 if reached_target else 0.0

            observations.append(float(self._positions[env_id]))
            rewards.append(reward)
            terminated.append(reached_target)
            truncated.append(timed_out)
            infos.append({"success": reached_target, "env_id": env_id})

        return observations, rewards, terminated, truncated, infos


def collect_trajectory(
    env: VectorEnv,
    policy: Policy,
    max_steps: int,
    seed: int | None = None,
) -> Trajectory:
    """Collect one completed trajectory from a single-environment vector env."""

    if env.num_envs != 1:
        raise ValueError("collect_trajectory expects env.num_envs == 1")

    observations = env.reset(seed=seed)
    initial_observation = observations[0]
    steps: list[RolloutStep] = []

    for _ in range(max_steps):
        action, logprob = policy.act(observations[0])
        next_observations, rewards, terminated, truncated, infos = env.step([action])

        step = RolloutStep(
            observation=observations[0],
            action=action,
            logprob=logprob,
            reward=rewards[0],
            terminated=terminated[0],
            truncated=truncated[0],
            info=infos[0],
        )
        steps.append(step)

        observations = next_observations
        if step.done:
            break

    return Trajectory(steps=steps, initial_observation=initial_observation)


def collect_rollouts(
    env: VectorEnv,
    policy: Policy,
    num_steps: int,
    seed: int | None = None,
) -> RolloutBatch:
    """Collect a fixed-length rollout chunk from all environments."""

    if num_steps <= 0:
        raise ValueError("num_steps must be positive")

    observations = env.reset(seed=seed)
    obs_rows: list[list[Observation]] = []
    action_rows: list[list[Action]] = []
    logprob_rows: list[list[float]] = []
    reward_rows: list[list[float]] = []
    terminated_rows: list[list[bool]] = []
    truncated_rows: list[list[bool]] = []
    info_rows: list[list[Info]] = []

    for _ in range(num_steps):
        actions: list[Action] = []
        logprobs: list[float] = []
        for observation in observations:
            action, logprob = policy.act(observation)
            actions.append(action)
            logprobs.append(float(logprob))

        next_observations, rewards, terminated, truncated, infos = env.step(actions)

        obs_rows.append(list(observations))
        action_rows.append(actions)
        logprob_rows.append(logprobs)
        reward_rows.append([float(reward) for reward in rewards])
        terminated_rows.append(list(terminated))
        truncated_rows.append(list(truncated))
        info_rows.append([dict(info) for info in infos])

        observations = list(next_observations)
        if any(done for row in (terminated, truncated) for done in row):
            observations = env.reset()

    return RolloutBatch(
        observations=obs_rows,
        actions=action_rows,
        logprobs=logprob_rows,
        rewards=reward_rows,
        terminated=terminated_rows,
        truncated=truncated_rows,
        infos=info_rows,
        final_observations=list(observations),
    )
