from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

Observation = float
Action = int
Info = dict[str, Any]


@dataclass(frozen=True)
class RolloutStep:
    """One transition collected from an environment."""

    observation: Observation
    action: Action
    logprob: float
    reward: float
    terminated: bool
    truncated: bool
    info: Info = field(default_factory=dict)

    @property
    def done(self) -> bool:
        return self.terminated or self.truncated


@dataclass(frozen=True)
class Trajectory:
    """A completed episode trajectory."""

    steps: list[RolloutStep]
    initial_observation: Observation | None = None

    @property
    def rewards(self) -> list[float]:
        return [step.reward for step in self.steps]

    @property
    def total_return(self) -> float:
        return sum(self.rewards)

    @property
    def length(self) -> int:
        return len(self.steps)

    @property
    def done(self) -> bool:
        return bool(self.steps) and self.steps[-1].done


@dataclass(frozen=True)
class RolloutBatch:
    """A fixed-length, time-major rollout chunk from a vectorized environment."""

    observations: list[list[Observation]]
    actions: list[list[Action]]
    logprobs: list[list[float]]
    rewards: list[list[float]]
    terminated: list[list[bool]]
    truncated: list[list[bool]]
    infos: list[list[Info]]
    final_observations: list[Observation]

    def __post_init__(self) -> None:
        expected_steps = len(self.observations)
        expected_envs = len(self.final_observations)
        matrices = [
            ("observations", self.observations),
            ("actions", self.actions),
            ("logprobs", self.logprobs),
            ("rewards", self.rewards),
            ("terminated", self.terminated),
            ("truncated", self.truncated),
            ("infos", self.infos),
        ]
        for name, matrix in matrices:
            if len(matrix) != expected_steps:
                raise ValueError(f"{name} must have {expected_steps} rows")
            for row in matrix:
                if len(row) != expected_envs:
                    raise ValueError(f"{name} rows must have {expected_envs} entries")

    @property
    def num_steps(self) -> int:
        return len(self.rewards)

    @property
    def num_envs(self) -> int:
        return len(self.final_observations)

    def flat_logprobs(self) -> list[float]:
        return [value for row in self.logprobs for value in row]


class VectorEnv(Protocol):
    """Protocol for a small Gymnasium-style vectorized environment."""

    num_envs: int

    def reset(self, seed: int | None = None) -> list[Observation]:
        """Reset all environments and return one observation per environment."""

    def step(
        self, actions: Sequence[Action]
    ) -> tuple[list[Observation], list[float], list[bool], list[bool], list[Info]]:
        """Step all environments once."""
