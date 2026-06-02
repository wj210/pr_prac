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


class VectorEnv(Protocol):
    """Protocol for a small Gymnasium-style vectorized environment."""

    num_envs: int

    def reset(self, seed: int | None = None) -> list[Observation]:
        """Reset all environments and return one observation per environment."""

    def step(
        self, actions: Sequence[Action]
    ) -> tuple[list[Observation], list[float], list[bool], list[bool], list[Info]]:
        """Step all environments once."""
