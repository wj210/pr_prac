from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import random

from mc_rl.env_types import RolloutBatch
from mc_rl.metrics import rollout_metrics
from mc_rl.returns import batch_discounted_returns


def reinforce_loss(logprobs: Sequence[float], returns: Sequence[float]) -> float:
    """Compute the scalar REINFORCE objective for logged probabilities."""

    if len(logprobs) != len(returns):
        raise ValueError("logprobs and returns must have the same length")
    if not logprobs:
        return 0.0
    weighted_terms = [logprob * value for logprob, value in zip(logprobs, returns)]
    return -sum(weighted_terms) / len(weighted_terms)


@dataclass
class ScalarBernoulliPolicy:
    """A tiny trainable two-action policy."""

    logit: float = 0.0
    observation_scale: float = 0.05
    seed: int | None = None

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    def probability_one(self, observation: float) -> float:
        scaled_logit = self.logit + self.observation_scale * float(observation)
        return 1.0 / (1.0 + math.exp(-scaled_logit))

    def act(self, observation: float) -> tuple[int, float]:
        probability = self.probability_one(observation)
        action = 1 if self._rng.random() < probability else 0
        action_probability = probability if action else 1.0 - probability
        return action, math.log(max(action_probability, 1e-12))

    def apply_reinforce_update(
        self,
        observations: list[list[float]],
        actions: list[list[int]],
        advantages: list[list[float]],
        learning_rate: float,
    ) -> None:
        for obs_row, action_row, advantage_row in zip(observations, actions, advantages):
            for observation, action, advantage in zip(obs_row, action_row, advantage_row):
                gradient = (float(action) - self.probability_one(observation)) * advantage
                self.logit += learning_rate * gradient


def train_reinforce_step(
    policy: ScalarBernoulliPolicy,
    batch: RolloutBatch,
    gamma: float,
    learning_rate: float,
    normalize_returns: bool = True,
) -> dict[str, float]:
    """Apply one simple REINFORCE-style policy update."""

    returns = batch_discounted_returns(batch, gamma=gamma)
    flat_returns = [value for row in returns for value in row]
    advantages = _normalize(flat_returns) if normalize_returns else flat_returns
    advantage_rows = _unflatten(advantages, batch.num_steps, batch.num_envs)

    loss = reinforce_loss(batch.flat_logprobs(), advantages)
    policy.apply_reinforce_update(
        batch.observations,
        batch.actions,
        advantage_rows,
        learning_rate=learning_rate,
    )

    metrics = rollout_metrics(batch)
    return {
        "loss": loss,
        "mean_return": metrics.mean_return,
        "mean_episode_length": metrics.mean_episode_length,
        "success_rate": metrics.success_rate,
    }


def _normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    average = sum(values) / len(values)
    variance = sum((value - average) ** 2 for value in values) / len(values)
    scale = math.sqrt(variance)
    if scale == 0.0:
        return list(values)
    return [(value - average) / scale for value in values]


def _unflatten(values: list[float], rows: int, columns: int) -> list[list[float]]:
    return [values[index : index + columns] for index in range(0, rows * columns, columns)]
