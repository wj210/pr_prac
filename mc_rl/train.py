from __future__ import annotations

from collections.abc import Sequence


def reinforce_loss(logprobs: Sequence[float], returns: Sequence[float]) -> float:
    """Compute the scalar REINFORCE objective for logged probabilities."""

    if len(logprobs) != len(returns):
        raise ValueError("logprobs and returns must have the same length")
    if not logprobs:
        return 0.0
    weighted_terms = [logprob * value for logprob, value in zip(logprobs, returns)]
    return -sum(weighted_terms) / len(weighted_terms)
