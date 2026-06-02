from mc_rl.env_types import RolloutBatch
from mc_rl.returns import discounted_returns
from mc_rl.returns import batch_discounted_returns


def test_discounted_returns_reward_to_go() -> None:
    assert discounted_returns([1.0, 2.0, 3.0], gamma=0.5) == [2.75, 3.5, 3.0]


def test_discounted_returns_rejects_invalid_gamma() -> None:
    try:
        discounted_returns([1.0], gamma=1.1)
    except ValueError as exc:
        assert "gamma" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_batch_discounted_returns_time_major() -> None:
    batch = RolloutBatch(
        observations=[[0.0, 0.0], [1.0, 0.0]],
        actions=[[1, 0], [1, 1]],
        logprobs=[[-0.5, -0.5], [-0.5, -0.5]],
        rewards=[[1.0, 0.0], [1.0, 2.0]],
        terminated=[[False, False], [True, False]],
        truncated=[[False, False], [False, False]],
        infos=[[{}, {}], [{"success": True}, {}]],
        final_observations=[2.0, 1.0],
    )

    assert batch_discounted_returns(batch, gamma=0.5) == [[1.5, 1.0], [1.0, 2.0]]
