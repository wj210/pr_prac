from mc_rl.returns import discounted_returns


def test_discounted_returns_reward_to_go() -> None:
    assert discounted_returns([1.0, 2.0, 3.0], gamma=0.5) == [2.75, 3.5, 3.0]


def test_discounted_returns_rejects_invalid_gamma() -> None:
    try:
        discounted_returns([1.0], gamma=1.1)
    except ValueError as exc:
        assert "gamma" in str(exc)
    else:
        raise AssertionError("expected ValueError")
