from mc_rl.env_types import RolloutStep, Trajectory
from mc_rl.metrics import mean_episode_length, mean_return, success_rate


def make_step(reward: float, success: bool = False) -> RolloutStep:
    return RolloutStep(
        observation=0.0,
        action=1,
        logprob=-0.5,
        reward=reward,
        terminated=success,
        truncated=False,
        info={"success": success},
    )


def test_episode_metrics() -> None:
    trajectories = [
        Trajectory([make_step(0.0), make_step(1.0, success=True)]),
        Trajectory([make_step(0.0), make_step(0.0)]),
    ]

    assert mean_return(trajectories) == 0.5
    assert mean_episode_length(trajectories) == 2.0
    assert success_rate(trajectories) == 0.5
