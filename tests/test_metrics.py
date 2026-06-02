from mc_rl.env_types import RolloutStep, Trajectory
from mc_rl.env_types import RolloutBatch
from mc_rl.metrics import mean_episode_length, mean_return, rollout_metrics, success_rate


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


def test_rollout_metrics_for_completed_episode() -> None:
    batch = RolloutBatch(
        observations=[[0.0, 0.0], [1.0, 0.0]],
        actions=[[1, 0], [1, 0]],
        logprobs=[[-0.5, -0.5], [-0.4, -0.5]],
        rewards=[[0.0, 0.0], [1.0, 0.0]],
        terminated=[[False, False], [True, False]],
        truncated=[[False, False], [False, False]],
        infos=[[{}, {}], [{"success": True}, {}]],
        final_observations=[0.0, 0.0],
    )

    metrics = rollout_metrics(batch)

    assert metrics.episodes == 1
    assert metrics.mean_return == 1.0
    assert metrics.mean_episode_length == 2.0
    assert metrics.success_rate == 0.5
