"""The RL juggle env (Stage 4): shapes, the residual hook, the mirroring between arms, episode bookkeeping."""

import numpy as np
from xlerobot_rl.export import PolicyContract

from xlerobot_playground.onnx_policy_contract import juggle_contract
from xlerobot_playground.tasks import TASKS
from xlerobot_playground.tasks.juggle_env import ACT_DIM, OBS_DIM, JuggleEnv, JuggleEnvConfig, make_env


def test_observation_and_contract_agree():
    env = make_env()
    obs = env.reset(0)
    assert obs.shape == (2, OBS_DIM) and np.all(np.isfinite(obs))
    meta = env.meta()
    assert juggle_contract().observation_size() == OBS_DIM == meta["obs_dim"]
    assert PolicyContract.from_toml(meta["contract"]).outputs == ["paddle_dz", "paddle_tilt_x", "paddle_tilt_y"]
    assert len(meta["action_scale"]) == ACT_DIM
    assert TASKS["XLeRobot-Juggle"] == "xlerobot_playground.tasks.juggle_env:make_env"


def _run(cfg: JuggleEnvConfig, action, ticks: int, seed: int = 3):
    env = JuggleEnv(cfg)
    env.reset(seed)
    blade = []
    for _ in range(ticks):
        env.step(np.tile(action, (2, 1)))
        blade.append(env.sim.data.site("left_blade_center").xpos[2])
    return env, np.array(blade)


def test_zero_action_is_the_baseline():
    cfg = {"seconds": 3.0, "ball_source": "state"}
    a, _ = _run(JuggleEnvConfig(**cfg, residual=True), np.zeros(3), 60)
    b, _ = _run(JuggleEnvConfig(**cfg, residual=False), np.ones(3), 60)  # residual off: the action is ignored
    for arm in a.arms:
        assert a.sim.stats[arm].bounces == b.sim.stats[arm].bounces > 0
        np.testing.assert_allclose(a.sim.ball_state(arm)[0], b.sim.ball_state(arm)[0], atol=1e-9)


def test_the_residual_raises_the_paddle():
    cfg = JuggleEnvConfig(seconds=3.0, ball_source="state", randomize=False)
    _, zero = _run(cfg, np.zeros(3), 3)  # before the first bounce, while both runs see the same ball
    _, up = _run(cfg, np.array([1.0, 0.0, 0.0]), 3)
    assert up[-1] - zero[-1] > 0.015  # most of the 2 cm after 100 ms of servo travel


def test_both_arms_look_alike_through_the_mirror():
    env = JuggleEnv(JuggleEnvConfig(ball_source="state", randomize=False, start_offset=0.0, drop_height=(0.05, 0.05)))
    obs = env.reset(0)
    for _ in range(5):
        obs, *_ = env.step(np.zeros((2, 3)))
    np.testing.assert_allclose(obs[0], obs[1], atol=5e-3)


def test_a_lost_ball_ends_the_episode_with_stats_for_both_arms():
    env = JuggleEnv(JuggleEnvConfig(ball_source="state", randomize=False))
    env.reset(1)
    tilt = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])  # left: full tilt, the ball rolls off
    for _ in range(300):
        _, rew, term, trunc, info = env.step(tilt)
        if term.any() or trunc.any():
            break
    assert term[0] and not trunc[0] and rew[0] < -1
    eps = info["episodes"]
    assert [e["arm"] for e in eps] == ["left", "right"] and eps[0]["lost"] and not eps[1]["lost"]
    assert {"bounces", "return", "length", "restitution", "latency", "fps"} <= set(eps[0])


def test_the_committed_policy_beats_the_baseline():
    """`experiments/pingpong/policies/juggle.onnx` through onnxruntime, on two held-out randomised episodes (10 s,
    synthetic camera through the tracker). The full comparison is `pingpong-juggle-eval` (scoreboard numbers)."""
    from pathlib import Path

    from xlerobot_playground.tasks.juggle_eval import evaluate

    policy = Path(__file__).parents[1] / "experiments/pingpong/policies/juggle.onnx"
    rl = evaluate(str(policy), episodes=2, seconds=10.0, seed=10022)
    base = evaluate(None, episodes=2, seconds=10.0, seed=10022)
    total = sum(r["bounces"] for r in rl["rows"])
    assert total >= 80, rl["rows"]  # four arm-episodes, about 37 bounces each when nothing is lost
    assert total > sum(r["bounces"] for r in base["rows"]) + 20


def test_curriculum_level_zero_is_the_easy_episode_and_one_the_full_task():
    env = make_env()
    env.set_level(0.0)
    for seed in range(3):
        env.reset(seed)
        p = env.episode_params
        assert p["restitution"] == 0.85 and p["command_delay"] == 0 and p["level"] == 0.0
        assert p["fps"] == 30.0 and p["latency"] == 0.07
    env.set_level(1.0)
    full = make_env()
    for seed in range(3):
        env.reset(seed)
        full.reset(seed)
        assert env.episode_params == full.episode_params  # level 1 draws what the env always drew
