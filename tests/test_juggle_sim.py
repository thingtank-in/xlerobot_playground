"""Stage 4 sim baseline: both arms keep their ball bouncing, the head keeps both balls in frame."""

import numpy as np
import pytest
from xlerobot_rl.robot.xlerobot_scene import ARMS, SceneConfig
from xlerobot_rl.sim.camera import Pinhole

from xlerobot_playground.sim.juggle import JuggleConfig, JuggleGains, JuggleSim


def run(seconds=10.0, restitution=0.85, delay=0):
    cfg = JuggleConfig(scene=SceneConfig(light_model=True, restitution=restitution), seconds=seconds, state_delay_ticks=delay)
    sim = JuggleSim(cfg)
    return sim, sim.run()


def test_both_arms_juggle_for_ten_seconds():
    _sim, s = run()
    assert s["seconds"] == pytest.approx(10.0)
    for a in ARMS:
        assert s[a]["lost_at"] is None
        assert s[a]["bounces"] >= 25, s
        assert 0.05 < s[a]["apex_mean"] < 0.12
        assert s[a]["max_offset"] < 0.08
    assert s["head_sees_both"] > 0.99


def test_juggles_with_a_softer_paddle_and_sensing_delay():
    _, s = run(seconds=8.0, restitution=0.75, delay=2)
    for a in ARMS:
        assert s[a]["lost_at"] is None and s[a]["bounces"] >= 20, s


def test_wrist_cameras_see_the_ball_above_the_blade():
    """The ball stays in each wrist image, on its right (the blade is edge-on in the middle).

    At impact the ball is closest to the camera and at the right edge, sometimes just past it for a tick or two;
    in flight it sits in the 0.1..0.8 band.
    """
    sim, _ = run(seconds=1.0)
    in_view = {a: 0 for a in ARMS}
    in_band = {a: 0 for a in ARMS}
    n = 60
    for _ in range(n):
        sim.tick()
        for a in ARMS:
            cam = Pinhole.from_model(sim.model, f"{a}_wrist")
            u, v, depth = cam.project(sim.data, sim.ball_state(a)[0])
            if depth > 0 and abs(u) < 1 and abs(v) < 1:
                in_view[a] += 1
            if depth > 0 and 0.1 < u < 0.8 and abs(v) < 1:
                in_band[a] += 1
    for a in ARMS:
        assert in_view[a] >= 0.95 * n, in_view
        assert in_band[a] > 0.8 * n, in_band


def test_mirror_gain_matches_the_restitution():
    sim, _ = run(seconds=0.0)
    j = sim.jugglers["left"]
    assert j.kappa0 == pytest.approx((1 - 0.85) / (1 + 0.85))
    assert j._dz_dflex != 0 and np.linalg.cond(j._dn) < 50


def test_gains_are_the_documented_defaults():
    g = JuggleGains()
    assert (g.apex_target, g.lead_time, g.kappa_integral, g.lateral_gain) == (0.08, 0.08, 1.0, 0.8)
