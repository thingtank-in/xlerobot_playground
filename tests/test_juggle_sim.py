"""Stage 4 sim baseline: both arms keep their ball bouncing, the head keeps both balls in frame."""

import numpy as np
import pytest
from xlerobot_rl.robot.xlerobot_scene import ARMS, SceneConfig
from xlerobot_rl.sim.camera import Pinhole

from xlerobot_playground.sim.juggle import CameraModel, JuggleConfig, JuggleGains, JuggleSim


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


def _rendering_available() -> bool:
    import os

    import mujoco

    os.environ.setdefault("MUJOCO_GL", "egl")
    try:
        sim, _ = run(seconds=0.0)
        mujoco.Renderer(sim.model, 36, 64).close()
    except Exception:  # noqa: BLE001 - any GL failure means no camera test on this machine
        return False
    return True


def test_tracker_from_the_synthetic_head_camera():
    """Step 2 on CI: the latency-replay tracker scored against the truth over a full 10 s run, from noisy, late,
    dropped head-camera pixels (shadow mode: the controller juggles from the true state, so the run is the same as
    the first test's whatever the tracker does). Stage 2 sim numbers: tracking under 1 cm, landing under 2 cm."""
    cfg = JuggleConfig(scene=SceneConfig(light_model=True), seconds=10.0, seed=0, ball_source="synthetic", shadow=True)
    sim = JuggleSim(cfg)
    s = sim.run()
    assert sim.tracked and 18 <= s["fps"] <= 30 and 0.07 <= s["latency"] <= 0.16
    for a in ARMS:
        assert s[a]["lost_at"] is None and s[a]["bounces"] >= 25, s[a]
        assert s[a]["track_err_median"] < 0.01, s[a]
        assert s[a]["landing_err_median"] < 0.01, s[a]
        assert s[a]["landing_err_p95"] < 0.04, s[a]
        assert s[a]["landing_time_err_median"] < 0.04, s[a]
        assert s[a]["detection_rate"] > 0.85, s[a]
        assert s[a]["relocks"] <= 5, s[a]


def test_tracker_fed_controller_keeps_juggling_for_a_while():
    """The mirror law on the tracker's estimate: it bounces, though at 100 ms latency it may lose the ball later."""
    cfg = JuggleConfig(scene=SceneConfig(light_model=True), seconds=4.0, seed=2, ball_source="synthetic",
                       camera=CameraModel(latency=(0.10, 0.10), fps=(25, 25)))
    s = JuggleSim(cfg).run()
    for a in ARMS:
        assert s[a]["bounces"] >= 10 and s[a]["track_err_median"] < 0.01, s[a]


def test_tracker_without_the_wrist_ray_still_lands_the_ball():
    """The head camera alone (apparent radius plus the column prior) is enough for the landing prediction."""
    cfg = JuggleConfig(scene=SceneConfig(light_model=True), seconds=6.0, seed=1, ball_source="synthetic", shadow=True,
                       camera=CameraModel(wrist=False, latency=(0.10, 0.10), fps=(25, 25)))
    s = JuggleSim(cfg).run()
    for a in ARMS:
        assert s[a]["landing_err_median"] < 0.025, s[a]  # about 1.5 cm; under 1 cm with the wrist ray


@pytest.mark.skipif(not _rendering_available(), reason="needs a GL backend (EGL) to render the head camera")
def test_tracker_from_rendered_head_frames():
    """The detector on frames rendered from the head camera, the same tracker behind it."""
    cfg = JuggleConfig(scene=SceneConfig(light_model=False), seconds=3.0, seed=0, ball_source="camera", shadow=True)
    s = JuggleSim(cfg).run()
    for a in ARMS:
        assert s[a]["detection_rate"] > 0.4, s[a]
        assert s[a]["track_err_median"] < 0.02, s[a]
