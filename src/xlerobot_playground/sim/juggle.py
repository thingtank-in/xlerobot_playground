"""Both arms bouncing a white ball each, the head camera keeping both in frame: the Stage 4 sim baseline.

A mirror-law juggler per arm (Buehler, Koditschek and Kindlmann's idea): the paddle mirrors the ball's height about
its rest height with a gain kappa, so it rises as the ball falls and hits it at kappa times the ball's speed, and a
term on the apex height error closes the loop on bounce height. The blade normal tilts against the ball's
horizontal offset and velocity to keep it over the centre. The head pans and tilts toward the midpoint of the two
balls. Joint targets come from `xlerobot_rl.sim.ik.PaddleIk` and go to position servos at 30 Hz, like the robot.

Where the controller's ball state comes from (`JuggleConfig.ball_source`):

- `state`: the simulator's truth (step 1 of the plan).
- `synthetic`: the truth projected into the head camera, with pixel noise, 18-30 fps, 70-160 ms of latency, drops
  and outliers, fed through `xlerobot_rl.perception.ballistic.BallTracker`. No rendering, so it runs on CI, and it
  is the noise model RL will train against.
- `camera`: frames rendered from the head camera, `xlerobot_rl.perception.head_ball.detect` on each, then the same
  tracker. Needs a GL backend (EGL).

The head camera looks along the arms, so from it alone the ball's position along the arm (the depth) is only
weakly observable, and that is the direction the lateral law has to see. Three things fix the depth, all in the
tracker: the ball's apparent radius in the head image (a coarse range), the wrist camera's ray (its view is about
30 deg off the head's, so the two rays triangulate), and a weak prior that the ball stays near the column above
its blade centre. `CameraModel` switches each one.

    uv run pingpong-juggle-sim --seconds 20            # metrics only
    uv run pingpong-juggle-sim --seconds 20 --ball-source synthetic [--shadow]   # --shadow: score the tracker only
    MUJOCO_GL=egl uv run pingpong-juggle-sim --seconds 20 --ball-source camera
    uv run pingpong-juggle-sim --seconds 20 --video experiments/pingpong/media/juggle_sim.mp4
    uv run pingpong-juggle-sim --seconds 20 --video experiments/pingpong/media/juggle_orbit.mp4 --view orbit
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import mujoco
import numpy as np
from xlerobot_rl.perception.ballistic import BallTracker, Plane, TrackerConfig
from xlerobot_rl.perception.head_ball import DetectorConfig, assign_to_arms, detect, detect_white_ball
from xlerobot_rl.robot.xlerobot_scene import (
    ARMS,
    BALL_RADIUS,
    BLADE_HALF_THICKNESS,
    SceneConfig,
    arm_actuator_ids,
    arm_joint_qpos_adr,
    build_scene,
    reset_scene,
)
from xlerobot_rl.sim.camera import Pinhole
from xlerobot_rl.sim.ik import PaddleIk

CONTROL_HZ = 30.0
SUBSTEPS = 16
"""16 x 1/480 s = one 30 Hz tick, as in the balancer's env."""
G = 9.81


@dataclass
class JuggleGains:
    apex_target: float = 0.08
    """Bounce height to hold: ball centre above its rest position on the blade, m."""
    lead_time: float = 0.08
    """The controller acts on the ball state predicted this far ahead, to cover the servo lag, s. `JuggleSim`
    adds its own sensing delay on top."""
    kappa_integral: float = 1.0
    """Mirror gain correction per metre of apex error, accumulated at each apex (clipped to `kappa_int_range`)."""
    kappa_int_range: tuple[float, float] = (-0.05, 0.5)
    kappa_min: float = 0.0
    kappa_max: float = 0.8
    toss_lift: float = 0.04
    """A dead ball (apex under 1 cm) is tossed by raising the paddle this much over `toss_ticks`, m."""
    toss_ticks: int = 3
    lateral_gain: float = 0.8
    """Fraction of the deadbeat tilt: 1 brings the ball back over the centre in one flight, 0.5 in about two."""
    lateral_lead: float = 0.0
    """Lead time on the ball state used for the tilt, s (the vertical law uses `lead_time`)."""
    max_tilt: float = 0.3
    max_drop: float = 0.04
    """How far below rest the paddle may go, m."""
    max_rise: float = 0.05
    one_sided: bool = False
    """Mirror the ball only while it falls; while it rises, settle the paddle at the depth the mirror law wants at
    the target apex. The ball's state right after a bounce is the least certain (the paddle's exact speed at
    contact, and with a camera the frames of the new flight are still in transit), and nothing needs doing until
    the apex, so the estimate is not used while the ball rises."""


@dataclass
class ArmStats:
    bounces: int = 0
    apexes: list[float] = field(default_factory=list)
    lost_at: float | None = None
    max_offset: float = 0.0
    track_err: list[float] = field(default_factory=list)
    """|estimate - truth| of the ball position at each tick, m (camera modes)."""
    landing_err: list[float] = field(default_factory=list)
    """Predicted vs actual contact point on the blade, from the apex, m."""
    landing_time_err: list[float] = field(default_factory=list)
    frames: int = 0
    detections: int = 0
    wrist_frames: int = 0
    wrist_detections: int = 0


@dataclass
class CameraModel:
    """The head camera as the tracker sees it: frame rate, latency and detection failures, drawn per episode."""

    fps: tuple[float, float] = (18.0, 30.0)
    latency: tuple[float, float] = (0.07, 0.16)
    """Capture to delivery, s; asimov measured about 105 ms on its robot. Stage 0 measures ours."""
    jitter: float = 0.01
    drop: float = 0.05
    """Fraction of frames with no detection."""
    outlier: float = 0.02
    """Fraction of frames whose detection is a random pixel (synthetic mode)."""
    pixel_noise: float = 0.7
    sigma_floor_px: float = 1.5
    """The tracker is told at least this much pixel noise, whatever the detector's luck: it keeps the gate open to
    small model errors (the bounce) and the filter from over-trusting one frame."""
    radius_noise_px: float = 1.0
    """Noise on the ball's apparent radius (synthetic mode); 0 disables the range measurement."""
    wrist: bool = True
    """Also detect the ball in each wrist camera and give the tracker its ray."""
    prior_sigma: float = 0.3
    """The column prior: the ball is within this of the vertical line through its blade centre, m. Weak: it keeps
    the depth from wandering off when nothing else measures it, without hiding a real offset."""
    process_noise: float = 4.0


class MirrorLawJuggler:
    """One arm: ball position and velocity in, five joint targets out. Only the two wrist joints move.

    The shoulder and elbow are too slow for the job: with the face normal held level, 3 cm of vertical blade travel
    costs about 20 deg of elbow, and under the 3 N m torque cap the joints move at different rates, so the blade
    dips and tilts on the way. The wrist alone lifts the blade centre, 27 cm out, by 1 cm for every 2 deg of pitch,
    and the blade passes through level exactly when it meets the ball, which is what the mirror law needs. Pitch
    and roll offsets at impact steer the ball back over the centre.
    """

    def __init__(self, model: mujoco.MjModel, arm: str, restitution: float, gains: JuggleGains | None = None):
        self.arm = arm
        self.g = gains or JuggleGains()
        self.ik = PaddleIk(model, arm)
        self.e = restitution
        self.kappa0 = (1 - restitution) / (1 + restitution)
        self.rest_offset = BLADE_HALF_THICKNESS + BALL_RADIUS
        self.q_home: np.ndarray | None = None
        self.p0: np.ndarray | None = None
        self.kappa = self.kappa0
        self.kappa_int = 0.0
        self.last_apex: float | None = None
        self._rising = False
        self._toss = 0
        self._dz_dflex = 0.0
        self._dn = np.eye(2)

    def reset(self, q_home: np.ndarray) -> None:
        self.q_home = np.asarray(q_home, float).copy()
        self.p0, _ = self.ik.blade(self.q_home)
        self.kappa, self.kappa_int, self.last_apex, self._rising, self._toss = self.kappa0, 0.0, None, False, 0
        # Blade height and normal per radian of wrist pitch (index 3) and roll (index 4), by finite differences.
        cols = []
        for j in (3, 4):
            q = self.q_home.copy()
            q[j] += 0.01
            p, n = self.ik.blade(q)
            cols.append(((p[2] - self.p0[2]) / 0.01, (n[:2]) / 0.01))
        self._dz_dflex = cols[0][0]
        self._dn = np.array([cols[0][1], cols[1][1]]).T  # d(n_xy) / d(flex, roll)

    def _on_apex(self, apex: float) -> None:
        """Mirror gain for the next hit: the deadbeat value for this apex plus an integral on the apex error."""
        g = self.g
        self.last_apex = apex
        self.kappa_int = float(np.clip(self.kappa_int + g.kappa_integral * (g.apex_target - apex), *g.kappa_int_range))
        ff = (np.sqrt(g.apex_target / max(apex, 1e-3)) - self.e) / (1 + self.e)
        self.kappa = float(np.clip(ff + self.kappa_int, g.kappa_min, g.kappa_max))

    def step(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> np.ndarray:
        """Ball state in, five joint targets out."""
        return self.joints(*self.command(ball_pos, ball_vel))

    def command(self, ball_pos: np.ndarray, ball_vel: np.ndarray) -> tuple[float, np.ndarray]:
        """The paddle command in task space: height change of the blade centre from home, m, and the tilt of its
        normal (world x, y components). Call once per tick: it tracks the apexes."""
        g = self.g
        z_rest = self.p0[2] + self.rest_offset
        h_now, vz_now = ball_pos[2] - z_rest, ball_vel[2]
        if self._rising and vz_now <= 0:
            self._on_apex(h_now)
        self._rising = vz_now > 0
        # Height: act on the state a little ahead, to cover the servo lag.
        t = g.lead_time
        h = ball_pos[2] + ball_vel[2] * t - 0.5 * G * t * t - z_rest
        dead = self.last_apex is not None and self.last_apex < 0.01 and abs(vz_now) < 0.3 and h_now < 0.01
        if dead and self._toss == 0:
            self._toss = g.toss_ticks
        if self._toss:
            dz = g.toss_lift
            self._toss -= 1
        elif g.one_sided and vz_now > 0 and not dead:
            dz = -self.kappa * g.apex_target  # where the mirror law will want the paddle at the apex
        else:
            dz = -self.kappa * h
        dz = float(np.clip(dz, -g.max_drop, g.max_rise))
        # Tilt: a bounce at incoming speed u with the normal tilted by theta adds (1 + e) u theta of horizontal
        # velocity; aim for -offset / flight time, scaled by `lateral_gain`.
        tl = g.lateral_lead
        pos_l = ball_pos + ball_vel * tl + 0.5 * np.array([0, 0, -G]) * tl * tl
        apex = max(self.last_apex if self.last_apex is not None else g.apex_target, 0.04)
        u = np.sqrt(2 * G * apex)
        flight = 2 * np.sqrt(2 * apex / G)
        off = pos_l[:2] - self.p0[:2]
        tilt = g.lateral_gain * (-off / flight - ball_vel[:2]) / ((1 + self.e) * u)
        return dz, self.clip_tilt(tilt)

    def clip_tilt(self, tilt: np.ndarray) -> np.ndarray:
        tilt = np.asarray(tilt, float)
        mag = np.linalg.norm(tilt)
        return tilt * (self.g.max_tilt / mag) if mag > self.g.max_tilt else tilt

    def joints(self, dz: float, tilt: np.ndarray) -> np.ndarray:
        """Joint targets for a paddle command: only the wrist moves (the linear map measured at home)."""
        d_flex_roll = np.linalg.solve(self._dn, tilt)
        q = self.q_home.copy()
        q[3] += dz / self._dz_dflex + d_flex_roll[0]
        q[4] += d_flex_roll[1]
        return np.clip(q, self.ik.lo, self.ik.hi)


class HeadAim:
    """Pan and tilt goals that point the head camera at a point, with a dead zone and a rate limit."""

    def __init__(self, model: mujoco.MjModel, dead_zone_deg: float = 2.0, max_rate_dps: float = 90.0):
        self.m = model
        self.pan_act = model.actuator("head_pan").id
        self.tilt_act = model.actuator("head_tilt").id
        self.pan_q = model.joint("head_pan").qposadr[0]
        self.tilt_q = model.joint("head_tilt").qposadr[0]
        self.tilt_body = model.body("head_tilt").id
        self.cam = model.camera("head").id
        self.dead = np.deg2rad(dead_zone_deg)
        self.max_step = np.deg2rad(max_rate_dps) / CONTROL_HZ
        self.goal = np.zeros(2)

    def reset(self, data: mujoco.MjData) -> None:
        self.goal = np.array([data.qpos[self.pan_q], data.qpos[self.tilt_q]])

    def step(self, data: mujoco.MjData, point: np.ndarray) -> np.ndarray:
        # Bearing from the tilt axis in the pan body's frame: pan about z, tilt about y (positive looks down).
        pivot = data.xpos[self.tilt_body]
        d = np.asarray(point, float) - pivot
        pan = float(np.arctan2(d[1], d[0]))
        tilt = float(np.arctan2(-d[2], np.hypot(d[0], d[1])))
        want = np.array([pan, tilt])
        err = want - self.goal
        err = np.where(np.abs(err) < self.dead, 0.0, err)
        self.goal = self.goal + np.clip(err, -self.max_step, self.max_step)
        self.goal[0] = np.clip(self.goal[0], *self.m.actuator_ctrlrange[self.pan_act])
        self.goal[1] = np.clip(self.goal[1], *self.m.actuator_ctrlrange[self.tilt_act])
        data.ctrl[self.pan_act] = self.goal[0]
        data.ctrl[self.tilt_act] = self.goal[1]
        return self.goal


@dataclass
class JuggleConfig:
    scene: SceneConfig = field(default_factory=SceneConfig)
    gains: JuggleGains = field(default_factory=JuggleGains)
    seconds: float = 20.0
    state_delay_ticks: int = 0
    """Ticks of delay on the ball state the controller sees (latency rehearsal before the camera pipeline)."""
    seed: int = 0
    ball_source: str = "state"
    """`state`, `synthetic` or `camera` (see the module docstring)."""
    camera: CameraModel = field(default_factory=CameraModel)
    shadow: bool = False
    """Run the camera pipeline but control from the true state: scores the tracker over a whole run whatever the
    controller does with its estimate."""
    command_delay_ticks: int = 0
    """Ticks between the joint targets and the servos (the bus write), on top of the sensing latency."""


class JuggleSim:
    def __init__(self, cfg: JuggleConfig | None = None):
        self.cfg = cfg or JuggleConfig()
        self.model = build_scene(self.cfg.scene).compile()
        self.data = mujoco.MjData(self.model)
        self.rng = np.random.default_rng(self.cfg.seed)
        self.arms = tuple(a for a in ARMS if a in self.cfg.scene.balls)
        gains = JuggleGains(**{**self.cfg.gains.__dict__, "lead_time": self.cfg.gains.lead_time + self.cfg.state_delay_ticks / CONTROL_HZ})
        self.jugglers = {a: MirrorLawJuggler(self.model, a, self.cfg.scene.restitution, gains) for a in self.arms}
        self.head = HeadAim(self.model)
        self.head_cam = Pinhole.from_model(self.model, "head")
        self.wrist_cams = {a: Pinhole.from_model(self.model, f"{a}_wrist") for a in ARMS}
        self.blade_geom = {a: self.model.geom(f"{a}_paddle_blade").id for a in ARMS}
        self.ball_geom = {a: self.model.geom(f"ball_{a}").id for a in self.arms}
        self.ball_joint = {a: self.model.joint(f"ball_{a}") for a in self.arms}
        self.stats = {a: ArmStats() for a in self.arms}
        self.in_view_ticks = 0
        self.ticks = 0
        self._delay: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
        self._contact = {a: False for a in self.arms}
        self._rising = {a: False for a in self.arms}
        if self.cfg.ball_source not in ("state", "synthetic", "camera"):
            raise ValueError(f"ball_source must be state, synthetic or camera, not {self.cfg.ball_source!r}")
        if self.cfg.ball_source == "camera" and self.cfg.scene.light_model:
            raise ValueError("the camera source needs the full visuals: SceneConfig(light_model=False)")
        self.tracked = self.cfg.ball_source != "state"
        # MuJoCo applies no air drag to the ball unless the scene sets a fluid density, so the tracker uses none.
        # The blade's spring holds the ball for pi / sqrt(k) during a bounce.
        tracker_cfg = TrackerConfig(drag=0.0, restitution=self.cfg.scene.restitution,
                                    accel_noise=self.cfg.camera.process_noise,
                                    contact_time=float(np.pi / np.sqrt(self.cfg.scene.contact_stiffness)),
                                    max_step=self.model.opt.timestep)
        self.trackers = {a: BallTracker(tracker_cfg) for a in self.arms} if self.tracked else {}
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self._pending: list[dict] = []
        self._next_capture = 0.0
        self._fps = 30.0
        self._latency = 0.0
        self._landing: dict[str, tuple[float, np.ndarray] | None] = {a: None for a in self.arms}
        self.nominal: dict[str, tuple[float, np.ndarray]] = {}
        """The mirror law's paddle command this tick (from `sense`)."""
        self.residual: dict[str, np.ndarray] = {a: np.zeros(3) for a in self.arms}
        """Added to the mirror law's command (height m, tilt x, tilt y): the RL policy's action. Zero by default."""
        self._cmd: dict[str, list[np.ndarray]] = {}
        self.reset()

    @property
    def time(self) -> float:
        return self.data.time

    def reset(self) -> None:
        reset_scene(self.model, self.data, self.cfg.scene, self.rng)
        for a, j in self.jugglers.items():
            j.reset(self.data.qpos[arm_joint_qpos_adr(self.model, a)])
            self._delay[a] = [self.ball_state(a)] * (self.cfg.state_delay_ticks + 1)
            self._cmd[a] = [j.q_home.copy()] * self.cfg.command_delay_ticks
            self.residual[a] = np.zeros(3)
            self._rising[a] = False
            self._contact[a] = False
        self.head.reset(self.data)
        self.stats = {a: ArmStats() for a in self.arms}
        self.in_view_ticks = 0
        self.ticks = 0
        cam = self.cfg.camera
        self._fps = float(self.rng.uniform(*cam.fps))
        self._latency = float(self.rng.uniform(*cam.latency))
        self._next_capture = self.data.time
        self._pending = []
        self._landing = {a: None for a in self.arms}
        for a, tr in self.trackers.items():
            tr.set_plane(self._plane(a))
            pos, _ = self.ball_state(a)
            tr.reset(self.data.time, pos, pos_sigma=0.02)

    # The camera pipeline --------------------------------------------------------------------------------------

    def _plane(self, arm: str) -> Plane:
        site = self.model.site(f"{arm}_blade_center").id
        vel = np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, site, vel, 0)
        return Plane(self.data.site_xpos[site].copy(), self.data.site_xmat[site].reshape(3, 3)[:, 2].copy(), vel[3:].copy())

    def _blade_depths(self) -> dict[str, tuple[float, float, float]]:
        return {a: self.head_cam.pixel(self.data, self.data.site(f"{a}_blade_center").xpos) for a in self.arms}

    def _render(self, camera: str, cam: Pinhole) -> np.ndarray:
        key = (cam.width, cam.height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, cam.height, cam.width)
        r = self._renderers[key]
        r.update_scene(self.data, camera=camera)
        return r.render()

    def _synthetic_pixel(self, cam: Pinhole, point: np.ndarray) -> tuple[float, float, float] | None:
        """Where a camera would detect `point`: pixel noise, drops and outliers; None when not detected."""
        cm = self.cfg.camera
        px, py, depth = cam.pixel(self.data, point)
        w, h = cam.width, cam.height
        if depth <= 0.03 or not (0 <= px < w and 0 <= py < h) or self.rng.uniform() < cm.drop:
            return None
        if self.rng.uniform() < cm.outlier:
            return float(self.rng.uniform(0, w)), float(self.rng.uniform(0, h)), float(self.rng.uniform(0.1, 0.6))
        r_px = cam.radius_px(depth, BALL_RADIUS) + float(self.rng.normal(0, cm.radius_noise_px))
        return (px + float(self.rng.normal(0, cm.pixel_noise)), py + float(self.rng.normal(0, cm.pixel_noise)),
                cam.focal_px * BALL_RADIUS / max(r_px, 1.0))

    def _capture(self) -> None:
        """One frame from the head camera (and each wrist camera): rays per arm, delivered after the latency."""
        cm = self.cfg.camera
        now = self.data.time
        deliver = now + self._latency + float(self.rng.uniform(-cm.jitter, cm.jitter))
        blades = self._blade_depths()
        found: dict[str, tuple[float, float, float] | None] = {}  # px, py, depth from the apparent radius
        wrist: dict[str, tuple[float, float, float] | None] = {}
        if self.cfg.ball_source == "synthetic":
            for a in self.arms:
                found[a] = self._synthetic_pixel(self.head_cam, self.ball_state(a)[0])
                wrist[a] = self._synthetic_pixel(self.wrist_cams[a], self.ball_state(a)[0]) if cm.wrist else None
        else:
            img = self._render("head", self.head_cam)
            depth = float(np.mean([b[2] for b in blades.values()]))
            r_px = self.head_cam.radius_px(depth, BALL_RADIUS)
            up_px = int(self.head_cam.focal_px * (3 * self.cfg.gains.apex_target + 0.05) / depth)
            det_cfg = DetectorConfig(region_up_px=up_px)
            paddles = detect(img, r_px, det_cfg)
            arms = assign_to_arms(paddles, {a: (b[0], b[1]) for a, b in blades.items()})
            for a in self.arms:
                p = arms.get(a)
                b = p.ball if p is not None else None
                found[a] = (b.px, b.py, self.head_cam.focal_px * BALL_RADIUS / b.radius_px) if b is not None else None
                wrist[a] = None
                if cm.wrist:
                    wc = self.wrist_cams[a]
                    est = self.trackers[a].estimate(now)[0]
                    epx, epy, edepth = wc.pixel(self.data, est)
                    if edepth > 0.03:
                        wimg = self._render(f"{a}_wrist", wc)
                        d = detect_white_ball(wimg, wc.radius_px(edepth, BALL_RADIUS), predicted=(epx, epy))
                        if d is not None:
                            wrist[a] = (d.px, d.py, wc.focal_px * BALL_RADIUS / d.radius_px)
        for a in self.arms:
            st = self.stats[a]
            st.frames += 1
            if found[a] is not None:
                st.detections += 1
                px, py, depth = found[a]
                origin, direction = self.head_cam.ray(self.data, px, py)
                sigma = max(cm.pixel_noise, cm.sigma_floor_px) * blades[a][2] / self.head_cam.focal_px
                m = {"deliver": deliver, "stamp": now, "arm": a, "origin": origin, "dir": direction, "sigma": sigma}
                if cm.radius_noise_px > 0:
                    r_px = self.head_cam.radius_px(depth, BALL_RADIUS)
                    m["depth"] = self.head_cam.range_along_ray(px, py, depth)
                    m["depth_sigma"] = max(2.0, cm.radius_noise_px) * depth / r_px  # d(depth)/d(r_px) * sigma_r
                self._pending.append(m)
            if cm.wrist:
                st.wrist_frames += 1
                if wrist[a] is not None:
                    st.wrist_detections += 1
                    wc = self.wrist_cams[a]
                    px, py, depth = wrist[a]
                    origin, direction = wc.ray(self.data, px, py)
                    sigma = max(cm.pixel_noise, cm.sigma_floor_px) * depth / wc.focal_px
                    self._pending.append({"deliver": deliver, "stamp": now, "arm": a, "origin": origin,
                                          "dir": direction, "sigma": sigma})
        self._next_capture += 1.0 / self._fps

    def _deliver(self) -> None:
        now = self.data.time
        due = [m for m in self._pending if m["deliver"] <= now]
        self._pending = [m for m in self._pending if m["deliver"] > now]
        for a, tr in self.trackers.items():
            mine = sorted((m for m in due if m["arm"] == a), key=lambda m: m["stamp"])
            if not mine:
                continue
            with tr.batch():  # one rewind and replay for everything that arrived this tick
                for m in mine:
                    tr.update_ray(m["stamp"], m["origin"], m["dir"], m["sigma"])
                    if "depth" in m:
                        tr.update_depth(m["stamp"], m["origin"], m["dir"], m["depth"], m["depth_sigma"])

    def estimated_state(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        """The ball state the controller works from: the tracker's in camera modes, the truth otherwise."""
        if not self.tracked or self.cfg.shadow:
            return self.ball_state(arm)
        return self.trackers[arm].estimate(self.data.time)

    def ball_state(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        j = self.ball_joint[arm]
        return self.data.xpos[self.model.body(f"ball_{arm}").id].copy(), self.data.qvel[j.dofadr[0] : j.dofadr[0] + 3].copy()

    def ball_in_contact(self, arm: str) -> bool:
        return self.contacts()[arm]

    def contacts(self) -> dict[str, bool]:
        """Which balls touch their blade now (one pass over the contact list)."""
        n = self.data.ncon
        if n == 0:
            return {a: False for a in self.arms}
        g = self.data.contact.geom[:n]
        out = {}
        for a in self.arms:
            b, p = self.ball_geom[a], self.blade_geom[a]
            out[a] = bool(np.any(((g[:, 0] == b) & (g[:, 1] == p)) | ((g[:, 0] == p) & (g[:, 1] == b))))
        return out

    def tick(self) -> None:
        """One 30 Hz control tick: `sense` then `act`."""
        self.sense()
        self.act()

    def sense(self) -> None:
        """The start of a tick: frames that arrived go into the trackers, and the mirror law computes its command
        from the estimate (`nominal`)."""
        d = self.data
        if self.tracked:
            self._deliver()
            for a, tr in self.trackers.items():
                tr.set_plane(self._plane(a), d.time)
                tr.advance(d.time)
                # The prior: the ball stays in the vertical column above the blade centre (the blade normal tilts).
                tr.update_line(d.time, tr.plane.point, np.array([0.0, 0.0, 1.0]), self.cfg.camera.prior_sigma)
                if self.stats[a].lost_at is None:
                    self.stats[a].track_err.append(float(np.linalg.norm(tr.pos - self.ball_state(a)[0])))
        for a, j in self.jugglers.items():
            self._delay[a].append(self.estimated_state(a))
            pos, vel = self._delay[a].pop(0)
            self.nominal[a] = j.command(pos, vel)

    def act(self) -> None:
        """The rest of the tick: joint targets (the mirror law's command plus `residual`), head aim, 16 physics
        steps, the next camera frame, bookkeeping."""
        m, d = self.model, self.data
        for a, j in self.jugglers.items():
            dz, tilt = self.nominal[a]
            r = self.residual[a]
            dz = float(np.clip(dz + r[0], -j.g.max_drop, j.g.max_rise))
            q = j.joints(dz, j.clip_tilt(tilt + r[1:3]))
            self._cmd[a].append(q)
            d.ctrl[arm_actuator_ids(m, a)] = self._cmd[a].pop(0)
        if self.arms:
            mid = np.mean([self.estimated_state(a)[0] for a in self.arms], axis=0)
            self.head.step(d, mid)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
            touching = self.contacts()
            for a in self.arms:
                if self.tracked:
                    # The paddle's pose at every physics step, so the tracker's bounce model knows the paddle's
                    # velocity at the instant of contact (the runtime has the bus at about 200 Hz for this).
                    self.trackers[a].set_plane(self._plane(a), d.time)
                c = touching[a]
                if c and not self._contact[a]:
                    self.stats[a].bounces += 1
                    if self.tracked and self._landing[a] is not None:
                        t_pred, p_pred = self._landing[a]
                        self.stats[a].landing_err.append(float(np.linalg.norm(p_pred[:2] - self.ball_state(a)[0][:2])))
                        self.stats[a].landing_time_err.append(abs(t_pred - d.time))
                        self._landing[a] = None
                self._contact[a] = c
        if self.tracked and self._next_capture <= d.time:
            self._capture()
        self.ticks += 1
        all_seen = True
        for a in self.arms:
            pos, vel = self.ball_state(a)
            st = self.stats[a]
            j = self.jugglers[a]
            rising = vel[2] > 0
            if self._rising[a] and not rising:
                st.apexes.append(float(pos[2] - (j.p0[2] + j.rest_offset)))
                if self.tracked:
                    c = self.trackers[a].predict_crossing(self._plane(a))
                    self._landing[a] = (c[0], c[1]) if c is not None else None
            self._rising[a] = rising
            st.max_offset = max(st.max_offset, float(np.linalg.norm(pos[:2] - j.p0[:2])))
            blade_z = d.site_xpos[self.model.site(f"{a}_blade_center").id][2]
            if st.lost_at is None and (pos[2] < blade_z - 0.03 or np.linalg.norm(pos[:2] - j.p0[:2]) > 0.08):
                st.lost_at = d.time
            if not self.head_cam.in_view(d, pos, margin=0.02):
                all_seen = False
        if all_seen:
            self.in_view_ticks += 1

    def run(self, seconds: float | None = None, on_tick=None) -> dict:
        n = round((seconds or self.cfg.seconds) * CONTROL_HZ)
        for _ in range(n):
            self.tick()
            if on_tick is not None:
                on_tick(self)
            if all(s.lost_at is not None for s in self.stats.values()):
                break
        return self.summary()

    def summary(self) -> dict:
        out = {"seconds": self.ticks / CONTROL_HZ, "head_sees_both": self.in_view_ticks / max(self.ticks, 1),
               "ball_source": self.cfg.ball_source, "fps": self._fps, "latency": self._latency}
        for a, s in self.stats.items():
            out[a] = {
                "bounces": s.bounces,
                "apex_mean": float(np.mean(s.apexes)) if s.apexes else 0.0,
                "apex_std": float(np.std(s.apexes)) if s.apexes else 0.0,
                "max_offset": s.max_offset,
                "lost_at": s.lost_at,
            }
            if self.tracked:
                te, le = np.array(s.track_err[30:] or [np.nan]), np.array(s.landing_err or [np.nan])
                out[a].update({
                    "track_err_median": float(np.nanmedian(te)),
                    "track_err_p95": float(np.nanpercentile(te, 95)),
                    "landing_err_median": float(np.nanmedian(le)),
                    "landing_err_p95": float(np.nanpercentile(le, 95)),
                    "landing_time_err_median": float(np.nanmedian(s.landing_time_err or [np.nan])),
                    "detection_rate": s.detections / max(s.frames, 1),
                    "wrist_detection_rate": s.wrist_detections / max(s.wrist_frames, 1),
                    "rejected": self.trackers[a].rejected,
                    "relocks": self.trackers[a].relocks,
                })
        return out


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--restitution", type=float, default=0.85)
    p.add_argument("--apex", type=float, default=JuggleGains.apex_target, help="bounce height to hold, m")
    p.add_argument("--head-fovy", type=float, default=55.0)
    p.add_argument("--delay", type=int, default=0, help="ticks of delay on the ball state")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--video", default=None, help="write an mp4 of the head, wrist and external views")
    p.add_argument("--view", default="mosaic", choices=("mosaic", "orbit"),
                   help="mosaic: the four cameras; orbit: one 720p camera circling the robot")
    p.add_argument("--ball-source", default="state", choices=("state", "synthetic", "camera"),
                   help="where the controller's ball state comes from (see the module docstring)")
    p.add_argument("--shadow", action="store_true", help="run the camera pipeline but control from the true state")
    a = p.parse_args(argv)
    light = a.video is None and a.ball_source != "camera"
    cfg = JuggleConfig(
        scene=SceneConfig(restitution=a.restitution, head_fovy_deg=a.head_fovy, light_model=light),
        gains=JuggleGains(apex_target=a.apex),
        seconds=a.seconds,
        state_delay_ticks=a.delay,
        seed=a.seed,
        ball_source=a.ball_source,
        shadow=a.shadow,
    )
    sim = JuggleSim(cfg)
    if a.video:
        from xlerobot_playground.sim.render import record

        summary = record(sim, a.video, a.seconds, view=a.view)
    else:
        summary = sim.run()
    src = "" if not sim.tracked else f", ball from {a.ball_source} at {summary['fps']:.0f} fps, {1000 * summary['latency']:.0f} ms late"
    print(f"{summary['seconds']:.1f} s, head sees both balls {100 * summary['head_sees_both']:.1f} % of ticks{src}")
    for arm in sim.arms:
        s = summary[arm]
        lost = f"lost at {s['lost_at']:.1f} s" if s["lost_at"] is not None else "never lost"
        print(f"  {arm}: {s['bounces']} bounces, apex {100 * s['apex_mean']:.1f} +- {100 * s['apex_std']:.1f} cm, "
              f"max offset {100 * s['max_offset']:.1f} cm, {lost}")
        if sim.tracked:
            print(f"    tracking error {100 * s['track_err_median']:.2f} cm median, {100 * s['track_err_p95']:.2f} cm p95; "
                  f"landing {100 * s['landing_err_median']:.2f} cm median, {100 * s['landing_err_p95']:.2f} cm p95, "
                  f"{1000 * s['landing_time_err_median']:.0f} ms; detections head {100 * s['detection_rate']:.0f} %, "
                  f"wrist {100 * s['wrist_detection_rate']:.0f} %")


if __name__ == "__main__":
    main()
