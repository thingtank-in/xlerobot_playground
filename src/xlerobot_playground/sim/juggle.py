"""Both arms bouncing a white ball each, the head camera keeping both in frame: the Stage 4 sim baseline.

A mirror-law juggler per arm (Buehler, Koditschek and Kindlmann's idea): the paddle mirrors the ball's height about
its rest height with a gain kappa, so it rises as the ball falls and hits it at kappa times the ball's speed, and a
term on the apex height error closes the loop on bounce height. The blade normal tilts against the ball's
horizontal offset and velocity to keep it over the centre. The head pans and tilts toward the midpoint of the two
balls. Joint targets come from `xlerobot_rl.sim.ik.PaddleIk` and go to position servos at 30 Hz, like the robot.

Step 1 of the plan: the controller reads the true ball state from the simulator. Step 2 feeds it from head-camera
pixels through a detector and a latency-replaying filter instead.

    uv run pingpong-juggle-sim --seconds 20            # metrics only
    uv run pingpong-juggle-sim --seconds 20 --video experiments/pingpong/media/juggle_sim.mp4
    uv run pingpong-juggle-sim --seconds 20 --video experiments/pingpong/media/juggle_orbit.mp4 --view orbit
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import mujoco
import numpy as np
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


@dataclass
class ArmStats:
    bounces: int = 0
    apexes: list[float] = field(default_factory=list)
    lost_at: float | None = None
    max_offset: float = 0.0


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
        mag = np.linalg.norm(tilt)
        if mag > g.max_tilt:
            tilt *= g.max_tilt / mag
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
        self.reset()

    @property
    def time(self) -> float:
        return self.data.time

    def reset(self) -> None:
        reset_scene(self.model, self.data, self.cfg.scene, self.rng)
        for a, j in self.jugglers.items():
            j.reset(self.data.qpos[arm_joint_qpos_adr(self.model, a)])
            self._delay[a] = [self.ball_state(a)] * (self.cfg.state_delay_ticks + 1)
        self.head.reset(self.data)
        self.stats = {a: ArmStats() for a in self.arms}
        self.in_view_ticks = 0
        self.ticks = 0

    def ball_state(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        j = self.ball_joint[arm]
        return self.data.xpos[self.model.body(f"ball_{arm}").id].copy(), self.data.qvel[j.dofadr[0] : j.dofadr[0] + 3].copy()

    def ball_in_contact(self, arm: str) -> bool:
        b, p = self.ball_geom[arm], self.blade_geom[arm]
        for c in self.data.contact[: self.data.ncon]:
            if {c.geom1, c.geom2} == {b, p}:
                return True
        return False

    def tick(self) -> None:
        """One 30 Hz control tick: controllers, then 16 physics steps, then bookkeeping."""
        m, d = self.model, self.data
        for a, j in self.jugglers.items():
            self._delay[a].append(self.ball_state(a))
            pos, vel = self._delay[a].pop(0)
            d.ctrl[arm_actuator_ids(m, a)] = j.step(pos, vel)
        if self.arms:
            mid = np.mean([self.ball_state(a)[0] for a in self.arms], axis=0)
            self.head.step(d, mid)
        for _ in range(SUBSTEPS):
            mujoco.mj_step(m, d)
            for a in self.arms:
                c = self.ball_in_contact(a)
                if c and not self._contact[a]:
                    self.stats[a].bounces += 1
                self._contact[a] = c
        self.ticks += 1
        all_seen = True
        for a in self.arms:
            pos, vel = self.ball_state(a)
            st = self.stats[a]
            j = self.jugglers[a]
            rising = vel[2] > 0
            if self._rising[a] and not rising:
                st.apexes.append(float(pos[2] - (j.p0[2] + j.rest_offset)))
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
        out = {"seconds": self.ticks / CONTROL_HZ, "head_sees_both": self.in_view_ticks / max(self.ticks, 1)}
        for a, s in self.stats.items():
            out[a] = {
                "bounces": s.bounces,
                "apex_mean": float(np.mean(s.apexes)) if s.apexes else 0.0,
                "apex_std": float(np.std(s.apexes)) if s.apexes else 0.0,
                "max_offset": s.max_offset,
                "lost_at": s.lost_at,
            }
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
    a = p.parse_args(argv)
    cfg = JuggleConfig(
        scene=SceneConfig(restitution=a.restitution, head_fovy_deg=a.head_fovy, light_model=a.video is None),
        gains=JuggleGains(apex_target=a.apex),
        seconds=a.seconds,
        state_delay_ticks=a.delay,
        seed=a.seed,
    )
    sim = JuggleSim(cfg)
    if a.video:
        from xlerobot_playground.sim.render import record

        summary = record(sim, a.video, a.seconds, view=a.view)
    else:
        summary = sim.run()
    print(f"{summary['seconds']:.1f} s, head sees both balls {100 * summary['head_sees_both']:.1f} % of ticks")
    for arm in sim.arms:
        s = summary[arm]
        lost = f"lost at {s['lost_at']:.1f} s" if s["lost_at"] is not None else "never lost"
        print(f"  {arm}: {s['bounces']} bounces, apex {100 * s['apex_mean']:.1f} +- {100 * s['apex_std']:.1f} cm, "
              f"max offset {100 * s['max_offset']:.1f} cm, {lost}")


if __name__ == "__main__":
    main()
