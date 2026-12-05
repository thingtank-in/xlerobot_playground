"""XLeRobot-Juggle: the RL env, a residual policy on top of the mirror law, fed by the head-camera tracker.

Why residual: the mirror-law baseline (`sim.juggle.MirrorLawJuggler`) juggles from the true state, but fed by the
tracker at 70-160 ms of latency it keeps the ball through 10 s only about half the time. The policy sees what the
runtime will have (the tracker's estimate, its uncertainty and age, the blade from forward kinematics, the mirror
law's own command) and adds a correction to that command: blade height (+-2 cm) and normal tilt (+-0.1 rad in x
and y). Its last layer starts near zero, so training starts from the baseline, and the runtime only needs the
mirror law plus a small MLP.

One env is one `JuggleSim` with both arms; each arm is an agent (a row of the batch) and both share the policy.
The right arm's observation and action are mirrored in y, so the policy sees one arm. When either arm's episode
ends the env resets (the vector env marks the other arm truncated).

Randomised per episode: true restitution (the tracker and the mirror law keep believing 0.85), wrist servo
stiffness and damping, one tick of command delay or none, the camera's frame rate and latency (`CameraModel`:
18-30 fps, 70-160 ms, drops, outliers), drop height and offset of each ball.

Curriculum (`set_level`, from the trainer's `--curriculum-iters`): at level 0 the episode is the easy one (camera
at 30 fps and 70 ms, true restitution equal to the belief, nominal servos, no command delay); each range above
opens linearly from that point to its full width at level 1, the default and the task the policy is judged on.
Level 1 draws exactly what the env drew before the curriculum existed.

Reward per arm per tick: at each apex over 3 cm, 0.5 plus up to 0.5 for being near the 8 cm target; minus the
squared offset from the blade centre, the squared action and its change; -2 when the ball is lost (off the
paddle, below it, or no apex over 3 cm for a second).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import mujoco
import numpy as np
from xlerobot_rl.robot.xlerobot_scene import SceneConfig, arm_actuator_ids, restitution_to_solref

from xlerobot_playground.onnx_policy_contract import juggle_contract
from xlerobot_playground.sim.juggle import CONTROL_HZ, CameraModel, G, JuggleConfig, JuggleSim
from xlerobot_playground.tasks.juggle_env_cfg import APEX_TARGET_M

ACTION_SCALE = np.array([0.02, 0.1, 0.1])
"""Physical size of a +-1 action: blade height, m; normal tilt x and y."""
MIRROR = {"left": 1.0, "right": -1.0}
"""y sign per arm: the right arm's world is mirrored so both arms look like the left one to the policy."""
OBS_DIM = 30
ACT_DIM = 3
WRIST = (3, 4)
"""Indices of wrist flex and roll among the five arm actuators."""


@dataclass
class JuggleEnvConfig:
    seconds: float = 20.0
    ball_source: str = "synthetic"
    """`synthetic` (camera noise model through the tracker, what the policy trains on) or `state` (truth)."""
    camera: CameraModel = field(default_factory=CameraModel)
    residual: bool = True
    light_model: bool = True
    """False for video: the full meshes and the head camera's look."""
    """False: the action is ignored, the env runs the mirror-law baseline (for comparisons)."""
    randomize: bool = True
    restitution: tuple[float, float] = (0.78, 0.9)
    restitution_belief: float = 0.85
    servo_kp_scale: tuple[float, float] = (0.8, 1.25)
    servo_kv_scale: tuple[float, float] = (0.7, 1.4)
    command_delay_ticks: tuple[int, int] = (0, 1)
    drop_height: tuple[float, float] = (0.03, 0.1)
    start_offset: float = 0.01
    apex_target: float = APEX_TARGET_M
    min_apex: float = 0.03
    dead_after: float = 1.0
    w_bounce: float = 0.5
    w_apex: float = 0.5
    apex_sigma: float = 0.03
    w_offset: float = 0.02
    offset_scale: float = 0.04
    w_action: float = 0.01
    w_smooth: float = 0.02
    lost_penalty: float = 2.0
    level: float = 1.0
    """Curriculum difficulty, 0 (easy) .. 1 (the full randomisation above); see `JuggleEnv.set_level`."""
    easy_fps: float = 30.0
    easy_latency: float = 0.07
    """Where the camera's ranges start at level 0: its best case."""


class JuggleEnv:
    n_agents = 2
    obs_dim = OBS_DIM
    act_dim = ACT_DIM

    def __init__(self, cfg: JuggleEnvConfig | None = None, **overrides):
        if cfg is None:
            if isinstance(overrides.get("camera"), dict):
                overrides["camera"] = CameraModel(**overrides["camera"])
            cfg = JuggleEnvConfig(**overrides)
        self.cfg = cfg
        self.sim = JuggleSim(JuggleConfig(
            scene=SceneConfig(light_model=cfg.light_model, restitution=cfg.restitution_belief),
            ball_source=cfg.ball_source, camera=cfg.camera, seconds=cfg.seconds))
        self.arms = self.sim.arms
        m = self.sim.model
        self._blades = [self.sim.blade_geom[a] for a in self.arms]
        self._acts = np.array([arm_actuator_ids(m, a)[i] for a in self.arms for i in WRIST])
        self._kp = m.actuator_gainprm[self._acts, 0].copy()
        self._kv = -m.actuator_biasprm[self._acts, 2].copy()
        self._stiffness = self.sim.cfg.scene.contact_stiffness
        self.rng = np.random.default_rng(0)
        self.episode_params: dict = {}

    def meta(self) -> dict:
        return {"obs_dim": OBS_DIM, "act_dim": ACT_DIM, "n_agents": self.n_agents,
                "action_scale": ACTION_SCALE.tolist(), "contract": juggle_contract().to_toml(),
                "config": asdict(self.cfg)}

    def set_level(self, level: float) -> None:
        """Curriculum difficulty in [0, 1], used from the next reset."""
        self.cfg.level = float(np.clip(level, 0.0, 1.0))

    # Episode ------------------------------------------------------------------------------------------------------

    def _range(self, full: tuple[float, float], easy: float) -> tuple[float, float]:
        """`full` shrunk toward `easy` by the curriculum level (unchanged at level 1)."""
        lv = self.cfg.level
        if lv >= 1.0:
            return full
        return easy + lv * (full[0] - easy), easy + lv * (full[1] - easy)

    def _randomize(self) -> None:
        c, m, r = self.cfg, self.sim.model, self.rng
        e = float(r.uniform(*self._range(c.restitution, c.restitution_belief))) if c.randomize else c.restitution_belief
        for g in self._blades:
            m.geom_solref[g] = restitution_to_solref(e, self._stiffness)
        kp = self._kp * (r.uniform(*self._range(c.servo_kp_scale, 1.0), self._kp.size) if c.randomize else 1.0)
        kv = self._kv * (r.uniform(*self._range(c.servo_kv_scale, 1.0), self._kv.size) if c.randomize else 1.0)
        m.actuator_gainprm[self._acts, 0] = kp
        m.actuator_biasprm[self._acts, 1] = -kp
        m.actuator_biasprm[self._acts, 2] = -kv
        delay = int(r.integers(c.command_delay_ticks[0], c.command_delay_ticks[1] + 1)) if c.randomize else 0
        if c.randomize and c.level < 1.0 and delay > c.command_delay_ticks[0] and r.random() >= c.level:
            delay = c.command_delay_ticks[0]  # the extra delay comes in with the level
        self.sim.cfg.command_delay_ticks = delay
        cam = c.camera
        if c.randomize and c.level < 1.0:
            cam = replace(cam, fps=self._range(cam.fps, c.easy_fps), latency=self._range(cam.latency, c.easy_latency))
        self.sim.cfg.camera = cam
        self.episode_params = {"restitution": e, "command_delay": delay, "level": c.level}

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.sim.rng = np.random.default_rng(int(self.rng.integers(2**31)))
        self._randomize()
        sim, c, r = self.sim, self.cfg, self.rng
        sim.reset()
        m, d = sim.model, sim.data
        for a in self.arms:  # drop each ball from a random height, a little off centre
            site = d.site(f"{a}_blade_center")
            n = site.xmat.reshape(3, 3)[:, 2]
            j = sim.ball_joint[a]
            adr = j.qposadr[0]
            off = np.array([*r.uniform(-c.start_offset, c.start_offset, 2), 0.0])
            d.qpos[adr : adr + 3] = site.xpos + n * (sim.jugglers[a].rest_offset + r.uniform(*c.drop_height)) + off
            d.qvel[j.dofadr[0] : j.dofadr[0] + 6] = 0.0
        mujoco.mj_forward(m, d)
        for a in self.arms:
            pos, vel = sim.ball_state(a)
            sim._delay[a] = [(pos, vel)] * (sim.cfg.state_delay_ticks + 1)
            if sim.tracked:
                sim.trackers[a].reset(d.time, pos, pos_sigma=0.02)
        self.episode_params.update(fps=sim._fps, latency=sim._latency)
        self._prev = {a: (0, 0) for a in self.arms}
        self._last_good = {a: 0.0 for a in self.arms}
        self._act = {a: [np.zeros(ACT_DIM), np.zeros(ACT_DIM)] for a in self.arms}
        self._ret = {a: 0.0 for a in self.arms}
        self._good = {a: 0 for a in self.arms}
        sim.sense()
        return self._obs()

    def step(self, actions: np.ndarray):
        sim, c = self.sim, self.cfg
        actions = np.clip(np.asarray(actions, float).reshape(self.n_agents, ACT_DIM), -1.0, 1.0)
        for i, a in enumerate(self.arms):
            res = actions[i] * ACTION_SCALE
            res[2] *= MIRROR[a]
            sim.residual[a] = res if c.residual else np.zeros(3)
        sim.act()
        sim.sense()
        t = sim.time
        rew = np.zeros(self.n_agents)
        term = np.zeros(self.n_agents, bool)
        for i, a in enumerate(self.arms):
            st, j = sim.stats[a], sim.jugglers[a]
            r = 0.0
            for apex in st.apexes[self._prev[a][1]:]:
                if apex > c.min_apex:
                    r += c.w_bounce + c.w_apex * np.exp(-(((apex - c.apex_target) / c.apex_sigma) ** 2))
                    self._last_good[a] = t
                    self._good[a] += 1
            self._prev[a] = (st.bounces, len(st.apexes))
            pos, _ = sim.ball_state(a)
            off = np.linalg.norm(pos[:2] - j.p0[:2])
            r -= c.w_offset * (off / c.offset_scale) ** 2
            prev = self._act[a][0]
            r -= c.w_action * float(actions[i] @ actions[i]) + c.w_smooth * float((actions[i] - prev) @ (actions[i] - prev))
            self._act[a] = [actions[i].copy(), prev]
            if st.lost_at is not None or t - self._last_good[a] > c.dead_after:
                term[i] = True
                r -= c.lost_penalty
            rew[i] = r
            self._ret[a] += r
        trunc = np.full(self.n_agents, sim.ticks >= round(c.seconds * CONTROL_HZ))
        info = {}
        if np.any(term | trunc):
            info["episodes"] = [self._episode(a, bool(term[i])) for i, a in enumerate(self.arms)]
        return self._obs(), rew, term, trunc, info

    def _episode(self, arm: str, lost: bool) -> dict:
        st = self.sim.stats[arm]
        return {"arm": arm, "return": self._ret[arm], "length": self.sim.ticks / CONTROL_HZ,
                "bounces": st.bounces, "good_bounces": self._good[arm], "lost": lost,
                "apex_mean": float(np.mean(st.apexes)) if st.apexes else 0.0, **self.episode_params}

    # Observation --------------------------------------------------------------------------------------------------

    def _obs(self) -> np.ndarray:
        return np.stack([self.observe(a) for a in self.arms]).astype(np.float32)

    def observe(self, arm: str) -> np.ndarray:
        """30 values, mirrored in y for the right arm (see `juggle_contract` for the layout)."""
        sim = self.sim
        j = sim.jugglers[arm]
        s = MIRROR[arm]
        flip = np.array([1.0, s, 1.0])
        pos, vel = sim.estimated_state(arm)
        rel = (pos - j.p0 - np.array([0.0, 0.0, j.rest_offset])) * flip
        vel = vel * flip
        if sim.tracked and not sim.cfg.shadow:
            tr = sim.trackers[arm]
            sd = np.sqrt(np.maximum(np.diag(tr.P), 0.0))
            sd = np.concatenate([sd[:3] * np.abs(flip), sd[3:] * np.abs(flip)])
            seen = tr.last_seen
            age = min(sim.time - seen, 0.5) if seen is not None else 0.5
        else:
            sd, age = np.zeros(6), 0.0
        h = max(rel[2], 0.0)
        t_hit = (vel[2] + np.sqrt(vel[2] ** 2 + 2 * G * h)) / G
        hit_xy = rel[:2] + vel[:2] * t_hit
        plane = sim._plane(arm)
        blade = np.array([plane.point[2] - j.p0[2], plane.normal[0], plane.normal[1] * s, plane.velocity[2]])
        dz, tilt = sim.nominal[arm]
        nominal = np.array([dz, tilt[0], tilt[1] * s, j.kappa])
        a1, a2 = self._act[arm]
        return np.concatenate([rel, vel, sd, [age, t_hit], hit_xy, blade, nominal, a1, a2])


def make_env(**overrides) -> JuggleEnv:
    """Factory for `xlerobot_rl.rl.vec_env.VecEnv` (keyword arguments override `JuggleEnvConfig`)."""
    return JuggleEnv(**overrides)
