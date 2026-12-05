"""Score a juggle policy against the mirror-law baseline in the randomised env (Stage 4 sim pass: 50 bounces).

    uv run pingpong-juggle-eval --policy experiments/pingpong/policies/juggle.onnx --episodes 20
    uv run pingpong-juggle-eval --baseline --episodes 20
    uv run pingpong-juggle-eval --policy ... --episodes 1 --video experiments/pingpong/media/juggle_rl.mp4

The policy runs through onnxruntime from the exported file, the same graph the runtime loads. Each episode runs
for `--seconds` (or until both balls are lost); an arm's score is its bounce count up to its first loss.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from xlerobot_playground.sim.juggle import CONTROL_HZ
from xlerobot_playground.tasks.juggle_env import ACTION_SCALE, JuggleEnv, JuggleEnvConfig
from xlerobot_playground.tasks.juggle_env_cfg import SIM_PASS_BOUNCES


class OnnxPolicy:
    def __init__(self, path: str | Path):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def __call__(self, obs: np.ndarray) -> np.ndarray:
        """Normalised actions (what the env takes) from the graph's physical ones."""
        out = self.session.run(None, {self.input: np.asarray(obs, np.float32)})[0]
        return out / ACTION_SCALE


def run_episode(env: JuggleEnv, policy, seed: int, seconds: float, video: str | None = None,
                view: str = "mosaic") -> list[dict]:
    """One episode, both arms; returns one record per arm (bounces up to the first loss)."""
    obs = env.reset(seed)
    done = {a: None for a in env.arms}

    def step():
        nonlocal obs
        act = policy(obs) if policy is not None else np.zeros((env.n_agents, env.act_dim))
        obs, _, term, _, _ = env.step(act)
        for i, a in enumerate(env.arms):
            if term[i] and done[a] is None:
                done[a] = (env.sim.stats[a].bounces, env.sim.time)

    if video:
        from xlerobot_playground.sim.render import record

        record(env.sim, video, seconds, view=view, step=step)
    else:
        for _ in range(round(seconds * CONTROL_HZ)):
            step()
            if all(v is not None for v in done.values()):
                break
    out = []
    for a in env.arms:
        bounces, t = done[a] if done[a] is not None else (env.sim.stats[a].bounces, None)
        out.append({"arm": a, "seed": seed, "bounces": bounces, "lost_at": t, **env.episode_params})
    return out


def evaluate(policy_path: str | None, episodes: int = 20, seconds: float = 20.0, seed: int = 10_000,
             randomize: bool = True, ball_source: str = "synthetic") -> dict:
    env = JuggleEnv(JuggleEnvConfig(seconds=seconds, randomize=randomize, ball_source=ball_source,
                                    residual=policy_path is not None))
    policy = OnnxPolicy(policy_path) if policy_path else None
    rows = [r for k in range(episodes) for r in run_episode(env, policy, seed + k, seconds)]
    b = np.array([r["bounces"] for r in rows])
    return {
        "policy": policy_path or "mirror-law baseline", "arms": len(rows), "seconds": seconds,
        "bounces_median": float(np.median(b)), "bounces_mean": float(b.mean()),
        "pass_rate": float(np.mean(b >= SIM_PASS_BOUNCES)),
        "kept_whole_run": float(np.mean([r["lost_at"] is None for r in rows])),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--policy", default=None, help="ONNX file (omit with --baseline)")
    p.add_argument("--baseline", action="store_true", help="the mirror law alone")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--seed", type=int, default=10_000, help="first episode seed (training uses others)")
    p.add_argument("--no-randomize", action="store_true")
    p.add_argument("--ball-source", default="synthetic", choices=("synthetic", "state"))
    p.add_argument("--json", default=None, help="also write the results here")
    p.add_argument("--video", default=None, help="record one episode (full visuals, needs ffmpeg and EGL)")
    p.add_argument("--view", default="mosaic", choices=("mosaic", "orbit"))
    a = p.parse_args(argv)
    if not a.baseline and not a.policy:
        p.error("give --policy or --baseline")
    path = None if a.baseline else a.policy
    if a.video:
        env = JuggleEnv(JuggleEnvConfig(seconds=a.seconds, randomize=not a.no_randomize, ball_source=a.ball_source,
                                        residual=path is not None, light_model=False))
        rows = run_episode(env, OnnxPolicy(path) if path else None, a.seed, a.seconds, a.video, a.view)
        for r in rows:
            print(r)
        return
    res = evaluate(path, a.episodes, a.seconds, a.seed, not a.no_randomize, a.ball_source)
    print(f"{res['policy']}: {res['arms']} arm-episodes of {a.seconds:.0f} s, bounces before the first loss: "
          f"median {res['bounces_median']:.0f}, mean {res['bounces_mean']:.1f}; "
          f"{100 * res['pass_rate']:.0f} % reach {SIM_PASS_BOUNCES} (sim pass), "
          f"{100 * res['kept_whole_run']:.0f} % keep the ball for the whole run")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
