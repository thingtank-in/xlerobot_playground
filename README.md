# XLeRobot Playground

[![CI](https://github.com/thingtank-in/xlerobot_playground/actions/workflows/ci.yml/badge.svg)](https://github.com/thingtank-in/xlerobot_playground/actions/workflows/ci.yml)

Reproducible experiments, task packages and printable hardware add-ons for
[XLeRobot](https://github.com/Vector-Wangel/XLeRobot), built on
**[xlerobot_rl](https://github.com/thingtank-in/xlerobot_rl)** (training) and run by
**[xlerobot_rust](https://github.com/thingtank-in/xlerobot_rust)** (the runtime). The layout follows
[microduck-playground](https://github.com/Vottivott/microduck-playground): one task module per experiment, each experiment
with its media and its measured result, hardware with print files, and an integration note for the runtime.

## Experiments

| Experiment | Result and artifacts |
|---|---|
| **Ping-pong: balance** | **Done, in Python.** Both arms balance a ping-pong ball on a paddle at the same time, each with only its wrist camera, for about 4 minutes (left 249 s, right 245 s) with zecice's pretrained PPO policy. [Code and videos](https://github.com/PrinceP/xlerobot-pingpong-balance) · [What changed for XLeRobot](https://github.com/PrinceP/xlerobot-pingpong-balance/blob/main/docs/XLEROBOT.md). Being ported to the GPU framework and the Rust runtime in Stage 1. |
| **Ping-pong: juggle** | **Sim only.** Both arms bounce a white ball each on the XLeRobot scene from xlerobot_rl (the MakerMods cart and head, base on a planar joint), with a mirror-law juggler on the wrist and the head camera panning and tilting to keep both balls in frame: 20 s, 70+ bounces per arm, no ball lost, at restitution 0.85 and 0.75 with up to 67 ms of sensing delay. From the head camera instead (xlerobot_rl's detector and latency-replay tracker, `--ball-source synthetic` or `camera`): the ball is tracked to 0.5 cm and its landing predicted to 0.5 cm at 18-30 fps and 70-160 ms latency, which meets the Stage 2 sim numbers; the mirror law itself keeps the ball through 10 s in about half the runs at 100 ms, which is the case for RL. **The RL juggler** (a residual on the mirror law, CPU PPO in 27 min, everything randomised: latency, frame rate, restitution, servos) raises the share of 20 s arm-episodes that reach 50 bounces from 22 % to 71 %; not yet the sim pass. [Comparison](experiments/pingpong/media/juggle_compare.mp4) · [RL orbit](experiments/pingpong/media/juggle_rl_orbit.mp4) · [Cameras](experiments/pingpong/media/juggle_sim.mp4) · [Orbit](experiments/pingpong/media/juggle_orbit.mp4) · [experiments/pingpong](experiments/pingpong/README.md). |
| **Ping-pong: catch, pass** | **Planned.** Stages 3 and 5 of [the plan](docs/pingpong-plan.md): a ball dropped onto the paddle is caught and balanced; the arms pass the ball to each other. Gates: 8/10 drops balanced, 10 passes. |
| **Gravity compensation** | **Done, in Rust.** You move an arm by hand and it stays where you leave it; an STS3215 PWM-mode port of NVIDIA's reBot tutorial. [Code and write-up](https://github.com/PrinceP/xlerobot-gravity-compensation). Its bus code seeded xlerobot_rust. |

## Hardware

| Add-on | Status |
|---|---|
| [Paddle clamp](hardware/paddle-clamp/README.md) | How the paddle is held today (handle deep in the jaws, blade edge-on to the wrist camera) and what a printed clamp must fix. STL to come. |

## Quickstart

```bash
git clone https://github.com/thingtank-in/xlerobot_playground
cd xlerobot_playground
uv sync          # pulls xlerobot_rl from GitHub
uv run pytest
uv run pingpong-juggle-sim --seconds 20                     # both arms juggling, metrics only
uv run pingpong-juggle-sim --seconds 20 --ball-source synthetic   # from noisy, late head-camera pixels through the tracker
MUJOCO_GL=egl uv run pingpong-juggle-sim --seconds 20 --ball-source camera   # from rendered frames through the detector
uv run pingpong-juggle-sim --seconds 20 --video out.mp4     # plus the head, external and wrist views (needs ffmpeg)
uv run pingpong-juggle-sim --seconds 20 --video orbit.mp4 --view orbit   # one 720p camera circling the robot
uv run pingpong-juggle-eval --policy experiments/pingpong/policies/juggle.onnx --episodes 20   # the RL juggler vs
uv run pingpong-juggle-eval --baseline --episodes 20                                          # the mirror law alone
uv sync --extra train && uv run xlerobot-train --env xlerobot_playground.tasks.juggle_env:make_env --name juggle
```

## Layout

```
src/xlerobot_playground/tasks/   one cfg module per task: catch, juggle, pass (docstring = the stage's pass criterion); the juggle RL env and its eval
src/xlerobot_playground/sim/     the juggle baseline on the XLeRobot scene (mirror law, head aim, the camera noise model) and its video recorder
src/xlerobot_playground/onnx_policy_contract.py   the contract each exported policy ships with
experiments/                      one folder per experiment: README with the result, media/
hardware/                         printable add-ons
integrations/xlerobot_rust/       how a policy gets from here onto the robot
docs/pingpong-plan.md             the full plan: goals, constraints, prior work, stages, gates, risks, open questions
```

## Credits and licence

Apache-2.0. The ping-pong work builds on [zecice/so101-pingpong-balance](https://github.com/zecice/so101-pingpong-balance)
(MIT): the MuJoCo environment, PPO controller, detector, estimator and pretrained weights. The task-package layout and the
contract idea come from [microduck-playground](https://github.com/Vottivott/microduck-playground) and
[microduck_rl](https://github.com/pollen-robotics/microduck_rl) (Apache-2.0); none of their meshes or hardware files
(CC BY-NC-SA) are used.
