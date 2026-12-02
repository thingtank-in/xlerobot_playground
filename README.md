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
| **Ping-pong: catch, juggle, pass** | **Planned.** Stages 3-5 of [the plan](docs/pingpong-plan.md): a ball dropped onto the paddle is caught and balanced; each arm juggles on its own paddle; the arms pass the ball to each other. Gates: 8/10 drops balanced, 20 bounces, 10 passes. [experiments/pingpong](experiments/pingpong/README.md). |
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
```

## Layout

```
src/xlerobot_playground/tasks/   one cfg module per task: catch, juggle, pass (docstring = the stage's pass criterion)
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
