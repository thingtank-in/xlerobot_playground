# Running a playground policy on the robot

A policy leaves this repo as two files and runs in [xlerobot_rust](https://github.com/thingtank-in/xlerobot_rust):

| File | Written by | Read by |
|---|---|---|
| `<task>.onnx` | `xlerobot_rl`'s export, with the observation normalizer baked into the graph | `policy_runner` through ONNX Runtime on the Jetson (CPU) |
| `<task>.toml` | `xlerobot_rl.export.write_contract` with the contract from `onnx_policy_contract.py` | `policy_runner::PolicyContract`: it refuses a model whose inputs, rate or delay range do not match |
| `<task>_gate.toml` | by hand, per stage (`experiments/pingpong/README.md`) | `sim_gate`, against the MCAP logs of the sim run and the robot run |

The contract names each input's source (`joint_pos`, `ball_uv`, `landing_xy`, ...), its size and units, the action history
length, the control rate and the delay range the policy was trained for. The runtime builds the observation from its
last-value caches in that order and reports data that arrives later than the trained delay.

The same ONNX file runs against the sim backend first (`xlerobot_runtime --sim`), which is MuJoCo in a Python process from
`xlerobot_rl` serving joint states and rendered frames over a Unix socket. The gate must pass there before the robot run.

## Juggle (Stage 4): what the runtime needs

The juggle policy is not a joint-space policy: it outputs a correction to the mirror-law juggler's paddle command,
so the runtime runs the juggler too. Per arm, at 30 Hz, the order is the sim's (`JuggleSim.sense` then `act`):

1. Frames that arrived go into the ball tracker at their capture time (`ballistic_tracker`, port of
   `xlerobot_rl.perception.ballistic.BallTracker`; one `batch()` per frame), with the blade pose from forward
   kinematics fed at the bus rate.
2. The mirror law computes its command from the estimate: blade height change and normal tilt
   (`MirrorLawJuggler.command`; it keeps state across ticks: apex detection, the mirror gain's integral, the toss).
3. The observation (`juggle_contract()`, 30 values) is built in the arm's frame: positions relative to the ball's
   rest position over the blade centre at home, **y negated for the right arm**. `JuggleEnv.observe` is the
   reference implementation, input by input.
4. `juggle.onnx` gives the residual in physical units (m, tilt), mirrored like the observation: negate the y tilt
   for the right arm. It is added to the mirror law's command, clipped (height -4..+5 cm, tilt magnitude 0.3).
5. The wrist joints follow through the linear map measured at home (`MirrorLawJuggler.joints`: blade height and
   normal per radian of wrist flex and roll); the shoulder and elbow hold home.

New sources the runtime must learn before it accepts the contract: `ball_pos`, `ball_vel`, `ball_std`, `ball_age`,
`landing_dt`, `landing_xy`, `blade_state`, `mirror_command`, and the outputs `paddle_dz`, `paddle_tilt_x`,
`paddle_tilt_y`. None of this exists in xlerobot_rust yet.
