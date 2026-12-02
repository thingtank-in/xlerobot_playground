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
