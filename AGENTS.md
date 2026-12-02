# AGENTS.md

Experiments and task packages for XLeRobot on top of `thingtank-in/xlerobot_rl`; policies run on the robot through
`thingtank-in/xlerobot_rust`. The pattern is microduck-playground's: a task module per experiment, each experiment folder
with its result and media, hardware with print files, an integration note for the runtime.

## Commands

```bash
uv sync                 # pulls xlerobot_rl from GitHub (branch main until its first release)
uv run pytest
uv run ruff check .
```

## Repo map

- `src/xlerobot_playground/tasks/`: `PLANNED` ids and one cfg module per stage (catch 3, juggle 4, pass 5). The docstring is
  the stage's sim pass; the constants are its gate numbers.
- `src/xlerobot_playground/onnx_policy_contract.py`: the contract per task, built with `xlerobot_rl.export`.
- `experiments/pingpong/README.md`: the scoreboard. Update it when a gate passes, with the clip and the MCAP log.
- `hardware/paddle-clamp/`: how the paddle is held and what a clamp must fix.
- `integrations/xlerobot_rust/README.md`: ONNX + contract + gate file, sim backend first.
- `docs/pingpong-plan.md`: the full plan, verbatim from the Python repo with a preamble.

## Rules

- A result on this scoreboard is a robot result unless the row says "sim only".
- Gate numbers in the cfg modules are the plan's; changing one is a plan change, not a tuning step.
- The contract schema belongs to xlerobot_rl and xlerobot_rust; this repo only instantiates it.
- No meshes or hardware files from microduck_rl or microduck-playground (non-commercial licences).
