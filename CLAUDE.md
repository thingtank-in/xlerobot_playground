# Working in this repository

`AGENTS.md` has the map and the commands. The things that are easy to get backwards:

- **This repo depends on xlerobot_rl from git.** `uv sync` needs network; the lock pins a commit. Re-lock on purpose when
  xlerobot_rl's contract or assets change.
- **The scoreboard is hardware results.** `experiments/pingpong/README.md` says "done" only after the hardware gate; a sim
  pass is written as "sim pass, gate pending".
- **The plan is the source of the gate numbers.** `docs/pingpong-plan.md` section 5 sets them; the task modules copy them.
- **Three repos, one contract.** A new input for a task here is added to the contract in `onnx_policy_contract.py`, and the
  runtime (`xlerobot_rust`) must know that source name before the policy can run.
