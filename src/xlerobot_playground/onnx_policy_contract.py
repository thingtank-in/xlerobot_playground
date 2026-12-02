"""The playground's policy contracts, one per task, written with xlerobot_rl's exporter.

A task here ships as an ONNX file plus the contract TOML `xlerobot_rust`'s policy_runner reads
(integrations/xlerobot_rust/README.md). This module keeps each task's contract explicit and in one
place, the way microduck-playground's `onnx_policy_contract.py` does.
"""

from __future__ import annotations

from xlerobot_rl.export import InputSpec, PolicyContract

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def catch_contract() -> PolicyContract:
    """Catch: the balancer's inputs plus the tracker's predicted landing point and time."""
    return PolicyContract(
        name="catch",
        rate_hz=30.0,
        action_history=2,
        trained_delay_frames=(0, 4),
        inputs=[
            InputSpec("ball_uv", 2, units="m"),
            InputSpec("ball_vel", 2, units="m/s"),
            InputSpec("landing_xy", 2, units="m"),
            InputSpec("landing_dt", 1, units="s"),
            InputSpec("joint_pos", 5, units="deg"),
            InputSpec("last_action", 10, units="deg"),
        ],
        outputs=list(ARM_JOINTS),
    )
