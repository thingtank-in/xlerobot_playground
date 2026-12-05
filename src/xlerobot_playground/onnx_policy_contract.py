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


JUGGLE_OUTPUTS = ["paddle_dz", "paddle_tilt_x", "paddle_tilt_y"]
"""The juggle policy's outputs: a residual added to the mirror law's paddle command (blade height change in m, normal
tilt in world x and y), in the arm's mirrored frame (y flips for the right arm)."""


def juggle_contract() -> PolicyContract:
    """Juggle (Stage 4): a residual on the mirror law, from the ball tracker. All positions are in the arm's frame:
    relative to the ball's rest position over the blade centre at home, y mirrored for the right arm."""
    return PolicyContract(
        name="juggle",
        rate_hz=30.0,
        action_history=2,
        trained_delay_frames=(0, 1),
        inputs=[
            InputSpec("ball_pos", 3, units="m"),
            InputSpec("ball_vel", 3, units="m/s"),
            InputSpec("ball_std", 6, units="m, m/s"),
            InputSpec("ball_age", 1, units="s"),
            InputSpec("landing_dt", 1, units="s"),
            InputSpec("landing_xy", 2, units="m"),
            InputSpec("blade_state", 4, units="m, -, -, m/s"),
            InputSpec("mirror_command", 4, units="m, -, -, -"),
            InputSpec("last_action", 6, units="normalised"),
        ],
        outputs=list(JUGGLE_OUTPUTS),
    )
