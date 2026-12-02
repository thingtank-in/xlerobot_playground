"""The playground's tasks: the three ping-pong stages after balancing.

Registered through the `mjlab.tasks` entry point next to xlerobot_rl's. Each cfg module's docstring
is that stage's sim pass criterion (docs/pingpong-plan.md, section 5). Nothing is registered until
its stage starts; the module exists so the layout is fixed.
"""

from __future__ import annotations

TASKS: dict[str, str] = {}
"""Task id -> cfg module. Filled per stage: catch (3), juggle (4), pass (5)."""

PLANNED = {
    "XLeRobot-Catch": "xlerobot_playground.tasks.catch_env_cfg",
    "XLeRobot-Juggle": "xlerobot_playground.tasks.juggle_env_cfg",
    "XLeRobot-Pass": "xlerobot_playground.tasks.pass_env_cfg",
}


def list_envs() -> list[str]:
    return sorted(TASKS)
