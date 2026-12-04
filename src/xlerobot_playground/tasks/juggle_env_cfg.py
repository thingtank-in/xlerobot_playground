"""Stage 4: one-arm juggling.

Each arm keeps the ball bouncing on its own paddle. A mirror-law baseline first: at impact, set the
paddle angle and upward speed to return the ball to a target height over the centre. Then RL in the
CPU env; the baseline's apex target, lost-ball rule and bounce count are the reward's ingredients.

Sim pass: 50 bounces in a row with latency and servo randomization on. Hardware gate: 20 bounces in
a row, each arm, no motor over the temperature limit.

Status 2026-12-04: the baseline (`xlerobot_playground.sim.juggle`) bounces both balls for 20 s in sim
at restitution 0.85 and 0.75, with up to two ticks of sensing delay, from the true ball state. The RL
env is not written yet; `TASKS` stays empty.
"""

STAGE = 4
SIM_PASS_BOUNCES = 50
HARDWARE_GATE_BOUNCES = 20

APEX_TARGET_M = 0.08
"""Bounce height the baseline holds, ball centre above its rest on the blade."""
LOST_BELOW_BLADE_M = 0.03
LOST_OFFSET_M = 0.08
"""A ball more than this below the blade or this far from the blade centre is lost."""
