"""Stage 4: one-arm juggling.

Each arm keeps the ball bouncing on its own paddle. A mirror-law baseline first: at impact, set the
paddle angle and upward speed to return the ball to a target height over the centre. Then RL in the
GPU env; this is where parallel training is essential.

Sim pass: 50 bounces in a row with latency and servo randomization on. Hardware gate: 20 bounces in
a row, each arm, no motor over the temperature limit.
"""

STAGE = 4
SIM_PASS_BOUNCES = 50
HARDWARE_GATE_BOUNCES = 20
