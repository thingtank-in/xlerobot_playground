"""Stage 3: catch and balance.

A ball dropped or bounced onto a paddle is caught: bounces get lower, the ball settles, and the
balancer takes over. Sim first: tune the ball and paddle contact so the bounce height matches the
measured restitution within 10 %; a rule-based catcher (move under the predicted landing point with
IK, lower the paddle at impact); then RL with that baseline. The balancer is retrained with a wider
start range so it takes over from a ball that is still rolling.

Sim pass: 9 of 10 drops from 30 cm end balanced. Hardware gate: 8 of 10, each arm.
"""

STAGE = 3
DROP_HEIGHT_M = 0.30
SIM_PASS = (9, 10)
HARDWARE_GATE = (8, 10)
