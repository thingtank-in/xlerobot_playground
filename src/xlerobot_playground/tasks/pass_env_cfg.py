"""Stage 5: passing.

Each arm hits the ball in an arc to the other paddle; the receiver catches it or hits it back. The
hitter aims at the receiver's paddle; the receiver uses the Stage 3 catch or the Stage 4 hit. The
coordinator tracks which arm owns the ball and pre-positions the receiver from the predicted arc.
Order: one-way pass then catch and balance; pass and return; continuous rally.

Sim pass: 30 passes in a row. Hardware gate: 10 passes in a row.
"""

STAGE = 5
SIM_PASS_PASSES = 30
HARDWARE_GATE_PASSES = 10
