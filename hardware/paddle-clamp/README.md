# Paddle clamp

Status: no printed part yet. This page records how the paddle is held today and what a clamp must fix.

## How it is held now

A standard table-tennis paddle with a wooden handle, clamped in the SO-101 gripper:

- Handle deep in the jaws, blade edge-on to the wrist camera, the ball face on the camera's image-right side. Colour does not
  matter.
- The wrist is lifted about 90 deg before inserting the paddle: XLeRobot's cart is in the way at rest.
- The gripper squeezes until the load reads "holding", then runs with no extra squeeze (`--grip-load 0`).
- The home pose is levelled with the ball on the blade: posed by eye the blade was 9-10 deg off on both arms. Nudge
  `wrist_flex` and `wrist_roll` 1-2 deg at a time until the ball rests, then save.

## What a clamp must fix

- A re-clamp or an extra squeeze tips a round handle in the jaws by a degree or two, which moves the levelled home pose. A
  keyed clamp makes the paddle angle repeatable.
- Hitting (stages 4-5) puts impact loads through the jaws; the gripper servo holds by torque, not by shape.
- The paddle adds about 90 g at the wrist; the clamp should not add much more (shoulder heat, see the runtime's robot notes).
- Keep the blade edge-on to the wrist camera at the same offset as today, so the balancer's camera model stays valid.
