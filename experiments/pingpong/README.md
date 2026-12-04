# Ping-pong: balance, catch, juggle, pass

The full plan is [docs/pingpong-plan.md](../../docs/pingpong-plan.md). This page is the scoreboard.

## Goal

| Task | What the robot does | Done when |
|---|---|---|
| 0. Balance | Each arm balances a ball on its paddle with its wrist camera. | **Done**: both arms, 249 s / 245 s, pretrained weights ([video 1](https://x.com/x_princep/status/2122936066957017416), [video 2](https://x.com/x_princep/status/2122927733626024409)). |
| 1. Bounce, catch, balance | A ball dropped onto a paddle is caught: bounces get lower, the ball settles, the balancer takes over. | 8 of 10 drops from 30 cm end balanced, each arm |
| 1b. One-arm juggling | Each arm keeps the ball bouncing on its own paddle. | 20 bounces in a row, each arm |
| 2. Passing | Each arm hits the ball in an arc to the other paddle; the receiver catches it or hits it back. | 10 passes in a row |

## Stages and gates

| Stage | Sim pass | Hardware gate | Status |
|---|---|---|---|
| 0. Measure | Restitution, step responses, backlash, paddle speed, head camera latency, bus rates, Rust capture and ONNX on the Jetson. | A feasibility note. | not started |
| 1. Platform | Balancer ported to the GPU env; same numbers; Rust runtime on the sim backend. | Both arms 4 min, no missed ticks, MCAP logged. | not started |
| 2. Head camera | 3D error under 1 cm at rest, landing prediction under 2 cm. | Same on the robot; 20 drops and tosses, ball never lost. | sim scene only: the MakerMods XLeRobot (cart, both paddle arms, head camera on pan/tilt, base on a planar joint; `xlerobot_rl.robot.xlerobot_scene`), FOV assumed; head aim keeps both balls in frame; detector and tracker not started |
| 3. Catch | 9 of 10 drops from 30 cm end balanced. | 8 of 10, each arm. | not started |
| 4. Juggle | 50 bounces with randomization on. | 20 bounces, each arm, no motor over 65 C. | sim baseline, gate pending: mirror-law juggler, both arms, 70+ bounces in 20 s from the true ball state; RL not started |
| 5. Pass | 30 passes in a row. | 10 passes in a row. | not started |

## Media

`media/` holds the gate-run clips and the MCAP logs are attached to each release. The balance videos are in the
[Python repo](https://github.com/PrinceP/xlerobot-pingpong-balance/tree/main/assets/videos) until they move here with Stage 1.

- [`media/juggle_sim.mp4`](media/juggle_sim.mp4): the Stage 4 sim baseline, 2026-12-04 ([frame](media/juggle_sim.jpg)). Top: head camera (640x360,
  panning and tilting to the midpoint of the balls) and an external view of the MakerMods cart; bottom: left and
  right wrist cameras, blade edge-on with the ball bouncing on its right (at impact it touches the right edge). `uv run pingpong-juggle-sim --seconds 20 --video media/juggle_sim.mp4`.
- [`media/juggle_orbit.mp4`](media/juggle_orbit.mp4) ([frame](media/juggle_orbit.jpg)): the same run from one 720p camera
  circling the robot, for showing it off. `uv run pingpong-juggle-sim --seconds 20 --video media/juggle_orbit.mp4 --view orbit`.

## The juggle baseline

`xlerobot_playground.sim.juggle`, from the true ball state (step 1 of the sim plan; the head-camera pipeline is step 2).

- Only the wrist moves: pitch mirrors the ball's height (`z_paddle = z_rest - kappa * h`, kappa from the apex error
  with the deadbeat value plus an integral), so the blade passes through level as it meets the ball; pitch and roll
  offsets at impact tilt the normal against the ball's offset and horizontal velocity (a fraction of the deadbeat
  tilt). The shoulder and elbow are too slow for vertical blade moves on this arm (3 cm costs about 20 deg of elbow).
- The controller acts on the ball state predicted 80 ms ahead plus its own sensing delay, to cover the servo lag.
- The head pans and tilts toward the midpoint of the two balls with a 2 deg dead zone and 90 deg/s rate limit.
- Result, 20 s, two balls: 74 bounces per arm at restitution 0.85 (77 at 0.75), apex 8 cm +- 2 cm, offset under 6 cm,
  both balls in the head image on every tick, with 0 and 2 ticks (67 ms) of sensing delay.
- Assumed until Stage 0 measures them: restitution 0.85, head camera fovy 55 deg, servo gains (kp 150, kv 2), the base's
  velocity gains. The base rides on x, y, yaw joints (`drive_base(vx, vy, wz)`, the runtime's `robot.base` frame) and is
  held still here; juggling while driving is a later experiment.

## Open questions

- Which head camera is it, does it give depth, at what fps?
- Task 1: "ball dropped onto the paddle, then catch and balance", or "the arm bounces it on purpose, then catches it"?
- ~~Can we switch to an orange ball?~~ The ball stays white: [asimov-pingpong-balance](https://huggingface.co/cetiennec/asimov-pingpong-balance)
  finds a white ball from the head camera by masking the red rubber first and looking for white inside it.
- Training framework: MuJoCo Playground or mjlab (decided by the Stage 1 spike)?
- Live viewer: Rerun or Foxglove?
