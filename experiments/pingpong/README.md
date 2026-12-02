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
| 2. Head camera | 3D error under 1 cm at rest, landing prediction under 2 cm. | Same on the robot; 20 drops and tosses, ball never lost. | not started |
| 3. Catch | 9 of 10 drops from 30 cm end balanced. | 8 of 10, each arm. | not started |
| 4. Juggle | 50 bounces with randomization on. | 20 bounces, each arm, no motor over 65 C. | not started |
| 5. Pass | 30 passes in a row. | 10 passes in a row. | not started |

## Media

`media/` holds the gate-run clips and the MCAP logs are attached to each release. The balance videos are in the
[Python repo](https://github.com/PrinceP/xlerobot-pingpong-balance/tree/main/assets/videos) until they move here with Stage 1.

## Open questions

- Which head camera is it, does it give depth, at what fps?
- Task 1: "ball dropped onto the paddle, then catch and balance", or "the arm bounces it on purpose, then catches it"?
- Can we switch to an orange ball? (A white ball matches walls, skin and printed parts in the wide head view.)
- Training framework: MuJoCo Playground or mjlab (decided by the Stage 1 spike)?
- Live viewer: Rerun or Foxglove?
