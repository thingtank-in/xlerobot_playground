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
| 2. Head camera | 3D error under 1 cm at rest, landing prediction under 2 cm. | Same on the robot; 20 drops and tosses, ball never lost. | sim pass, gate pending: the MakerMods XLeRobot scene (`xlerobot_rl.robot.xlerobot_scene`, FOV assumed), head aim keeps both balls in frame; `xlerobot_rl.perception` detector (red rubber, white ball) and latency-replay tracker: tracking error 0.5 cm median, landing prediction 0.5 cm median / 2 cm p95, with 18-30 fps, 70-160 ms latency, drops and outliers (`--ball-source synthetic`, on CI); on rendered frames (`camera`) the detector finds the ball in 60-95 % of head frames |
| 3. Catch | 9 of 10 drops from 30 cm end balanced. | 8 of 10, each arm. | not started |
| 4. Juggle | 50 bounces with randomization on. | 20 bounces, each arm, no motor over 65 C. | sim, not passed yet: mirror law plus an RL residual from the head-camera tracker, everything randomised: 72 % of arm-episodes reach 50 bounces (mirror law alone 18 %), median 78 vs 21 in 20 s (see below) |
| 5. Pass | 30 passes in a row. | 10 passes in a row. | not started |

## Media

`media/` holds the gate-run clips and the MCAP logs are attached to each release. The balance videos are in the
[Python repo](https://github.com/PrinceP/xlerobot-pingpong-balance/tree/main/assets/videos) until they move here with Stage 1.

- [`media/juggle_sim.mp4`](media/juggle_sim.mp4): the Stage 4 sim baseline, 2026-12-04 ([frame](media/juggle_sim.jpg)). Top: head camera (640x360,
  panning and tilting to the midpoint of the balls) and an external view of the MakerMods cart; bottom: left and
  right wrist cameras, blade edge-on with the ball bouncing on its right (at impact it touches the right edge). `uv run pingpong-juggle-sim --seconds 20 --video media/juggle_sim.mp4`.
- [`media/juggle_orbit.mp4`](media/juggle_orbit.mp4) ([frame](media/juggle_orbit.jpg)): the same run from one 720p camera
  circling the robot, for showing it off. `uv run pingpong-juggle-sim --seconds 20 --video media/juggle_orbit.mp4 --view orbit`.

- [`media/juggle_compare.mp4`](media/juggle_compare.mp4) ([frame](media/juggle_compare.jpg)): the head camera on the
  same randomised episode (seed 10022: 134 ms latency, 28 fps, one tick of command delay, restitution 0.87), the
  mirror law alone on the left (both balls gone by 2 s), with the RL residual on the right (79 bounces each, 20 s).
- [`media/juggle_rl.mp4`](media/juggle_rl.mp4) ([frame](media/juggle_rl.jpg)) and
  [`media/juggle_rl_orbit.mp4`](media/juggle_rl_orbit.mp4) ([frame](media/juggle_rl_orbit.jpg)): that policy run as the
  four-camera mosaic and the 720p orbit; [`media/juggle_baseline_latency.mp4`](media/juggle_baseline_latency.mp4): the
  baseline's mosaic. `MUJOCO_GL=egl uv run pingpong-juggle-eval --policy policies/juggle.onnx --seed 10022 --video
  media/juggle_rl.mp4 [--view orbit]` (or `--baseline`). Recorded with the first policy (run v1, before the
  tracker rewrite). The committed policy is now v2; on this seed it keeps the left ball for the whole 20 s (78
  bounces) but loses the right one at 3.6 s, one of the rare losses described below, so these clips stay v1's.

## The RL juggler (step 3)

`xlerobot_playground.tasks.juggle_env` (task `XLeRobot-Juggle`), trained with `xlerobot_rl`'s CPU PPO, 2026-12-05.

Try it in the browser: [xlerobot_web_sim](https://thingtank-in.github.io/xlerobot_web_sim/) runs this policy and the
mirror law in MuJoCo WASM, from the exact ball state or through the late head-camera model
([source](https://github.com/thingtank-in/xlerobot_web_sim)). Changes to the tracker, the mirror law or the observation
need the same change in its JavaScript ports there.

- What it learns: a residual on the mirror law's paddle command (blade height +-2 cm, normal tilt +-0.1 rad in x
  and y), from what the runtime will have: the tracker's estimate, its standard deviations and the age of the last
  frame, the predicted landing, the blade from forward kinematics, the mirror law's own command and the last two
  actions (30 values, `juggle_contract()`). Both arms share it; the right arm sees a mirrored world.
- Randomised per episode: true restitution 0.78-0.9 (the tracker and mirror law believe 0.85), wrist servo kp
  x0.8-1.25 and kv x0.7-1.4, 0 or 1 tick of command delay, 18-30 fps, 70-160 ms latency, drops and outliers,
  drop height and offset.
- Training, run v1: 338 iterations, 4.8 M arm-steps, 27 min on this 16-thread laptop (14 workers, about 3000
  steps/s), MLP 2 x 128 tanh, stopped when the rolling score flattened.
- Training, run v2 (the committed policy): the same recipe with a curriculum, 1200 iterations, 12.3 M arm-steps,
  79 min on 10 workers (about 2900 steps/s with the faster tracker, on 4 fewer workers than v1). The episode's difficulty ramps
  linearly over the first 400 iterations from the easy case (30 fps, 70 ms, restitution as believed, nominal
  servos, no command delay) to the full randomisation; `best.onnx`, picked on the rolling bounce count at full
  difficulty, is iteration 1188. `uv run --extra train xlerobot-train --env
  xlerobot_playground.tasks.juggle_env:make_env --name juggle_v2 --iters 1200 --workers 10 --metric bounces
  --curriculum-iters 400`.
- Result on 200 held-out episodes (400 arm-episodes of 20 s, seeds 10000-10049 and 20000-20149,
  `pingpong-juggle-eval`), all with the current tracker:

  | controller | median bounces before the first loss | reach 50 | keep the ball 20 s |
  |---|---|---|---|
  | mirror law alone | 22 | 18 % | 8 % |
  | mirror law + RL residual, v1 | 76 | 66 % | 49 % |
  | mirror law + RL residual, v2 (curriculum) | 78 | 72 % | 55 % |

  One arm-episode's outcome is chaotic in the details (a 1e-12 difference in the tracker sends the ball on a
  different path within a second), so these rates carry about +-2 points of sampling noise; v1 scored 71 % on the
  first 100 arm-episodes with the previous tracker build and 62 % on the same seeds with the current one.
- Not done: the sim pass asks for 50 bounces with randomisation on, reliably; 72 % is not that. What the
  curriculum and the longer run showed: the policy's pass rate is flat across latency (67-75 % from 70 to 160 ms),
  frame rate, restitution and command delay, and its losses are spread evenly over the 20 s (about 3 % of
  arm-episodes per second). So it is not one hard condition or a bad start: some rare event loses the ball at any
  time. The next step is to log what happens at each loss (tracker error and relocks, a dropped or outlier frame,
  the hit point on the blade) before training more. On the robot the runtime needs the tracker, the mirror law and
  this observation first (`integrations/xlerobot_rust/README.md`).

## The juggle baseline

`xlerobot_playground.sim.juggle`, from the true ball state (step 1 of the sim plan) or from the head-camera
pipeline (step 2, `--ball-source synthetic|camera`).

- Only the wrist moves: pitch mirrors the ball's height (`z_paddle = z_rest - kappa * h`, kappa from the apex error
  with the deadbeat value plus an integral), so the blade passes through level as it meets the ball; pitch and roll
  offsets at impact tilt the normal against the ball's offset and horizontal velocity (a fraction of the deadbeat
  tilt). The shoulder and elbow are too slow for vertical blade moves on this arm (3 cm costs about 20 deg of elbow).
- The controller acts on the ball state predicted 80 ms ahead plus its own sensing delay, to cover the servo lag.
- The head pans and tilts toward the midpoint of the two balls with a 2 deg dead zone and 90 deg/s rate limit.
- Result, 20 s, two balls: 74 bounces per arm at restitution 0.85 (77 at 0.75), apex 8 cm +- 2 cm, offset under 6 cm,
  both balls in the head image on every tick, with 0 and 2 ticks (67 ms) of sensing delay.
- From the camera pipeline (step 2, 2026-12-04): `xlerobot_rl.perception.head_ball` finds the red rubber, then the
  white ball above it; `ballistic.BallTracker` takes each ray at its capture time, rewinds and replays (gravity,
  drag, the bounce off the moving blade), and predicts the next blade crossing. The head looks along the arms, so
  the ball's depth comes from its apparent radius, the wrist camera's ray and a weak column prior. With 18-30 fps,
  70-160 ms latency, 5 % drops and 2 % outliers the estimate is within 0.5 cm (median, 2 cm p95) of the truth and
  the landing prediction within 0.5 cm and 15-20 ms; the tracker meets the Stage 2 sim numbers. The mirror law
  does not: it needs the ball state about 80 ms ahead and the estimate's error spikes right after each bounce
  (the new flight's frames are in transit), so one bad hit launches the ball; over 4 seeds, 5 of 8 arms keep
  their ball for 10 s at 50-130 ms latency, 2 of 8 at 160 ms, and from the true state with 3 ticks (100 ms) of
  pure delay it fails too. Pre-positioning during the ascent (`JuggleGains.one_sided`) and a rate limit on the paddle
  command were tried and did not change that. Handling the latency is what the RL juggler (step 3) is for.
- Assumed until Stage 0 measures them: restitution 0.85, head camera fovy 55 deg, fps and latency (the ranges are
  asimov's), servo gains (kp 150, kv 2), the base's velocity gains. The base rides on x, y, yaw joints (`drive_base(vx, vy, wz)`, the runtime's `robot.base` frame) and is
  held still here; juggling while driving is a later experiment.

## Open questions

- Which head camera is it, does it give depth, at what fps and latency? Is the paddle rubber red on the robot
  (the detector masks red first)?
- Task 1: "ball dropped onto the paddle, then catch and balance", or "the arm bounces it on purpose, then catches it"?
- ~~Can we switch to an orange ball?~~ The ball stays white: [asimov-pingpong-balance](https://huggingface.co/cetiennec/asimov-pingpong-balance)
  finds a white ball from the head camera by masking the red rubber first and looking for white inside it.
- Training framework: MuJoCo Playground or mjlab (decided by the Stage 1 spike)?
- Live viewer: Rerun or Foxglove?
