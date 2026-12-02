# Plan: head camera, bounce-catch-balance and two-arm passing, in Rust

> This is the plan the three thingtank-in repos were created from, kept here in full. It was written in
> `PrinceP/xlerobot-pingpong-balance` on 2026-11-30; file paths such as `perception/detector.py`, `sim/env.py` and
> `hardware/run_real.py` refer to that repository. Where the plan says "the Rust runtime" or names a crate, the code lives in
> [xlerobot_rust](https://github.com/thingtank-in/xlerobot_rust); the training recipe (section 3) lives in
> [xlerobot_rl](https://github.com/thingtank-in/xlerobot_rl); the tasks and this scoreboard live here.


As of 2026-11-30. Status: plan only, no code written yet.

The two new tasks need the ball tracked in 3D while it is in the air. The wrist cameras cannot do that, so the XLeRobot head
camera on its pan/tilt does it. On the robot, one Rust process runs everything: both servo buses, the three cameras, perception,
policies, the coordinator and the safety layer. There is no ROS 2. Python stays for training and offline analysis. Every stage is
built and passed in sim first, with the same Rust runtime running against a MuJoCo backend. Then it goes to the real robot, and the
next stage starts only after the robot passes the same test.

## 1. Goal

| Task | What the robot does | Done when |
|---|---|---|
| 1. Bounce, catch, balance | A ball dropped or bounced onto a paddle is caught: bounces get lower, the ball settles, and the existing balancer takes over. | Ball dropped from 30 cm ends balanced in 8 of 10 tries, each arm |
| 1b. One-arm juggling | Each arm keeps the ball bouncing on its own paddle. This is the step between task 1 and task 2. | 20 bounces in a row, each arm |
| 2. Passing | Each arm hits the ball in an arc to the other paddle. The receiver catches it or hits it back, so the ball stays in the air. | 10 passes in a row |

Interpretation still to be confirmed: see [Open questions](#8-open-questions).

## 2. Current state and hard constraints

- **The wrist camera only sees the ball on the blade.** The blade is edge-on to the camera. The detector only looks in a strip
  right of the blade line (`perception/detector.py`, `ROI_BLADE`). The position along the blade comes from the blob size. Once the
  ball leaves the blade, it is out of view.
- **The controller is 2D.** Its inputs are ball (u, w) and velocity in the blade plane, plus joints and past actions
  (`sim/env.py`). It never saw a ball in flight. Keep `weights/controller.pt` for the "ball settled, now balance" phase only.
- **The arms do not talk to each other.** There is one `hardware/run_real.py` process per arm (`scripts/run_both.sh`). Passing needs
  one coordinator that knows where the ball is and which arm owns it.
- **The head motors share the left arm's bus.** Head motors 7-8 are on `/dev/ttyACM0` with left arm IDs 1-6 (`docs/XLEROBOT.md`).
  A third process cannot open that port. Head control has to live in the process that owns the left bus. The right bus
  (`/dev/ttyACM1`) also carries the base wheels (IDs 7-9): its owner must leave them stopped. That is 17 servos on two buses.
- **Tight delay budget.** The controller is trained for 0-4 frames (0-133 ms) of extra delay. Hitting needs tighter timing still.
- **Training is CPU-bound.** The sim runs on CPU: 24 envs, about 2 h for 29M steps (README). That was enough for 2D balancing. Juggling
  and passing need many more samples.
- **Robot software.** The Jetson Orin runs Python 3.12 in conda with lerobot 0.7.0. The XLeRobot host/bridge holds the serial ports
  while it runs.
- **Servo heat.** The left shoulder already reached 71 C just holding a pose. Fast hitting will add heat.

## 3. Prior work to reuse: Pollen and the MuJoCo ecosystem

Recommendation: **adopt the parts, not the stack.**

- Use **rustypot** as the bus layer of the Rust runtime.
- Copy **microduck's runtime pattern**: one Rust process owns the bus, a safety layer has final say, and threads share last-value
  caches. microduck shows this works with no robotics framework.
- Move training to **microduck_rl's recipe**: MuJoCo Warp on GPU + rsl_rl PPO, an identified actuator model, backlash, and ONNX
  export.
- Use **microduck-playground** as the worked example of taking that recipe to new tasks: its task-package layout, BAM friction
  randomization, ONNX policy contract, and cloud training on Hugging Face Jobs.
- Pick the GPU training framework with a short spike at the start of Stage 1: **MuJoCo Playground** (already has an SO-101 with
  system identification, a wrist-camera policy and a sim-to-real deploy path) vs **mjlab** (larger community, used by microduck).
  Both are MuJoCo Warp + rsl_rl + PyTorch. Default to Playground for the SO-101 head start (see
  [MuJoCo ecosystem](#mujoco-ecosystem-gpu-training-and-cpu-batching)).
- Use MuJoCo's built-in **`mujoco.batch`** for fast CPU work that stays on MuJoCo 3.17: a quick balancer retrain, batched-rollout
  planning baselines, and checking GPU physics against CPU physics. Do not use mjbatch (archived).

Do **not** port microduck's own runtime code: it targets a different robot and servos. Write our own runtime with the same pattern
(section 4).

### What each repo is

| Repo | What it is | Fit for us |
|---|---|---|
| [rustypot](https://github.com/pollen-robotics/rustypot) | Rust serial library for Dynamixel and Feetech servos, Python bindings (PyO3, `pip install rustypot`). Supports **STS3215** (`Sts3215PyController`, also `STS3235`, `STS3250`), sync read/write, generic register access. Releases the GIL during every serial transaction. Has a `Bus` class "designed mostly for the LeRobot library". Apache-2.0. | **High.** Same servos. The bus layer of the Rust runtime. |
| [microduck](https://github.com/pollen-robotics/microduck) | Rust runtime for a small biped (Dynamixel XL330, Rockchip RK3566), "no framework". One daemon (`robotd`) owns the bus and the 50 Hz loop. Clients send intents over JSON-RPC on Unix sockets. A safety layer has final say on joint, thermal and fall limits. Control-loop reads are last-value caches. ONNX policies are hot-swapped behind a fixed observation contract. Apache-2.0. Its architecture doc is marked draft. | **Pattern: high. Code: low.** The model for our runtime; different servos and robot. |
| [microduck_rl](https://github.com/pollen-robotics/microduck_rl) | Training on **mjlab** (MuJoCo Warp) + **rsl_rl** PPO, 4096 parallel envs on a CUDA GPU, about 1-2 h to a gait. Uses the BAM actuator model (voltage, back-EMF, friction), randomizes voltage, delay and friction, and models backlash as a passive ±1 deg hinge with the encoder read through it. Exports ONNX with the normalizer baked in. Code Apache-2.0; **meshes CC BY-NC-SA** (non-commercial). | **High for tasks 1b and 2.** Recipe and tooling, not the duck's tasks. |
| [microduck-playground](https://github.com/Vottivott/microduck-playground) | Independent continuation of microduck_rl (not an official Pollen release), based on upstream commit `d424a0c`. Same stack: mjlab 1.3.0 + MuJoCo Warp + rsl_rl, Python 3.12, BAM from Rhoban's `mjlab_frictionloss` branch. New tasks: swing pumping, **blind basketball balance** (LSTM, no ball-state input, then distillation and finetuning), running, stilts, desk and chimney climbing, long jump, backflip, self-charging docks. ONNX export with a contract module (`src/mjlab_microduck/onnx_policy_contract.py`), a robot adapter (`integrations/pollen-microduck/`), training on Hugging Face Jobs (`train --hf-jobs`). CI with CPU tests. Most results are sim-only per its README. Code Apache-2.0; **hardware files CC BY-NC-SA**. | **Medium-high.** No arm tasks, but the closest example of new, contact-heavy tasks on this stack, and a ball-balance task to compare with. |

### MuJoCo ecosystem: GPU training and CPU batching

| Project | What it is | Fit for us |
|---|---|---|
| [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (google-deepmind) | Robot environments, RL tasks and hardware workflows. **Now PyTorch on MuJoCo Warp** with rsl_rl (`rsl-rl-lib==5.4.2`); the original JAX/MJX environments stay under `rss2025`. Robots: G1, **SO-101**, Trossen WXAI, YAM. SO-101 has: hardware setup (`robots/so101/real`), leader-follower teleop with MCAP logging (`tasks/teleop/so101`), **system identification with `mujoco.sysid`** (`tasks/sysid/so101`), `SO101PickCube` and **`SO101PickCubeVision` (wrist-camera policy)**, and a deploy script with `--mode=sim` / `--mode=real` ("zero-shot sim-to-real"). Comment in the code: SO101PickCube trains with 8,192 GPU envs. Package `playground` 1.0.1, "Alpha", Python 3.12-3.13, `mujoco[sysid]>=4.0.0`, `warp-lang` 1.18.0, `mujoco_warp` from a git branch. Apache-2.0. | **High.** The only framework found with an SO-101, a wrist camera, sysid and a real deploy path already built. |
| [mjlab](https://github.com/mujocolab/mjlab) (mujocolab) | Isaac Lab-style manager-based API (`managers/`, `envs/`, `actuator/`, `sensor/`, ...) on MuJoCo Warp, with rsl_rl. Version 1.6.0; `mujoco-warp~=4.0.1`, `rsl-rl-lib==5.5.2`, `torch>=2.14.0`, Python 3.11-3.14. NVIDIA GPU needed for training. Ships Unitree G1 tasks; no arm or SO-101 tasks. Updated 2026-11-22, 3.4k stars. Apache-2.0. Paper: arXiv 2601.22074. | **High.** The base of microduck_rl and microduck-playground. An SO-101 has to be added. |
| [mujocolab, other repos](https://github.com/mujocolab) | [anymal_c_velocity](https://github.com/mujocolab/anymal_c_velocity): how to add a custom robot to mjlab (the pattern for an SO-101). [mjlab_playground](https://github.com/mujocolab/mjlab_playground): MuJoCo Playground tasks ported to mjlab. [mjviser](https://github.com/mujocolab/mjviser): web MuJoCo viewer, works with mujoco-warp. [g1_spinkick_example](https://github.com/mujocolab/g1_spinkick_example): a full mjlab task example. | **Medium.** Templates and a viewer for debugging. |
| `mujoco.batch` (MuJoCo built in) | Batched CPU simulation: C API `mjbatch.h` (`mjb_*`) plus the Python `mujoco.batch.Batch(model, nsim, nthread)`. Many sims of one model on a thread pool, GIL released, fields as `nsim x ...` NumPy arrays (`bind`), per-sim model fields (`expand`, `set_models`), `step` / `forward` / `reset` / `rollout`. No rendering; `get_model` / `get_data` give one sim for a renderer. The changelog places it in **3.17.0** (2026-10-22), the version this repo pins. | **Medium.** CPU speedup that keeps the current physics version; no camera rendering. |
| [mjbatch](https://github.com/kevinzakka/mjbatch) (kevinzakka) | The earlier library for the same idea: C++ thread pool with nanobind bindings, `bind` / `expand` / `step` / `rollout`. **Archived 2026-11-11**; its README points to MuJoCo's batch API. Pinned to `mujoco==3.14.0`. Apache-2.0. | **Low.** Archived and pinned to an older MuJoCo. Use `mujoco.batch` instead. |

Notes:
- **Moving to the GPU frameworks means MuJoCo 4.x.** Both require MuJoCo 4.0, and this repo pins 3.17.0 because "4.x changes the physics
  slightly" (`pyproject.toml`). The current weights must be re-validated on 4.x before they are compared with anything new.
- **Playground vs mjlab are close.** Same simulator, same RL library, slightly different pins. Playground gives the SO-101, sysid and
  a vision task; mjlab gives the larger community and the microduck examples. The Stage 1 spike builds the balance env in one, and
  switches only if it blocks.
- **`mujoco.sysid` overlaps with BAM.** Playground identifies the SO-101 with MuJoCo's own sysid module. Compare its result with
  BAM's STS3215 model on our Stage 0 logs, and keep the one that fits better.
- **Not read yet:** the docs sites of Playground and mjlab (fetches were blocked), so DR, delay modeling, renderer and ONNX export in
  both are unconfirmed. Not checked line by line: the 3.17.0 changelog entry for `mujoco.batch` (read only as a summary).

### Benefits for this repo

1. **One process owns both buses and the head.** This fixes the head-on-left-bus constraint. Two `run_real` processes starved each
   other before.
2. **A safety layer separate from the policies.** The temperature guard, max-dev limit and "cannot reach home" check move into the
   bus layer, so every policy goes through them: balancer, catcher, juggler, passer. Today they are inline in `run_real.py`.
3. **Swappable policies with a fixed observation contract.** The coordinator switches catch → balance → hit → receive per arm.
   This works like microduck's gait policies behind its 61-dim observation contract.
4. **About 100x more parallel sim on the GPU.** 4096 envs instead of 24. Hitting and passing need many more samples than balancing,
   so this decides whether RL is practical for tasks 1b and 2. A GPU is already in use (RTX A1000 laptop).
5. **A better servo model.** The README says soft, randomized servo gains were key to sim-to-real. An identified actuator model plus
   backlash is the next step. Backlash matters for hitting: 1-2 deg of paddle play changes where the ball goes.
6. **ONNX on the robot.** Policies run with ONNX Runtime from Rust on the Jetson. The normalizer is in the graph, so there is no
   PyTorch at run time and no normalizer mismatch.
7. **A template for adding tasks.** microduck-playground adds about ten new tasks to the same stack, as separate task modules
   registered through mjlab's `mjlab.tasks` entry point. Catch, juggle and pass can follow the same layout.
8. **A balance task to learn from.** Its basketball policy balances a ball with no ball-state input, using an LSTM. Our balancer
   gets the ball from a camera; comparing the two approaches helps when the ball is hard to see (Stage 2 onward).
9. **Training without a local GPU.** Its `--hf-jobs` launcher runs mjlab training on Hugging Face Jobs, which helps if the RTX A1000
   laptop is too slow for 4096 envs.

### Costs and caveats

- **Porting `BalanceEnv` to a GPU framework is real work.** All are MuJoCo, so the MJCF in `assets/so101/` carries over, and
  Playground's SO-101 model is a second reference. Rewards, resets, randomization and the camera pipeline have to be rewritten in
  the framework's style. Keep the current env until the port reproduces its numbers.
- **Actuator model.** [BAM](https://bam.readthedocs.io/) (Rhoban, Apache-2.0, `pip install better-actuator-models`) ships a
  pre-identified **Feetech STS3215** model and has APIs for MuJoCo CPU and mjlab. Start from it, then check it against our own
  step-response logs (`hardware/step_response.py`): our arms carry a paddle and run at kp 64.
- **Calibration mapping.** rustypot works in radians on raw registers. LeRobot's SOFollower applies the calibration JSON
  (`homing_offset`, ranges) for us. The bus layer needs the same mapping, so poses and home files stay the same.
- **Ball and paddle contacts in MuJoCo Warp** need a check: bounce height and spin must match CPU MuJoCo and the real ball before we
  trust them.
- **Licence.** Do not copy microduck_rl's meshes or microduck-playground's hardware files into this MIT repo (both non-commercial
  licences). We do not need them. Code from both is Apache-2.0.
- **Pinned versions.** microduck-playground pins `mjlab==1.3.0`, `warp-lang==1.12.0`, `torch==2.9.1` and a git branch of BAM, and
  its `pyproject.toml` comments note several dependency breakages. Pin the same way and upgrade on purpose.
- **Sim-only results.** Most microduck-playground tasks are untested on hardware per its README. Use it for code patterns, not as
  proof that a task transfers.
- **Not verified yet:** rustypot's real loop rate on our buses (its only figure is 126 → 340 Hz on a 6-motor chain after
  `sys.setswitchinterval(0.001)`), which ONNX runtime microduck uses, and the delay ranges microduck randomizes. For
  microduck-playground, no `.py` file was read yet: start with `actuator/friction_dr_bam.py` and `onnx_policy_contract.py`.

## 4. Runtime design: one Rust process, no ROS 2

### Why no ROS 2

The task is one robot, one computer and a 30 Hz loop with a tight delay budget. ROS 2 would mainly give transforms, logging, a
viewer and an easy sim swap, and each has a small Rust replacement (table below). What ROS 2 would cost here:

- a ROS distro tied to the Jetson's Ubuntu version, and system Python next to the conda Python 3.12 the robot uses now
- topic delay and jitter between nodes, inside a 133 ms budget
- a C++ ros2_control layer if we wanted its standard interfaces, or rclrs / r2r maturity checks for a Rust node
- more moving parts to debug when a run fails

microduck shows the same kind of runtime working in Rust with no framework. A thin ROS 2 bridge can be added later if users ask
for one (section 6); nothing in this design blocks it.

### What ROS 2 would have given, and the replacement

| ROS 2 feature | Replacement in the Rust runtime |
|---|---|
| TF2 + URDF + `robot_state_publisher` | Forward kinematics from the URDF with the [`k`](https://docs.rs/k) crate. The head-camera pose in each arm's frame is computed from the head joint angles cached at each frame's timestamp. |
| rosbag2 / MCAP logs | MCAP files written directly from Rust; Foxglove opens them. Replaces `logs/real_*.npz`. |
| RViz / Foxglove live view | A live viewer fed from the runtime (Rerun or Foxglove's WebSocket protocol). Pick one in Stage 0. |
| Lifecycle nodes | The coordinator's state machine per arm: idle, armed, control, hold. |
| ROS parameters | A TOML config file plus CLI flags, and a small control socket for changes while running (microduck uses JSON-RPC on a Unix socket). |
| A `mujoco_sim` node with the same topics | A `Robot` interface with two backends: real (buses + cameras) and sim (MuJoCo). |
| `camera_calibration` package | An offline OpenCV calibration script in Python. It only runs during setup. |

### Threads and data flow

```mermaid
flowchart LR
    subgraph proc[One Rust process: pingpong]
        subgraph io[Robot backend: real or sim]
            BL[Left bus thread<br/>arm 1-6 + head 7-8]
            BR[Right bus thread<br/>arm 1-6, wheels held]
            CAMS[Camera threads<br/>head + 2 wrist, timestamped]
        end
        CACHE[(Last-value caches<br/>joints with history,<br/>frames, temperatures)]
        PERC[Perception<br/>blade ball per arm,<br/>3D ball, ballistic filter]
        COORD[Coordinator<br/>ball owner, mode per arm,<br/>head aim]
        POL[Policies, ONNX<br/>balance, catch, juggle,<br/>hit, receive]
        SAFE[Safety layer<br/>limits, temperature, reach]
        LOG[MCAP log + live viewer]
    end
    BL --> CACHE
    BR --> CACHE
    CAMS --> CACHE
    CACHE --> PERC --> COORD --> POL --> SAFE
    SAFE --> BL
    SAFE --> BR
    COORD -- head goal --> SAFE
    CACHE --> LOG
    PERC --> LOG
    POL --> LOG
```

The control loop never waits on a bus or a camera: it reads the newest values from the caches. Joint history is kept for a short
window, so perception can use the head angles from the moment each frame was taken.

### Crates (one cargo workspace)

| Crate | Job |
|---|---|
| `xlerobot_bus` | rustypot on both ports, one thread each. Calibration mapping from the LeRobot JSON files. Safety layer: joint limits, max deviation from home, temperature (65 C stop), reach check, torque off on fault. Wheels held stopped. |
| `camera` | V4L2 capture with timestamps, 640x480 MJPG, buffer 2 (the settings `docs/XLEROBOT.md` found for these cameras). |
| `ball_perception` | Port of `perception/detector.py` (HSV threshold, ROI, connected components) and the estimator (ONNX), FdVel, and the head-camera 3D position. Must match the Python output on recorded frames. |
| `ballistic_tracker` | Kalman filter with gravity and optional drag; predicts where and when the ball crosses each paddle plane. |
| `kinematics` | URDF forward kinematics (`k`), camera poses, and IK for the catcher. |
| `policy_runner` | ONNX Runtime (the `ort` crate) plus a contract file per policy: inputs, scaling, action history, rate, trained delay range. Refuses a model whose contract does not match. |
| `coordinator` | State machine per arm, ball ownership, policy choice, head aim. |
| `sim_backend` | The `Robot` interface for sim. MuJoCo runs in a Python process and serves joint states, rendered camera frames and the sim clock over a Unix socket; the Rust runtime is unchanged. Direct MuJoCo bindings from Rust are an option to check later. |
| `pingpong` (binary) | Wires it together; config, control socket, MCAP logging, live viewer. |

Python stays for: training (Playground or mjlab), the current `sim/` and `perception/` training code, camera calibration, system
identification and offline analysis of MCAP logs.

### Decisions and checks

- **Port the run loop, not just the bus.** `hardware/run_real.py` also holds the start condition (ball resting near the centre),
  sag compensation, the gripper squeeze by load, the home check and the hold-and-rearm logic. All of it moves to Rust, with the
  same defaults.
- **Prove the port on the current task first.** The Rust runtime runs the existing controller and estimator (as ONNX) and must
  match the Python runtime's result before anything new is added (Stage 1).
- **The XLeRobot host/bridge** holds the serial ports. The runtime replaces it while it runs. The two never run at the same time.

## 5. Stages: sim first, hardware gate after each

```mermaid
flowchart TB
    S0[Stage 0: Measure on the robot,<br/>check Rust camera, ONNX and bus rates] --> S1S
    subgraph st1[Stage 1: Platform]
        S1S[Sim: GPU env port, STS3215 model,<br/>retrain balancer, Rust runtime on sim backend] --> G1{Hardware gate}
    end
    G1 --> S2S
    subgraph st2[Stage 2: Head camera]
        S2S[Sim: XLeRobot scene, URDF,<br/>head cam, 3D tracking] --> G2{Hardware gate}
    end
    G2 --> S3S
    subgraph st3[Stage 3: Catch and balance]
        S3S[Sim: bounce physics,<br/>catch policy] --> G3{Hardware gate}
    end
    G3 --> S4S
    subgraph st4[Stage 4: One-arm juggling]
        S4S[Sim: juggle policy] --> G4{Hardware gate}
    end
    G4 --> S5S
    subgraph st5[Stage 5: Passing]
        S5S[Sim: pass and receive] --> G5{Hardware gate}
    end
```

Every sim step has two parts. First the policy passes in the training env (Playground or mjlab). Then the same policy passes inside
the Rust runtime running against the sim backend. A gate that fails sends the work back to that stage's sim step. Use the real MCAP
logs to fix the sim, then retrain.

### Stage 0: Measure on the robot (no new behaviour)

The sim needs real numbers before it can be trusted, and the Rust runtime needs its building blocks checked on the Jetson.

- [ ] Ball restitution on the paddle rubber: drop from 20, 30 and 50 cm, film it, fit the coefficient.
- [ ] Servo step responses at kp 64 for all 5 joints, small and large steps. These logs are the data for the actuator model.
- [ ] Backlash per joint: reverse the direction slowly and measure the dead band.
- [ ] Peak paddle speed each arm can reach.
- [ ] Head camera: model, depth or not, real fps, latency (adapt `hardware/measure_latency.py`), shortest usable exposure.
- [ ] Geometry: distance and height between the two paddle centres at home, and the head camera position.
- [ ] Bus rates with `xlerobot_bench`: LeRobot SOFollower vs rustypot from Python vs rustypot from Rust, one bus and both buses plus
  head. Also loop jitter, CPU and memory.
- [ ] Rust camera capture on the Jetson: all three cameras at 30 fps together, 640x480 MJPG, with timestamps.
- [ ] ONNX Runtime from Rust on the Jetson (aarch64, CPU): the current estimator and controller, exported to ONNX, give the same
  outputs as PyTorch and run well inside one 33 ms tick.
- [ ] Pick the live viewer (Rerun or Foxglove) and check MCAP logs open in Foxglove.
- [ ] Run Playground's SO-101 sysid task on our step-response data, and compare it with BAM's STS3215 model.
- [ ] Confirm `mujoco.batch` is in 3.17.0, and time the current `BalanceEnv` physics with it vs `sim/vec_env.py` (24 workers).

**Gate:** a feasibility note. For example, a 20 cm bounce means about 0.4 s of flight, which is 12 frames at 30 fps. Do the paddle
speed and the latency fit in that? Do the Rust camera, ONNX and bus rates meet the 30 Hz loop with margin?

### Stage 1: Platform (new sim, new runtime, same task)

The task stays balancing, so any regression is due to the platform.

- **Sim**
    - Spike (about a week): build the balance env in MuJoCo Playground, starting from its SO-101 tasks; fall back to mjlab if
      Playground blocks. Re-validate the current weights on MuJoCo 4.x first.
    - Port `BalanceEnv` to the chosen framework with rsl_rl PPO. Keep the same observation, action, latency, servo randomization and
      FdVel ball noise.
    - Add the identified STS3215 actuator model and per-joint backlash from Stage 0.
    - Retrain the balancer. Export it to ONNX.
    - Build the Rust runtime for one arm (bus, wrist camera, perception port, policy runner, safety layer) and the sim backend.
    - Sim pass: at least the current 97.5% success at 10 s in the GPU env, the full camera pipeline at least 113/120, and the same
      result with the Rust runtime on the sim backend.
- **Hardware gate**
    - Extend the runtime to both arms and the head: both ports, head motors read every tick, wheels held stopped.
    - Run the existing `controller.pt` (as ONNX) on both arms with the Rust runtime. Then run the new GPU-trained balancer.
    - Pass: both arms balance at least 4 min at the same time, as now (249 s / 245 s), with no missed ticks at 30 Hz. Log it to
      MCAP.

### Stage 2: Head camera and 3D ball tracking

- **Sim**
    - Build an XLeRobot scene: two arms at the Stage 0 spacing, and the head camera on pan/tilt joints with the real camera's FOV,
      fps and latency.
    - Write the XLeRobot URDF with both paddles and the head camera, kept consistent with the MJCF.
    - Write a head-camera detector and 3D position: pixel position plus the known 40 mm size, or depth if the camera has it. Use
      forward kinematics at the frame's timestamp to put the result in each arm's frame.
    - Add the ballistic filter (Kalman with gravity) that predicts the landing point and time on each paddle plane.
    - Pan/tilt: first a fixed pose that frames both paddles plus about 40 cm of air above them. Add active tracking with a small
      dead zone only if the fixed pose loses the ball.
    - Sim pass: 3D error under 1 cm at rest, landing prediction under 2 cm for dropped and tossed balls.
- **Hardware gate**
    - Calibrate the camera intrinsics with a checkerboard (offline OpenCV script).
    - Calibrate head to arm bases with a tag on each paddle plus forward kinematics from the URDF, at several pan/tilt angles. Write
      the result into the URDF.
    - Pass: the same error limits as in sim on the real robot, and 20 hand drops plus hand tosses between paddles with the ball never
      lost.

### Stage 3: Catch and balance (task 1)

- **Sim**
    - Tune the ball and paddle contact so the sim bounce height matches the Stage 0 restitution within 10%.
    - Build a rule-based catcher first: move under the predicted landing point (IK), and lower the paddle at impact to absorb energy.
    - Then train an RL catch policy with the rule-based catcher as the baseline.
    - Fix the handover: the balancer now starts only on a ball resting within 2.5 cm of the centre (`--start-radius`, `--start-speed`).
      Retrain the balancer with a wider start range (`ball_start_radius`, `ball_start_speed`) so it takes over from a ball that is
      still rolling. The coordinator switches catch → balance.
    - Sim pass: 9 of 10 drops from 30 cm end balanced.
- **Hardware gate:** 8 of 10 drops from 30 cm end balanced, each arm.

### Stage 4: One-arm juggling

- **Sim**
    - Write a mirror-law style baseline: at impact, set the paddle angle and upward speed to return the ball to a target height over
      the centre.
    - Train an RL juggle policy in the GPU env. This is where GPU-parallel training is essential.
    - Sim pass: 50 bounces in a row with latency and servo randomization on.
- **Hardware gate:** 20 bounces in a row, each arm, with no motor over the temperature limit.

### Stage 5: Passing (task 2)

- **Sim**
    - The hitter aims the arc at the receiver's paddle. The receiver uses the Stage 3 catch or the Stage 4 hit.
    - The coordinator tracks which arm owns the ball and pre-positions the receiver from the predicted arc.
    - Order: one-way pass then catch and balance; then pass and return; then a continuous rally.
    - Sim pass: 30 passes in a row.
- **Hardware gate:** 10 passes in a row.

## 6. Open-source crates and releases

The reusable part is the measured sim-to-real loop, not ping-pong: **measure** the robot → **sim** with those numbers → **train**
→ **deploy** behind a declared observation contract → **gate** with the same test in sim and on hardware. Ping-pong is the demo
that uses every step. Each crate comes out of a stage that is already in the plan, and is released when that stage's gate passes.

### Crates and tools

| Crate / tool | Generic? | Stage | What it does | Prior art found | Novelty |
|---|---|---|---|---|---|
| `ballistic_tracker` | yes | 2 | Detections from any camera (pixel + known size, or depth) and the camera pose at the frame's timestamp → Kalman filter with gravity and optional drag → predicted crossing of any plane (a paddle, a gripper, a basket), with uncertainty. Optional gaze controller for a pan/tilt. Python bindings (PyO3). | Single-project pipelines only: [Franka ball catcher](https://kjyothiswaroop.github.io/project/franka-panda-ballcatcher), [UR ball catching](https://liushuya7.github.io/projects/ur-ball-catching), [CushionCatch](https://arxiv.org/pdf/2409.14754); simple [pan_tilt_tracker](https://github.com/michaeltobia/pan_tilt_tracker). Rust crates not searched yet. | **High** if no Rust crate exists |
| `sim_gate` | yes | 1 onward | A gate file (for example "balance ≥ 240 s, missed ticks = 0, peak temperature < 65 C") runs against the sim backend and then the robot. Reads both MCAP logs and writes a sim-vs-real report: latency, ball-estimate noise, tracking error. | none found in a broad search | **High** as a workflow |
| `policy_runner` | yes | 1 | ONNX policy plus a contract: each input's source, scale and units, action history, rate, trained delay range. Builds the observation, refuses a model whose contract does not match, and reports data later than the trained delay. | [Exploy](https://pages.rai-inst.com/exploy/getting_started.html) (RAI Institute) bundles observation building in ONNX; [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller) keeps joint order in ONNX metadata; [microduck-playground](https://github.com/Vottivott/microduck-playground) has an ONNX policy contract module; [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) has an SO-101 sim/real deploy script | Low alone: follow Exploy's ideas, keep it small |
| `xlerobot_bus` | mostly | 1 | One owner for mixed devices on one bus (arm + head, arm + wheels), calibration mapping, safety layer for every policy, rustypot. Python bindings so LeRobot users can use it. | [rustypot](https://github.com/pollen-robotics/rustypot) itself (the layer below); ROS drivers exist ([feetech_ros2_driver](https://index.ros.org/p/feetech_ros2_driver/github-JafarAbdi-feetech_ros2_driver), [sts_hardware_interface](https://deepwiki.com/adityakamath/sts_hardware_interface), [so101_hardware](https://gitcode.com/openeuler/IB_Robot/tree/master/src/so101_hardware)) but not for this use | Medium: the mixed-device bus and the safety layer |
| `xlerobot_bench` | mostly | 0-1 | Bus rate, control-loop jitter, CPU and memory on the Jetson: LeRobot Python loop vs rustypot from Python vs Rust. | none checked | Low; supplies the numbers behind the runtime choice |
| `servo_sysid` (Python) | yes | 0-1 | Runs standard servo tests on the arm (steps, chirps, slow reversals for backlash, holding under load for heat), fits delay, gains, friction and backlash, writes MuJoCo actuator parameters and DR ranges. | [BAM](https://bam.readthedocs.io/) ships an STS3215 model; [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) has an SO-101 sysid task on `mujoco.sysid` | **Low-medium**: build on `mujoco.sysid` or BAM; new parts are backlash, delay and DR ranges from the assembled arm |
| `xlerobot_description` | no | 2 | URDF of XLeRobot with both paddles and the head camera, plus the calibrated head-to-arm transforms. | none checked | XLeRobot-specific |
| `pingpong` | no | 1-5 | The runtime binary, configs, gate files and policies for the tasks in this plan. | n/a | Demo |

Names are working names. Check crates.io and PyPI for clashes before the first release.

### Rules that keep the crates reusable

- **No ping-pong words in generic crates.** The tracker says "object", "plane" and "crossing", not "ball" and "paddle".
- **Each generic crate works without the others.** `ballistic_tracker` needs only detections and camera poses. `sim_gate` needs only
  MCAP logs and a gate file.
- **Standard formats at the edges:** MCAP for logs, URDF for the robot, ONNX for policies, TOML for config.
- **Python bindings for the generic crates,** so LeRobot users can use them without writing Rust.
- **The training code stays separate.** `policy_runner` takes any ONNX file plus a contract, from Playground, mjlab, Isaac Lab or our
  current PPO.
- **A ROS 2 bridge only on request.** If users ask, a thin node can republish joint states, ball estimates and predictions. It is not
  part of this plan.
- **Each release ships with real data:** MCAP logs of the gate runs and the `servo_sysid` measurements, so others can check the
  sim-to-real claims.

### Release order

| Release | Gate that releases it | Who it helps |
|---|---|---|
| `servo_sysid` + STS3215 measurements, `xlerobot_bench` + its results | Stage 0 / Stage 1 sim | Every SO-101 and STS3215 user training in sim |
| `policy_runner`, `sim_gate`, `xlerobot_bus` | Stage 1 hardware | Anyone deploying RL policies on low-cost servo arms; XLeRobot users |
| `ballistic_tracker`, `xlerobot_description` | Stage 2 hardware | Catching, throwing, juggling and sports-robot projects; XLeRobot head-camera users |
| Bounce, juggle and pass envs, policies and MCAP logs | Stages 3-5 hardware | RL and sim-to-real researchers |

The LeRobot and XLeRobot community mostly works without ROS, so plain Rust crates with Python bindings reach it directly. Prior art
was checked with broad web searches on 2026-11-19 (ROS-focused); search crates.io and GitHub for Rust equivalents before committing
to `ballistic_tracker` and `sim_gate`.

## 7. Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Head camera at 30 fps with about 100 ms latency | Limits bounce height and pass speed | Start with low, slow arcs. A 60-120 fps head camera is the most effective hardware upgrade. |
| Porting `run_real.py` to Rust changes behaviour | Balancing gets worse for reasons unrelated to the new tasks | Stage 1 gate: same task, same numbers as the Python runtime. Compare perception outputs frame by frame on recorded video. |
| Rust camera or ONNX Runtime problems on the Jetson (aarch64) | Runtime blocked | Check both in Stage 0. Fallback: keep perception in Python and talk to the Rust bus process over a Unix socket. |
| Building our own logging, viewer and config instead of ROS tools | Time spent on tooling | Use existing formats and tools (MCAP, Foxglove or Rerun, TOML); write only the glue. |
| Servo speed and heat | Hits too slow, or a motor cuts out (71 C seen) | Temperature guard in the bus layer's safety checks, short runs, torque off between runs. |
| White ball in a wide head-camera view | False detections (walls, skin, printed parts) | Switch to an orange ball for head tracking. |
| Head-to-arm calibration error | 1-2 deg is about 1 cm at 50 cm, enough to miss a pass | Check it with the paddle tags at the start of each session. |
| GPU env port (and MuJoCo 4.x) does not match the current sim | Lost time, regressions | Stage 1 passes only on the same task and the same numbers as now. |
| Gear backlash | Paddle angle error at impact | Model it in sim (Stage 1), measure it in Stage 0. |

## 8. Open questions

- [ ] Which head camera is it, does it give depth, and at what fps?
- [ ] Task 1: is it "ball dropped onto the paddle, then catch and balance", or "the arm bounces it on purpose, then catches it"?
- [ ] Is one-arm juggling (Stage 4) in scope as the step before passing?
- [ ] Can we switch to an orange ball?
- [ ] Does BAM's STS3215 model or Playground's `mujoco.sysid` result match our arms with the paddle at kp 64, or do we re-identify?
- [ ] Training framework: MuJoCo Playground or mjlab (decided by the Stage 1 spike)?
- [ ] Live viewer: Rerun or Foxglove?

## Sources

- [rustypot](https://github.com/pollen-robotics/rustypot) (README, branch `develop`)
- [microduck](https://github.com/pollen-robotics/microduck) (README and architecture doc, branch `main`)
- [microduck_rl](https://github.com/pollen-robotics/microduck_rl) (README, branch `develop`)
- [microduck-playground](https://github.com/Vottivott/microduck-playground) (README, `pyproject.toml`, `src/mjlab_microduck/` listing, branch `main`, read 2026-11-22)
- [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground) (README, `pyproject.toml`, `robots/` and `rl/` listings, read 2026-11-22)
- [mjlab](https://github.com/mujocolab/mjlab) (README, `pyproject.toml`, `src/mjlab/` listing) and the [mujocolab](https://github.com/mujocolab) org repos, read 2026-11-22
- MuJoCo batch API: [commit c00ed81](https://github.com/google-deepmind/mujoco/commit/c00ed815386eb2690c8be28855c45ea4d683e6c4), [changelog](https://mujoco.readthedocs.io/en/latest/changelog.html), [Python docs](https://mujoco.readthedocs.io/en/latest/python.html)
- [mjbatch](https://github.com/kevinzakka/mjbatch) (README, `pyproject.toml`, `batch.h`, read 2026-11-22)
- [`k` crate](https://docs.rs/k) (kinematics and URDF loader)
- This repo: `README.md`, `docs/XLEROBOT.md`, `hardware/xlerobot.py`, `sim/env.py`, `hardware/run_real.py`, `perception/detector.py`
- Prior art for section 6 (web search, 2026-11-19):
  [Franka ball catcher](https://kjyothiswaroop.github.io/project/franka-panda-ballcatcher),
  [UR ball catching](https://liushuya7.github.io/projects/ur-ball-catching),
  [CushionCatch](https://arxiv.org/pdf/2409.14754),
  [pan_tilt_tracker](https://github.com/michaeltobia/pan_tilt_tracker),
  [BAM](https://bam.readthedocs.io/),
  [Exploy](https://pages.rai-inst.com/exploy/getting_started.html),
  [motion_tracking_controller](https://github.com/HybridRobotics/motion_tracking_controller),
  [feetech_ros2_driver](https://index.ros.org/p/feetech_ros2_driver/github-JafarAbdi-feetech_ros2_driver),
  [sts_hardware_interface](https://deepwiki.com/adityakamath/sts_hardware_interface),
  [so101_hardware](https://gitcode.com/openeuler/IB_Robot/tree/master/src/so101_hardware)
