# mycobot450_isaaclab

Isaac Lab tasks for the MyCobot Pro 450 with an F100 gripper.

- [Reach](#reach) tracks the pose of the gripper mount and supports deployment with pymycobot.
- [Lift-State](#lift-state) learns a grasp from simulated demonstrations, carries the cube to a target and holds it there.

## Installation

Requires Python 3.12, uv, Git LFS, and an NVIDIA GPU supported by Isaac Sim 6.2.0.
Use Isaac Lab's `release/3.0.0` source branch in a sibling `IsaacLab` directory,
as configured in [pyproject.toml](pyproject.toml). Run the following commands
from the `mycobot450_isaaclab` directory. If the matching Isaac Lab checkout
already exists at `../IsaacLab`, skip the `git clone` command.

```bash
git lfs install
git clone --branch release/3.0.0 --single-branch https://github.com/isaac-sim/IsaacLab.git ../IsaacLab
git -C ../IsaacLab lfs pull
git lfs pull
uv sync --locked --extra isaacsim
```

`uv sync` installs the local Isaac Lab packages and this project into this
project's `.venv`; a separate Isaac Lab environment is not required.

If installation or training reports:

```text
error: The lockfile at `uv.lock` needs to be updated, but `--locked` was
       provided.
```

The local Isaac Lab checkout or dependency configuration no longer matches
`uv.lock`. To use the current checkout, update the lockfile from the project
directory, sync the environment, and then rerun the original command:

```bash
uv lock
uv sync --locked --extra isaacsim
```

## Reach

The policy tracks `f100_base_link` with 43 observations and 6 actions at 30 Hz;
physics runs at 120 Hz. Deployment uses host CPU inference, with measured robot
motion displayed in Isaac Sim.

### Training and export

Use a new output directory for each experiment. The default command runs all
three PPO stages with 2048 environments and seed 42: 600 base updates, 1000
mixed-orientation updates, then 200 transfer updates.

After mixed training, the script evaluates the last three checkpoints on fixed
and switching goals and passes the selected checkpoint to transfer. Transfer
keeps its policy and optimizer; resets have a 25% chance of using a previously
reached state when one is available. The output directory contains the final
`model_final.pt`, matching `params/`, and a `training.json` record of the stages
and checkpoint selection.

```bash
uv run --locked --extra isaacsim python scripts/reach_train.py \
  --output_dir outputs/reach/tutorial/run \
  --viz kit
```

Evaluate and export the final checkpoint:

```bash
uv run --locked --extra isaacsim python scripts/reach_evaluate.py \
  --checkpoint outputs/reach/tutorial/run/model_final.pt \
  --num_envs 128 --rounds 4 --eval_seed 2026 \
  --export_dir outputs/reach/tutorial/run/exported \
  --output outputs/reach/tutorial/run/evaluation.json \
  physics=isaacsim_physx
```

```bash
uv run --script src/mycobot450_isaaclab/utils/export_reach.py \
  --checkpoint outputs/reach/tutorial/run/model_final.pt \
  --policy outputs/reach/tutorial/run/exported/policy.pt \
  --output outputs/reach/tutorial/run/bundle
```

Exports include `policy.pt` and `policy.onnx`. Deployment uses the TorchScript
`bundle/policy.pt` and its `contract.json`.

### Hardware settings and goals

Generate the same settings for simulation and deployment. These commands create
files only; they do not connect to the robot. Existing files are not overwritten.

```bash
uv run --script src/mycobot450_isaaclab/utils/deploy.py init-config \
  --bundle outputs/reach/tutorial/run/bundle \
  --profile streaming \
  --home-motion-workspace 0.05 0.20 -0.10 0 0.30 0.68 \
  --output outputs/reach/tutorial/run/hardware.json
```

```bash
uv run --script src/mycobot450_isaaclab/utils/deploy.py sample-goals \
  --bundle outputs/reach/tutorial/run/bundle \
  --sampler default --seed 2026 --count 24 --interval 22 \
  --motion-workspace 0.08 0.41 -0.23 0.28 0.18 0.54 \
  --transition-after 3 \
  --output outputs/reach/tutorial/run/goals.json
```

The streaming profile uses SDK speed 15, action gain 0.25, a 0.1 rad target-lead
limit, and motion guards. The policy and command rate remain 30 Hz at time scale
1. Standard joint mapping needs no manual calibration flag.

Goals use the four training orientation families and the full sampling range:
X=0.12–0.35 m, Y=−0.20–0.20 m, Z=0.20–0.46 m relative to `base_link`.
The fixed seed generates 24 targets. Home at both ends and one Cartesian
transition between original goals 3 and 4 make 27 segments of 22 seconds.
The transition is tracked by the policy; its witness joints are not sent as a
motion command.

Before real motion, confirm clearance for the separate motion bounds:
X=0.08–0.41 m, Y=−0.23–0.28 m, Z=0.18–0.54 m. The extra homing-only box is
X=0.05–0.20 m, Y=−0.10–0 m, Z=0.30–0.68 m. These checks cover the gripper
mounting frame; the links, gripper and cables also need clearance. Different
hardware settings, spaces, or models require another validation run.

### Simulation

Load the same hardware configuration used for deployment:

```bash
uv run --locked --extra isaacsim python scripts/reach_play.py \
  --policy outputs/reach/tutorial/run/bundle/policy.pt \
  --goal-plan outputs/reach/tutorial/run/goals.json \
  --hardware-config outputs/reach/tutorial/run/hardware.json \
  --time-scale 1 --target-update-decimation 4 \
  --velocity-source finite_difference \
  --steps 17820 --viz kit \
  physics=isaacsim_physx
```

Wait for all 27 segments (594 simulated seconds) and
`Goal-plan validation passed: True`. Ctrl+C stops early and leaves validation
incomplete. Reports are saved to `outputs/reach/simulation/<timestamp>/report.json`.
Do not proceed to real motion after a failed validation.

### Real robot

Real-robot execution is paused while recurring `3-07-*` end-reception faults
are investigated. Do not run Terminal B below until the cause is resolved and
the affected setup passes validation again.

Power on the robot, start its control service, and select position mode. The F100
must be empty. Confirm the motion and homing clearance above, remain beside the
robot, and keep the emergency stop available.

**Terminal A — measured-state viewer:**

```bash
uv run --locked --extra isaacsim --with pymycobot==4.0.7 \
  python scripts/reach_live.py \
  --ip 192.168.0.232 --robot-port 4500 \
  --bundle outputs/reach/tutorial/run/bundle \
  --hardware-config outputs/reach/tutorial/run/hardware.json \
  --port 14550 \
  physics=isaacsim_physx
```

Wait for `SNAPSHOT`. The viewer reads the robot once, closes its robot connection,
then displays feedback from deployment. It sends no motion commands.

**Terminal B — home and run (real motion):**

Open another terminal in the project directory. Use the same robot IP in both
terminals.

```bash
uv run --script src/mycobot450_isaaclab/utils/deploy.py run \
  --bundle outputs/reach/tutorial/run/bundle \
  --hardware-config outputs/reach/tutorial/run/hardware.json \
  --goal-plan outputs/reach/tutorial/run/goals.json \
  --ip 192.168.0.232 --port 4500 \
  --continuous --execute --response-trial --allow-goal-jumps \
  --home --home-speed 10 --open-gripper \
  --command-hz 30 --time-scale 1 --duration 0 \
  --telemetry-port 14550
```

The robot opens the gripper if needed, homes at SDK speed 10, then runs the
policy at 30 Hz with SDK speed 15. Homing failure prevents policy execution.
`--response-trial` enables supervised validation with motion guards; it does
not mark the hardware as verified.

The first goal holds the home pose for 22 seconds. All 27 segments then repeat
every 594 seconds until Ctrl+C, a guard trigger, or a fault. This is a fixed,
repeatable plan; the targets are not resampled each cycle. Terminal A should
show `LIVE` with measured joint motion and the current goal.

Press Ctrl+C in **Terminal B** first. Wait for `stop_acknowledged: true` and
`post_stop_stationary: true`, then close Terminal A. Closing the viewer alone
does not stop the robot. Logs and the final report are created automatically
under `outputs/reach/deploy/<timestamp>/`.

## Lift-State

The task is complete when the yellow cube reaches the green target and stays there for 2 seconds.
After [installation](#installation), open Bash in the project checkout and use the same terminal
for all steps. Each run starts in a new empty `$RUN` directory. Keep that variable and directory
location unchanged. Training, playback and model loading use this run's files. You do not need
another station's `outputs/`.

Steps 1–5 collect demonstrations, train and test the policy in simulation. Steps 6–8 verify
the results, build a wrist preview and load it offline. **The public checkout includes no
device profiles. Physical grasping requires separate hardware parameters and on-site
acceptance.** None of the Lift commands below connect to the robot. Stop at the first
failed check. Press Ctrl+C to cancel. Step 5 needs a desktop display. The settings below
limit remote metadata waits and numerical library threads on machines with the standard
Isaac Sim scene assets already cached. On first launch, review the Isaac Sim license
prompt before proceeding.

### 1. Collect demonstrations

A scripted expert controls the arm and gripper in 16 simulated environments and saves successful
trajectories to `$RUN/expert/demos.pt`. Each run gets a fresh directory. Keep the printed path
to find the model and evaluation results later.

```bash
cd "$(git rev-parse --show-toplevel)"
export OMNICLIENT_HTTP_TIMEOUT=1 OMNICLIENT_HTTP_RETRIES=0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p outputs/lift
RUN=$(mktemp -d "$PWD/outputs/lift/tutorial.XXXXXX")
echo "$RUN"

uv run --locked --extra isaacsim python scripts/lift_state.py expert \
  --scene-profile yellow_cube_hold_v1 --expert-force-hold --expert-adaptive-carry \
  --finite-difference-velocity --compensated-arm --sdk-gripper-span 70 \
  --num-envs 16 --steps 900 --seed 71 --output "$RUN/expert" physics=isaacsim_physx
```

### 2. Train the grasp policy

Train from random weights on the demonstrations from step 1. The 80 epochs of behavior cloning
produce a training checkpoint at `$RUN/train/behavior_cloning.pt` and export the grasp policy to
`$RUN/train/exported/`.

```bash
uv run --locked --extra isaacsim python scripts/lift_state.py train \
  --scene-profile yellow_cube_hold_v1 --demonstrations "$RUN/expert/demos.pt" \
  --bc-only --bc-epochs 80 --grasp-actor --canonical-cube-quaternion \
  --finite-difference-velocity --compensated-arm --sdk-gripper-span 70 \
  --num-envs 16 --seed 72 --output "$RUN/train" physics=isaacsim_physx
```

### 3. Export the full Lift policy

Combine the learned grasp with a kinematic carry controller. As the cube center rises through
0.04–0.06 m in the robot base frame, control passes smoothly to the carry controller, which
maintains the gripper opening during transport.

```bash
uv run --locked --extra isaacsim python -m mycobot450_isaaclab.utils.lift_kinematics \
  --bundle "$RUN/train/exported" --orientation free --handoff 0.04 0.06 \
  --carry-opening 0.05714285714285714 --carry-gain 0.25 \
  --scene-profile yellow_cube_hold_v1 --output "$RUN/bundle"
```

Use **`$RUN/bundle/policy.pt`** for playback and keep its matching `contract.json` alongside it.
This TorchScript model covers grasp, lift, transport and hold.

### 4. Validate in Isaac Sim

Run the exported model at 30 Hz on one episode in each of 16 environments, using a different seed
from collection and training.

```bash
uv run --locked --extra isaacsim python scripts/lift_state.py play \
  --policy "$RUN/bundle/policy.pt" --control-hz 30 --num-envs 16 \
  --episodes-per-env 1 --steps 1800 --seed 2027 \
  --output "$RUN/eval" physics=isaacsim_physx
```

The run ends when all 16 episodes finish or the 1,800-step limit is reached. In
`$RUN/eval/result.json`, check for `evaluation_complete: true`, `episodes: 16` and
`successes: 16`. The four counts in `completed_episode_grasp_lift_target_hold` show how many
episodes reached each milestone in order.

### 5. Play one complete episode

Open the Isaac Sim viewer to play the policy from step 3.

```bash
uv run --locked --extra isaacsim python scripts/lift_state.py play \
  --policy "$RUN/bundle/policy.pt" --control-hz 30 --num-envs 1 \
  --episodes-per-env 1 --steps 1800 --seed 2027 --real-time --viz kit --snapshot \
  --output "$RUN/view" physics=isaacsim_physx
```

Watch the F100 pick up the cube and hold it at the green target. The viewer exits at the end of
the episode. The report and an initial scene image are saved under `$RUN/view/`.

### 6. Check the simulation results

This offline check matches the exported policy to the training run and both playback reports.
Look for `eval 16/16` and `view 1/1`. A camera and a robot are unnecessary for this check.

```bash
uv run --locked --extra isaacsim python scripts/lift_wrist_setup.py --run "$RUN" check
```

### 7. Build and test the wrist preview

Use the policy from step 3 and nominal table geometry to build a simulation-only `FixedTable`
model. Keep `$RUN/wrist/preview/policy.pt` and `contract.json` together. Run two episodes in
each of 32 environments.

```bash
uv run --locked --extra isaacsim python scripts/lift_wrist_setup.py --run "$RUN" preview

uv run --locked --extra isaacsim python scripts/lift_state.py play \
  --policy "$RUN/wrist/preview/policy.pt" --control-hz 30 --num-envs 32 \
  --episodes-per-env 2 --steps 6000 --seed 2027 \
  --output "$RUN/wrist/preview64" physics=isaacsim_physx
```

Check `$RUN/wrist/preview64/result.json`. All 64 episodes must finish at 30 Hz without
expert assistance. At least 58 must end in a successful hold.

### 8. Load the model offline

Keep both `--run` and `--inspect`. The legacy station entry can open the gripper and
start an automatic return when local station files are present.

```bash
uv run --locked --extra isaacsim python scripts/lift_wrist_manual.py --run "$RUN" --inspect
```

The command checks the model hash, parent policy and episode results. Look for the preview path,
`successful holds`, `Simulation preview only` and `motion_commands=0`. It exits without
connecting to the arm or camera. This completes the public workflow.

#### Requirements for physical grasping

**Physical grasping is on hold pending on-site acceptance.** The preview cannot authorize motion.
A hardware deployment requires two separately supplied files for the specific assembly in
`src/mycobot450_isaaclab/assets/data/lift/`. Keep both local.

- `pro450_f100_11.json` contains the verified camera, Pro 450 and F100 profile.
- `pro450_11_response.json.gz` contains the matching arm response recordings.

The current code checks a specific profile by hash, camera serial and intrinsics, firmware,
encoder references and F100 settings. A different device or a remounted camera requires
a separately verified profile and matching software. The public workflow requires no
hand-eye calibration.

The reference assembly uses the 0.1.5 wrist bracket (`models/CameraBracket.step`), a D435i
on the F100 backplate at 11° pitch and 0° yaw, and a 30 mm cube with a 22 mm ArUco
`DICT_4X4_50` marker (ID 3) on top. Site acceptance includes checking Link3 and Link6
clearance, cable routing, empty-gripper feedback, the observation pose, and a supervised
grasp with the emergency stop attended. The arm must stop and hold the cube at the target
for 2 seconds with the F100 closed.
