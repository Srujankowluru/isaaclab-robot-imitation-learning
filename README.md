# isaaclab-robot-imitation-learning

A small, reproducible imitation-learning pipeline for a simulated Franka arm:

**Isaac Sim / Isaac Lab simulation → demonstration collection → LeRobot dataset → ACT training → policy evaluation**

| Stage | Implementation | Runs without Isaac Sim? |
|---|---|---|
| Simulation | Isaac Lab 3.0 task `IsaacContrib-Lift-Cube-Franka-IK-Abs` + one fixed RGB camera | no |
| Demo collection | scripted task-space state machine (from Isaac Lab's `lift_cube_sm.py`), or Isaac Lab's `record_demos.py` for human teleop | no |
| Dataset | raw Isaac Lab-style HDF5 → LeRobot v3.0 dataset (`lerobot==0.7.0`), split, validation, plots | yes |
| Policy | LeRobot's maintained **ACT** (`lerobot.policies.act`), PyTorch | yes |
| Evaluation | val loss, action-chunk error vs baseline, trajectory comparison; closed-loop success rate in sim | offline: yes / closed-loop: measured for the lift policies |

Current state (details in [STATUS.md](STATUS.md)): Isaac Sim 6.2 and Isaac Lab 3.0 are installed in `env_isaaclab/` on this machine. The GPU is an 8 GB laptop RTX, below Isaac Sim's 16 GB minimum, and the single-environment lift scene still ran. Demonstrations collected here are **scripted**, not human teleoperation.

Three data sources are labelled everywhere:

* **Scripted Franka lift** (`sim_lift_*`) — 20 successful episodes, 1,993 frames at 50 Hz, collected by the state machine in this repo.
* **NVIDIA human teleop demos** — 10 successful human demonstrations of Franka cube stacking published by NVIDIA. Genuine simulator demonstrations, **not collected by this project**, and state-only.
* **SYNTHETIC** kinematic trajectories (`dataset/synthetic_data.py`) with toy images. Pipeline tests only. They are not robot demonstrations.

Closed-loop cube lift in simulation (cube held ≥ 0.10 m above its spawn height for 10 steps): state policy **10/10**, vision policy **9/10**. An earlier vision policy that predicted an absolute end-effector pose scored **0/10**. Offline loss is not the success rate; both are reported separately below.

## Layout

```
configs/simulation.yaml      task id, camera, recorded keys, collection settings
configs/training.yaml        dataset profiles (one per data source), ACT + training hyper-parameters
simulation/environment_config.py   builds the Isaac Lab env cfg (+ camera), reads per-step observations
simulation/launch_simulation.py    smoke test / closed-loop ACT rollout -> success rate
simulation/collect_demonstrations.py  scripted demos -> data/raw/*.hdf5
dataset/demo_io.py           raw HDF5 interface shared by all data sources (with provenance flags)
dataset/synthetic_data.py    SYNTHETIC test data generator
dataset/process_dataset.py   HDF5 -> LeRobot dataset, provenance.json, split.json, episode loading
dataset/validate_dataset.py  consistency / missing-value / dimension checks
dataset/visualize_dataset.py trajectory plots, example observation images
policy/act_model.py          ACT config from dataset features, checkpoint save/load
policy/train.py              training loop, train/val loss tracking, checkpoints
policy/evaluate.py           offline metrics + figures (+ rollout results if they exist)
policy/inference.py          checkpoint -> action for raw observations (used by sim rollout)
tests/                       unit tests (no simulator needed)
outputs/{figures,metrics}    committed results; outputs/checkpoints is git-ignored
```

## Quick start (offline, no simulator)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install uv && uv pip install -r requirements.txt
export -n PYTHONPATH; unset PYTHONPATH          # only if ROS 2 is sourced in this shell

python -m pytest tests -q                       # 19 pass; the Isaac Lab config test skips without Isaac Lab

# NVIDIA human teleop demos (public download, ~3 MB)
mkdir -p data/raw && curl -L -o data/raw/nvidia_franka_stack_human_demos.hdf5 \
  https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5
python dataset/process_dataset.py   --profile nvidia_stack_human --overwrite
python dataset/validate_dataset.py  --profile nvidia_stack_human
python dataset/visualize_dataset.py --profile nvidia_stack_human
python policy/train.py              --profile nvidia_stack_human      # ~70 s on an RTX laptop GPU
python policy/evaluate.py           --profile nvidia_stack_human

# SYNTHETIC image pipeline check
python dataset/synthetic_data.py --episodes 20
python dataset/process_dataset.py   --profile synthetic_lift --overwrite
python dataset/validate_dataset.py  --profile synthetic_lift
python dataset/visualize_dataset.py --profile synthetic_lift
python policy/train.py              --profile synthetic_lift
python policy/evaluate.py           --profile synthetic_lift
```

Simulator workflow (after installing Isaac Sim + Isaac Lab): see INSTALLATION.md → "Then run".

## Dataset format

**Raw demonstrations** (`data/raw/*.hdf5`, Isaac Lab recorder layout, `dataset/demo_io.py`):

```
/data                     attrs: source, synthetic, task, fps, env_args
/data/demo_<i>            attrs: num_samples, success, termination
/data/demo_<i>/actions    (T, A) float32
/data/demo_<i>/obs/<key>  (T, ...) float32  | cameras: (T, H, W, 3) uint8
```

`source` ∈ `isaaclab_scripted`, `isaaclab_teleop`, `nvidia_isaaclab_human`, `synthetic`.

Keys recorded by `simulation/collect_demonstrations.py` (Lift, 50 Hz): `joint_pos (9)`, `joint_vel (9)`,
`eef_pos (3)`, `eef_quat (4, xyzw)`, `object_pos (3)`, `target_pos (3)`, `table_cam (128x128x3)`;
action = IK-Abs `[ee_pos(3), ee_quat_xyzw(4), gripper(1: +1 open / -1 close)]`.

NVIDIA stack demos (20 Hz): `joint_pos`, `joint_vel`, `eef_pos`, `eef_quat`, `gripper_pos (2)`,
`cube_positions (9)`, ...; action = IK-Rel `[d_pos(3), d_rot(3), gripper(1)]`.

**LeRobot dataset** (`data/lerobot/<profile>/`, codebase v3.0, images stored as PNG, no video):

| feature | content |
|---|---|
| `observation.state` | concat of the profile's `state_keys` |
| `observation.environment_state` | concat of `env_state_keys` (object / cube positions) |
| `observation.images.<cam>` | RGB `(H, W, 3)` uint8 (if the profile has `image_keys`) |
| `action` | raw action |

Plus `provenance.json` (source, synthetic flag, raw file, keys) and `split.json` (train/val episode ids,
seeded, 80/20) in the dataset root.

## ACT configuration

LeRobot `ACTPolicy` with `chunk_size = n_action_steps = 20`, `dim_model 256`, 4 encoder / 1 decoder
layers, CVAE (`latent_dim 32`, `kl_weight 10`), ResNet-18 image backbone (trained from scratch by
default; set `pretrained_backbone_weights` to use ImageNet weights), AdamW (lr 1e-4, backbone 1e-5).
7.4 M parameters for the state-only profile. Normalisation: mean/std from the LeRobot dataset stats.

Validation loss is the L1 chunk loss in **eval mode** (latent = 0, no access to target actions). The
training L1 shown in the logs uses the VAE posterior, so `train_eval_l1` is also logged for a fair
train/val comparison.

## Screenshots

Simulator captures and plots from this repo. The NVIDIA and synthetic figures are separate and are labelled in the filenames.

![Franka camera, smoke test](screenshots/franka_smoke_camera.png)

One 128×128 RGB frame from the fixed table camera during the smoke test.

![closed-loop lift](screenshots/franka_lift_success.png)

Viewport frame saved by `simulation/launch_simulation.py` when a rollout met the lift criterion. The frames `screenshots/franka_lift_0015.png` through `franka_lift_0075.png` are earlier steps of that showcase. This is Isaac Sim, not a physical robot, and the policy that produced it is the closed-loop rollout, not a teleoperated demonstration.

![scripted observations](screenshots/scripted_observations.png)

![scripted demonstration](screenshots/scripted_demonstration.png)

![state policy loss](screenshots/training_loss_state.png)

![vision policy loss](screenshots/training_loss_vision.png)

![state evaluation](screenshots/evaluation_state.png)

![vision evaluation](screenshots/evaluation_vision.png)

The absolute-pose vision run that scored 0/10 is `screenshots/evaluation_scripted_absolute.png`.

## Results

Numbers are from `outputs/metrics/`. Demonstrations for the lift policies are the same 20 scripted episodes (16 train / 4 val).

| Profile | What it predicts | Closed-loop lift | Open-loop chunk MAE | Best checkpoint |
|---|---|---|---|---|
| `sim_lift_state` | end-effector pose, fingers, cube position; xy is an offset from the cube | **10/10** | 0.0049 | step 2750 |
| `sim_lift_vision` | the same labels plus the 128×128 table camera | **9/10** | 0.0083 | step 1500 |
| `sim_lift_scripted` | absolute pose from the image (earlier representation) | **0/10** | 0.032 | step 750 |

The object-relative change is in `dataset/process_dataset.py`. For `sim_lift_state` and `sim_lift_vision`, the xy command stored for training is the end-effector target minus the measured cube xy (`action_xy_relative_to: object_pos`). At rollout, `policy/inference.py` adds the measured cube xy back, so the simulator still receives an absolute IK target. An absolute xy target copied from the demonstration drifts onto the wrong place once the hand leaves the demonstrated path. The image cannot choose a different cube, because the horizontal target is still the measured cube position. After the fingers close, the training label is a vertical lift rather than a sideways sweep toward the goal xy.

`nvidia_stack_human` and `synthetic_lift` have offline metrics only. They were not rolled out in this scene. The NVIDIA set is someone else's human teleoperation. The synthetic set is not a robot demonstration.

## Licensing notes

MIT (`LICENSE`) for this repository's code. The NVIDIA demonstration file and Isaac Sim assets are downloaded from NVIDIA at run time and are not redistributed here. Isaac Sim requires acceptance of the NVIDIA Omniverse EULA.

Further notes: [docs/architecture.md](docs/architecture.md), [docs/implementation.md](docs/implementation.md), [docs/limitations.md](docs/limitations.md).
