# STATUS

Last updated: 2026-11-15, after the camera-input lift policy succeeded in closed loop (9/10).
All numbers below come from files in `outputs/metrics/`.

## COMPLETED

- Environment inspection: Ubuntu 24.04.5, Python 3.12.3, GLIBC 2.39, Intel Core Ultra 9 285H (16 threads),
  62 GB RAM, 686 GB free disk, **NVIDIA RTX PRO 2000 Blackwell Laptop GPU, 8 GB VRAM, compute 12.0,
  driver 595.99.02, CUDA 13.2 (driver API)**; no system CUDA toolkit (`nvcc`) - not needed.
- Version selection from official Isaac Lab sources: **Isaac Lab v3.0.0 ↔ Isaac Sim 6.2, Python 3.12**.
- Task selection, verified in Isaac Lab v3.0.0 source: `IsaacContrib-Lift-Cube-Franka-IK-Abs`
  (Franka, table, cube, IK absolute pose action, 50 Hz) + one fixed 128x128 RGB camera (pose copied from
  the official visuomotor stacking task).
- Kit-less Isaac Lab 3.0 (no Isaac Sim, no EULA) installed in an isolated `env_isaaclab/`;
  `isaaclab`, `isaaclab_tasks` import, the task is registered, and `simulation/environment_config.make_env_cfg`
  builds a valid env config with the camera (`tests/test_isaaclab_env_config.py` passes there).
  Simulator scripts' CLIs parse with the real Isaac Lab launcher.
- Isaac Sim 6.2 installed into `env_isaaclab` (`isaacsim[all,extscache]==6.2.0.0`). First launch accepted the
  NVIDIA Omniverse EULA non-interactively (`OMNI_KIT_ACCEPT_EULA=YES`), which is the documented path.
- Smoke test passed: 30 steps, observation shapes match the config, camera frame saved
  (`outputs/figures/sim_smoke_camera.png`).
- Scripted demonstrations collected: **20 successful episodes, 1993 frames**
  (`data/raw/sim_lift_scripted_demos.hdf5`).
- Closed-loop lift: `sim_lift_state` lifted the cube on **10/10** episodes.
  `sim_lift_vision` (same policy plus the table camera) lifted it on **9/10**.
  The cube had to stay ≥ 0.10 m above its spawn height for 10 steps. A swapped or black image
  does not move the command: the horizontal target is still the measured cube position.
- Raw demo interface with provenance flags (`dataset/demo_io.py`), SYNTHETIC generator, HDF5 → LeRobot v3.0
  conversion, train/val split, validation, visualization, image export.
- ACT training / evaluation / inference with LeRobot 0.7.0's maintained `ACTPolicy`, run on the local GPU.
- Unit tests: `19 passed, 1 skipped` in `.venv` (the skipped one needs Isaac Lab); `7 passed` in `env_isaaclab`. Re-run 2026-11-15 in `.venv` with `PYTHONPATH` unset: 19 passed, 1 skipped. The Isaac Lab env was not re-run.
- Docs: README.md, INSTALLATION.md, CLOUD_SETUP.md, this file. Git repository initialised.

## RUNNING

- Nothing.

## BLOCKED_EXTERNAL_ACTION

- **GitHub upload.** The folder is prepared locally for the name `isaaclab-robot-imitation-learning`. No remote exists and nothing was pushed. Upload it yourself. Do not upload `env_isaaclab/`, `.venv/`, `data/`, or `outputs/checkpoints/`.

## NOT_COMPLETED

- Human teleoperation (`record_demos.py`). Collection so far is the scripted state machine only.
- Closed-loop rollout of the NVIDIA stack policy and of the synthetic policy in this lift scene.
- A physical robot.

## INSTALLATION_REQUIRED

See INSTALLATION.md §2 for the full, exact sequence. Short version (Linux, uv):

```bash
sudo apt install cmake build-essential
git clone https://github.com/isaac-sim/IsaacLab.git --branch v3.0.0 ~/IsaacLab && cd ~/IsaacLab
uv venv --python 3.12 --seed env_isaaclab && source env_isaaclab/bin/activate
uv pip install "isaacsim[all,extscache]==6.2.0.0" --extra-index-url https://pypi.nvidia.com \
    --index-strategy unsafe-best-match --prerelease=allow
uv pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
./isaaclab.sh -i
isaacsim            # read + accept the NVIDIA Omniverse EULA (your decision)
./isaaclab.sh -p scripts/tutorials/00_sim/create_empty.py --viz kit
```

## SIMULATOR_INSTALLATION_STATUS

| Component | Status |
|---|---|
| Isaac Sim 6.2 | **installed** in `env_isaaclab/` and launched (EULA accepted via `OMNI_KIT_ACCEPT_EULA=YES`) |
| Isaac Lab 3.0.0 | **working with Isaac Sim** for the lift task: smoke test, collection, and rollout all ran |
| Simulator tests | smoke test passed; 20 scripted demos collected; closed-loop **10/10** state-only, **9/10** with the camera input |

## GPU_REQUIREMENTS

- Isaac Sim 6.2 minimum: RTX GPU with RT cores, **16 GB VRAM** (RTX 4080 class), 32 GB RAM, Linux driver
  tested 595.58.03. Isaac Lab 3.0 CUDA 13 stack: driver ≥ 580.65.
- This machine: RTX PRO 2000 Blackwell Laptop, **8 GB VRAM** - below the 16 GB minimum, but the single-env
  lift scene with one 128x128 camera **did run** (smoke, collection, rollout). A100/H100 are not supported
  (no RT cores). Heavier scenes may still run out of memory.
- ACT training itself runs fine on this GPU (~1.1 GB used, 70-120 s for 3000 steps).

## DATASET_STATUS

| Profile | Source | Episodes (train/val) | Frames | Images | Validation |
|---|---|---|---|---|---|
| `nvidia_stack_human` | **NVIDIA pre-recorded human teleop in Isaac Lab** (Franka cube stack, public file, not collected by this project) | 10 (8/2) | 2163 @ 20 Hz, 179-247 per episode | none | 120/120 checks passed |
| `synthetic_lift` | **SYNTHETIC** kinematic placeholder, not robot data | 20 (16/4) | 3843 @ 50 Hz | 128x128 toy renderings | 270/270 checks passed |
| `sim_lift_scripted` | **scripted state machine in Isaac Sim** (this project, Franka lift + camera) | 20 (16/4) | 1993 @ 50 Hz | 128x128 RGB | 270/270 checks passed |
| `sim_lift_state` | **same scripted demonstrations**, pose + finger opening + cube position, no camera | 20 (16/4) | 1993 @ 50 Hz | none | 230/230 checks passed |
| `sim_lift_vision` | **same demonstrations and labels**, plus the 128x128 table camera | 20 (16/4) | 1993 @ 50 Hz | 128x128 RGB | same raw file |

Raw files live in `data/raw/`, LeRobot datasets in `data/lerobot/<profile>/` (git-ignored).
Failed attempts are not in the dataset. `sim_lift_state` stores the xy command as an offset from the cube and, once the fingers have shut, a vertical lift rather than the goal xy.

## TRAINING_STATUS

ACT (LeRobot 0.7.0), chunk 20, dim_model 256, 3000 steps, batch 32, on the local GPU. **Executed.**

| Profile | Params | Time | train L1 (eval mode) | val L1 (eval mode) final / best | Best ckpt step |
|---|---|---|---|---|---|
| `nvidia_stack_human` | 7.4 M | 71 s | 0.175 | 0.605 / 0.546 | 500 |
| `synthetic_lift` | 18.7 M (incl. ResNet-18) | 117 s | 0.046 | 0.095 / 0.095 | 3000 |
| `sim_lift_scripted` | 18.7 M (incl. ResNet-18) | 110 s | 0.078 | 0.180 / 0.134 | 750 |
| `sim_lift_state` | 7.41 M | 63 s | 0.012 | 0.014 / 0.013 | 2750 |
| `sim_lift_vision` | 18.7 M (incl. ResNet-18) | 77 s | 0.018 | 0.029 / 0.028 | 1500 |

Losses are L1 in normalised (mean/std) action units. On the NVIDIA data the model overfits: train error keeps
falling while val error is flat from step ~500. With only 8 training / 2 validation episodes this is expected,
and the val numbers are noisy. Checkpoints: `outputs/checkpoints/act_<profile>/{best,last,step_*}` (git-ignored, ~1.5 GB).

## EVALUATION_STATUS

Offline evaluation ran for the trained profiles. Closed-loop evaluation ran for the lift policies.

| Profile | chunk MAE (ACT) | mean-action baseline MAE | first-action MAE | gripper MAE ACT / baseline | Sim success rate |
|---|---|---|---|---|---|
| `nvidia_stack_human` | 0.094 | 0.176 | 0.070 | 0.45 / 1.00 | not run |
| `synthetic_lift` (SYNTHETIC) | 0.018 | 0.161 | 0.008 | 0.07 / 1.00 | not run |
| `sim_lift_scripted` | 0.032 | 0.140 | 0.014 | (see json) | **0/10 (0%)** |
| `sim_lift_state` | 0.0049 | 0.137 | 0.0041 | 0.031 / (see json) | **10/10 (100%)** |
| `sim_lift_vision` | 0.0083 | 0.137 | 0.0083 | (see json) | **9/10 (90%)** |

MAE over the validation episodes (open-loop: the policy is fed recorded observations). For `sim_lift_state` the xy part of the action is an offset from the measured cube, so that MAE is not an absolute positioning error. The 10/10 and 9/10 figures are the simulator: the cube stayed at least 0.10 m above its spawn height for 10 control steps. The older camera policy (`sim_lift_scripted`), which predicted an absolute pose from the image, still does not lift.
On the NVIDIA data most of the gain over the baseline is on the gripper command; the small delta-pose
dimensions are close to baseline. The synthetic result only shows the image pipeline works on trivially
learnable data. Figures: `outputs/figures/{training_loss,trajectory_comparison,demonstration_visualization,evaluation_results}.png`
(NVIDIA profile) and `*_synthetic_lift.png`.

## NEXT_ACTIONS

1. Closed-loop lift works for `sim_lift_state` (10/10) and `sim_lift_vision` (9/10). One vision episode reached the cube and did not lift. Upload the renamed folder yourself:

```bash
cd ~/Desktop/isaaclab-robot-imitation-learning
git remote add origin https://github.com/<YOUR_GITHUB_USER>/isaaclab-robot-imitation-learning.git
git push -u origin main
```
