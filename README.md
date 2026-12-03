# Franka cube lift with ACT (Isaac Lab)

Imitation learning on a simulated Franka Panda: collect demos in Isaac Lab, convert to a LeRobot dataset, train ACT, then evaluate offline and in closed-loop sim.

```text
Isaac Lab (Franka + cube)
        │
        ▼
  scripted / teleop demos  →  LeRobot v3 dataset  →  ACT (PyTorch)
        │                                              │
        └──────────── closed-loop rollout ◄────────────┘
```

<p align="center">
  <img src="assets/franka_lift_success.png" width="720" alt="Closed-loop lift in Isaac Sim">
</p>

<p align="center"><i>Isaac Sim viewport during a successful closed-loop lift (not a physical robot).</i></p>

## Results that matter

### Privileged-assisted baselines (cube pose still in the observation)

These show the pipeline works end-to-end. They are **not** visual policies — the cube position is an input.

| Policy | Closed-loop lift | What it sees |
|---|---|---|
| `sim_lift_state` | **10/10** | EE state + simulator cube pose |
| `sim_lift_vision` | **9/10** | same + 128×128 table camera (cube pose still present) |

### Visual ACT (no cube / target coordinates)

Three seeds per camera profile, held-out cube spawns. Full write-up: [`docs/PHASE2_FINAL_REPORT.md`](docs/PHASE2_FINAL_REPORT.md), [`docs/FINAL_EXPERIMENTAL_CONCLUSIONS.md`](docs/FINAL_EXPERIMENTAL_CONCLUSIONS.md).

![Visual policy success](assets/visual_policy_success.png)

| Profile | Held-out interpolation | Notes |
|---|---|---|
| `priv_state` (no cube in this setup) | 0/60 | Privileged reference without the old cheats fails |
| `vis_table` / `vis_wrist` | 0/60 | Single view not enough here |
| `vis_both` | **22/60** | Only setup that lifts on held-out poses |

Image ablations show that the dual-camera policy is sensitive to its visual inputs, but they do not by themselves prove accurate object localisation from pixels. In the verified two-seed ablation campaign, black and non-live other-scene images reduced success to **0/20 for both seeds**. Swapping camera inputs reduced seed 0 from **9/20 to 0/20** and seed 1 from **13/20 to 4/20**. The seed-1 normal-image result varied across reruns (13/20 in the headline file, 11/20 in later repeats), so treat per-seed rates as diagnostic rather than precise estimates. See [`docs/STEP2_VISUAL_ABLATION_ANALYSIS.md`](docs/STEP2_VISUAL_ABLATION_ANALYSIS.md) for the protocol and limitations.

Gripper analysis: many near-misses hover a few mm above the cube without closing. Details in [`docs/STEP1_GRIPPER_FAILURE_ANALYSIS.md`](docs/STEP1_GRIPPER_FAILURE_ANALYSIS.md).

<p align="center">
  <img src="assets/evaluation_vision.png" width="48%" alt="Vision eval plot">
  <img src="assets/training_loss_vision.png" width="48%" alt="Vision training loss">
</p>

## Rollout clips

Short mp4s from closed-loop eval (under `assets/videos/`):

| Clip folder | What you’ll see |
|---|---|
| `vis_both_s1__heldout_interp__none__replan/` | Dual-camera policy on held-out poses |
| `vis_both_s1__heldout_interp__black__replan/` | Same checkpoint with blacked-out images |
| `vis_table_s2__heldout_far__none__replan/` | Table-only camera, harder spawn |
| `priv_state_s0__heldout_interp__none__replan/` | State-only under the visual protocol |

Open any `.mp4` locally (GitHub shows them if you click through on the web UI).

## What’s in the box

| Piece | Role |
|---|---|
| `simulation/` | Isaac Lab env cfg, scripted demo collector, closed-loop rollout |
| `dataset/` | HDF5 → LeRobot, validation, plots, privileged-key audits |
| `policy/` | ACT train / eval / inference, ablations, experiment runner |
| `configs/` | Sim, training profiles, visual experiment grid |
| `outputs/metrics/` | Frozen numbers used in the docs |
| `screenshots/` + `assets/` | Figures and clips for this README |

Demos used here are **scripted** state-machine lifts (20 successful episodes), not human teleop. NVIDIA’s public human stack demos can be downloaded separately for offline training checks — see quick start.

## Quick start (no Isaac Sim)

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
unset PYTHONPATH   # if ROS is sourced in this shell

pytest tests -q

# optional: NVIDIA public human demos (~3 MB) → train offline
mkdir -p data/raw
curl -L -o data/raw/nvidia_franka_stack_human_demos.hdf5 \
  https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.2/Isaac/IsaacLab/Mimic/franka_stack_datasets/dataset.hdf5
python dataset/process_dataset.py --profile nvidia_stack_human --overwrite
python policy/train.py --profile nvidia_stack_human
python policy/evaluate.py --profile nvidia_stack_human
```

Simulator install and closed-loop rollouts: [`INSTALLATION.md`](INSTALLATION.md).

## Honest limits

- Laptop GPU (~8 GB) is under Isaac Sim’s usual recommendation; single-env lift still ran here.
- Privileged 10/10 / 9/10 numbers must not be quoted as “vision learned the cube.”
- Visual results are for this tabletop lift scene and scripted demos.
- MIT for repo code. Isaac Sim / NVIDIA assets stay under their own terms and are not redistributed.

## Docs

- [`docs/PHASE2_FINAL_REPORT.md`](docs/PHASE2_FINAL_REPORT.md) — visual ACT campaign  
- [`docs/FINAL_EXPERIMENTAL_CONCLUSIONS.md`](docs/FINAL_EXPERIMENTAL_CONCLUSIONS.md) — freeze  
- [`docs/architecture.md`](docs/architecture.md) · [`docs/limitations.md`](docs/limitations.md)
