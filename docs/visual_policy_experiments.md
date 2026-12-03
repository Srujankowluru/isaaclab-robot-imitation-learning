# Visual ACT: removing the cube coordinates

**Status (2026-12-02): partly run in the simulator.** The headline runs (`priv_state`, `vis_table`, `vis_both`, `vis_wrist`; 3 seeds; `heldout_interp` and `heldout_far`), closed-loop traces for all 12 headline checkpoints, and the black, other-scene and swapped-camera ablations for `vis_both` seeds 0 and 1 have been executed. Results and limitations: [PHASE2_FINAL_REPORT.md](PHASE2_FINAL_REPORT.md). The rest of this file describes the design; the rows of the groups below marked **not run** have no results.

## Executed results (summary)

| Run | heldout_interp (pooled, per seed) | heldout_far (pooled, per seed) |
|---|---|---|
| `priv_state` | 0/60 (0, 0, 0) | 0/60 (0, 0, 0) |
| `vis_table` | 0/60 (0, 0, 0) | 0/60 (0, 0, 0) |
| `vis_wrist` | 0/60 (0, 0, 0) | 0/60 (0, 0, 0) |
| `vis_both` | 22/60 = 37% [26-49%] (9, 13, 0) | 4/60 = 7% [3-16%] (4, 0, 0) |

Image ablations (`vis_both`, `heldout_interp`): black and other-scene images give 0/20 for both seeds 0 and 1. Swapped cameras give 0/20 (seed 0) and 4/20 (seed 1). Baselines 9/20 and 13/20.
Not run: `vis_both_abs`, the augmentation group, chunk lengths 1, 10 and 50, the scene-variation group, and ablations for seed 2.
Note: `vis_both` seed 1 is not reproducible run to run (13, 11, and 11 of 20 across three runs).

## Why this exists

The first Franka policies were given the cube position:

| Policy | Result | Cube position as input | Camera has to find the cube |
|---|---|---|---|
| `sim_lift_state` | 10/10 (Wilson 95%: 72%-100%) | yes | no camera |
| `sim_lift_vision` | 9/10 (60%-98%) | yes, and the hand xy is predicted as an offset from it | **no** |

A black or swapped image does not change the horizontal command of `sim_lift_vision`. These runs show that a policy can learn grasp-and-lift once it is told where the cube is. They say nothing about whether it can find the cube from pixels, and the 9 against 10 is one episode.

The question this upgrade answers is: **with no cube or target coordinates anywhere in the observation, how much of that performance survives, and what restores it?**

## What a visual policy may see

| Allowed input | Not allowed |
|---|---|
| `eef_pos`, `eef_quat`, finger opening (proprioception) | `object_pos`, `target_pos`, `cube_positions` |
| table camera, wrist camera (RGB) | any action label expressed relative to the true cube position |

Enforced in three places, each with a test:
1. `dataset/privileged.py`: a profile with `observation_mode: visual` fails conversion if it names a ground-truth key or a cube-relative action (`PrivilegedInputError`).
2. `provenance.json` and the checkpoint record `observation_mode` and `privileged_inputs`; the rollout summary copies them.
3. `ACTInference.act` filters the observation to the keys the checkpoint was trained on. The rollout loop still holds the cube position to score the episode, but a visual policy is never handed it (`test_train_visual_policy_and_roll_out_without_cube_coordinates` feeds a poisoned `object_pos` and checks the command is unchanged).

The scripted teacher does know the cube position, and uses it to decide when the hand is on the cube. That is a label, not an input. The teacher is a script, not human teleoperation, so the best a policy can do here is imitate it.

### Labels

The visual profiles use `vertical_lift_fixed_z: 0.30`. After the fingers close, the label is "stay at the current xy, rise to 0.30 m". The earlier profiles lifted to a per-episode random target, which would have had to be an input. Success still requires the cube to stay 0.10 m above its spawn height for 10 steps (0.155 m absolute), which 0.30 clears.

## Experiment design

All runs share the demonstrations (`data/raw/sim_lift_visual_demos.hdf5`: two cameras, cube spawned in the `train` region), labels, train/val split, step budget (3000) and ACT size. Each group changes one factor from the base run `vis_both` (two cameras, eef-relative actions, chunk 20, no augmentation). Three training seeds per run.

| Group | Runs | Question |
|---|---|---|
| privileged vs visual | `priv_state`, `vis_table`, `vis_both` | **the key result: what does losing the cube coordinates cost?** |
| cameras | `vis_table`, `vis_wrist`, `vis_both` | does the hand camera help? |
| action representation | `vis_both_abs`, `vis_both` | absolute commands vs commands relative to the current end-effector |
| augmentation | `vis_both`, `_light`, `_cam`, `_clutter`, `_aug` | lighting, camera, background clutter, all together |
| chunk length | `vis_both_c1`, `c10`, `vis_both` (20), `c50` | single-step vs chunked prediction |

Rollout conditions (`configs/experiments.yaml: rollouts`), 20 episodes per run and seed:

- `heldout_interp`: cube positions never used in training, from the training region. `heldout_far`: positions outside it (y from 0.15 to 0.25 m beyond the trained |y| < 0.15). The second is extrapolation; a drop there is expected and informative.
- execution: replan every step, open-loop chunk playback, temporal ensembling (for three runs).
- image ablation: black image, or a frozen frame from a different scene. A policy that uses the pixels fails under both; a policy that ignores them does not. (For three runs.)
- scene variation: dome light 1200 or 6000 instead of 3000, and a 5 cm table-camera shift, for `vis_both` against `vis_both_aug`.

### How to read the results

`summarize` pools episodes over seeds, reports the Wilson 95% interval and each seed's own count, and differences each run against a reference with a Newcombe interval. The pooled interval treats episodes as independent and ignores the variation between trained models, which the per-seed counts show. A gap that includes zero, or is smaller than the spread between seeds, is not a finding. One 10/10 against 9/10 is never a finding.

Failure categories (`never_approached`, `no_grasp_attempt`, `missed_grasp`, `dropped`, `insufficient_lift`) come from per-episode traces: closest hand-to-cube distance, whether the gripper was commanded shut near the cube, maximum and final lift.

## Representations in detail

- **Absolute**: the network predicts the IK-Abs command. To reach the cube it maps pixels to a robot-frame point for every step of the chunk.
- **eef_relative**: position dimensions are trained as `command - current end-effector position`, added back at inference with the position measured when the chunk was predicted. Orientation and gripper stay absolute. The normaliser is refitted to this representation on the training episodes only. The reference is proprioception, not the cube.
- **Execution** (`policy/execution.py`): chunks are stored as absolute commands, so temporal ensembling (ACT's exponential weights) averages commands that mean the same thing.

## What is simulated and what is not

- Lighting and camera pose are fixed per launch, not randomised per episode. The augmentations are 2D approximations. Background and texture randomisation is not implemented.
- The wrist camera uses the pose from Isaac Lab's visuomotor stacking task. The config builds in Isaac Lab; it has not been rendered from this repository.
- Everything is Isaac Sim with a scripted teacher. There is no physical robot and no human teleoperation.

## Commands (simulator steps need Isaac Sim; accept its EULA yourself)

```bash
# 1. data (Isaac Lab python): two cameras, cube in the training region
python simulation/collect_demonstrations.py --num_episodes 100 --wrist-camera --spawn train \
    --seed 0 --output data/raw/sim_lift_visual_demos.hdf5

# 2. offline (.venv): convert, then train all 36 runs (or --only vis_both --seeds 0)
python scripts/run_experiments.py data
python scripts/run_experiments.py train

# 3. closed loop (Isaac Lab python): prints one command per rollout; run them
python scripts/run_experiments.py rollouts --python python > rollouts.sh && bash rollouts.sh

# 4. tables
python scripts/run_experiments.py summarize        # -> outputs/metrics/experiments_summary.md
python scripts/summarize_visual_ablations.py         # -> outputs/metrics/phase2_visual_ablation_v1.md (executed ablations)
```

Offline validation L1 is not comparable between `absolute` and `eef_relative` runs (different units) and is not a success rate in either case.

## What to claim, and when

Claim: *the visual-only policy, with no cube coordinates, lifted the cube in 22 of 60 held-out interpolation episodes, but only for two of three seeds. The privileged reference, trained on the same demonstrations, lifted it in 0 of 60. Black or other-scene images remove the success for both working seeds, so the policy uses the images, but this is diagnostic evidence, not proof of cube localisation from pixels.* Do not claim a visual policy that generalises to held-out far positions: the far-spawn result is 4 of 60, and the held-out far runs of seeds 1 and 2 are 0 of 20 each.
