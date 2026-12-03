# Franka visual ACT: final report (Phase 2)

Status as of 2026-12-02. Everything below was measured in Isaac Sim 6.2 / Isaac Lab 3.0 with a scripted teacher, or computed
offline from files in `outputs/metrics/`. Nothing was committed or pushed. No G1, VLM or UR5e run is part of this report.

## 1. Question

Can an ACT policy trained from images alone (no cube or target coordinates in the observation) lift a cube it has never seen the
position of, and what does losing the privileged cube coordinates cost?

## 2. Answer in one paragraph

Two of the three training seeds of the two-camera policy (`vis_both`) lift the cube in the held-out interpolation region (9/20 and 13/20;
seed 2 gets 0/20), and the privileged-state reference (`priv_state`) fails in every seed. In closed loop, the common failure is a hand that gets within
about 4 to 15 mm of the cube and never commands the gripper shut. Black or other-scene images bring success to 0/20 for both working
seeds, and swapping the two cameras does so for one seed, so the policy does use the images. Those are diagnostic results, not
proof that the policy localises the cube from pixels. The closing decision itself is learned under teacher forcing, so the failure
appears in closed loop and not in the labels.

## 3. Dataset

| Item | Value |
|---|---|
| Raw file | `data/raw/sim_lift_visual_demos.hdf5` |
| Task | `IsaacContrib-Lift-Cube-Franka-IK-Abs`, 50 Hz, 8-D action (position 3, quaternion 4, gripper 1) |
| Cameras | table and wrist, 128 x 128 RGB |
| Demonstrations | 200, all successful, 85 to 87 steps each |
| Teacher | `vertical_lift` rule v2 (`dataset/lift_rule.py`), no relabelled steps |
| Cube spawn | `train` region, seed 0 |
| Profiles (LeRobot) | `lift_priv_state`, `lift_vis_table`, `lift_vis_wrist`, `lift_vis_both`; 200 episodes, 17,037 frames, split 160 train / 40 validation |

Success: the cube is at least 0.10 m above its first recorded height for 10 consecutive steps.

## 4. ACT setup

| Item | Value |
|---|---|
| Training | 3000 steps, batch 32, chunk 20, action representation `eef_relative`, seeds 0, 1, 2 |
| Checkpoint | lowest validation L1 (evaluated every 250 steps) |
| Execution | replan every step, no temporal ensembling |
| Peak training VRAM | 228 to 743 MB |
| Training wall time | about 1 to 3 min per run |
| Config | `configs/experiments.yaml`, `configs/training.yaml` |

## 5. Training comparison

Validation L1 by profile (across seeds): `vis_both` 0.023 to 0.027, `vis_table` 0.030 to 0.034, `priv_state` 0.032 to 0.034.
Validation L1 does not rank the policies by success: `priv_state` has nearly the same loss as the visual policies and succeeds in 0 of 60 episodes.

## 6. Closed-loop rollouts (headline, 20 episodes per checkpoint and spawn)

Simulator seed is 1000 plus the training seed.

| Profile | heldout_interp, pooled | per seed | heldout_far, pooled | per seed |
|---|---|---|---|---|
| `priv_state` | 0/60 | 0, 0, 0 | 0/60 | 0, 0, 0 |
| `vis_table` | 0/60 | 0, 0, 0 | 0/60 | 0, 0, 0 |
| `vis_both` | 22/60 = 37% [26%, 49%] | 9, 13, 0 | 4/60 = 7% [3%, 16%] | 4, 0, 0 |
| `vis_wrist` | 0/60 | 0, 0, 0 | 0/60 | 0, 0, 0 |

Pooled intervals are Wilson 95% and treat episodes as independent. They ignore the spread between trained models, which the per-seed counts show.

Failure categories (headline):

- `priv_state` (120 episodes over both spawns): 85 `no_grasp_attempt`, 31 `never_approached`, 4 `missed_grasp`.
- `vis_both` seed 2: 18 `no_grasp_attempt`, 2 `never_approached`.

### Reproducibility of the headline numbers

`vis_both` seed 1 is **not** reproducible run to run, even on an idle machine:

| Run | Successes (of 20) |
|---|---|
| Headline (`vis_both_s1__heldout_interp__none__replan.json`) | 13 |
| Repeat with no recording (`..._repeat.json`) | 11 |
| Trace rerun (`..._traces.json`) | 11 |

The repeat differs from the headline in 16 episodes. The earlier claim in this project that rollouts are deterministic is true for
`vis_both_s0` (repeats matched the headline on outcome and category) and `vis_both_s2`, but not for `vis_both_s1`. Rollouts of the
seed-1 policy are sensitive to small numerical differences, probably in the simulator. The seed-1 success rate should be read as
about 11 to 13 of 20. The headline run is kept as the baseline and is not overwritten.

Other checks: the `vis_both_s0` trace rerun matches the headline in every episode (outcome, category, closed flag, minimum command; step count
within 3; distances within 5 mm; the observed step differences were 1 or 2). The trace reruns of the other ten checkpoints match their headline files
within the same tolerances (`run_trace_and_ablation.py check`).

## 7. Privileged-coordinate check

`scripts/check_poisoned_inference.py` writes `outputs/metrics/poison_headline_v1.json`. Two absurd cube or target positions are put into
real dataset frames at inference. All nine visual checkpoints give bit-identical commands in 12 of 12 frames, and no cube key is in
`observation_keys`. The three `priv_state` checkpoints give 0 of 12 identical, as expected for the negative control.

## 8. Visual ablations (held-out interpolation, same protocol as the baseline)

Baseline is the headline run. Gripper-close fields come from the headline file when present (for `vis_both_s0` they come from the trace
rerun, which matches it). Output: `outputs/metrics/phase2_visual_ablation_v1.{json,md}`, produced by
`scripts/summarize_visual_ablations.py`.

| Seed | Condition | Successes | Wilson 95% | Failure categories | Mean gripper-close fraction | Median closest failed hand-cube distance (mm) |
|---|---|---|---|---|---|---|
| s0 | normal images | 9/20 | 26 to 66% | no_grasp_attempt 11, success 9 | 0.089 | 10.6 |
| s0 | black | 0/20 | 0 to 16% | never_approached 20 | 1.000 | 348.5 |
| s0 | other scene | 0/20 | 0 to 16% | never_approached 20 | 0.192 | 152.0 |
| s0 | swapped cameras | 0/20 | 0 to 16% | never_approached 14, no_grasp_attempt 6 | 0.057 | 62.6 |
| s1 | normal images | 13/20 | 43 to 82% | no_grasp_attempt 7, success 13 | 0.150 | 6.8 |
| s1 | black | 0/20 | 0 to 16% | never_approached 20 | 0.252 | 263.5 |
| s1 | other scene | 0/20 | 0 to 16% | never_approached 18, no_grasp_attempt 2 | 0.362 | 177.8 |
| s1 | swapped cameras | 4/20 | 8 to 42% | never_approached 5, no_grasp_attempt 11, success 4 | 0.044 | 29.8 |

Reading these:

- Black and other-scene images remove success completely for both seeds, and the Wilson intervals do not overlap with the normal-image baselines.
  The hand then stays far from the cube (median closest 150 to 350 mm), so the policy does react to the image content.
- Swapping cameras drops seed 0 to 0/20 and seed 1 to 4/20 (baseline 13/20). The policy depends on which image is in which slot.
- With black images, the gripper closes at 100 percent of steps for seed 0 and 25 percent for seed 1. The closing behaviour changes with the image input.
- These are three perturbations of one trained model per seed, 20 episodes each. They show that the policy uses the images. They do not show that it locates the cube from pixels, because a policy can
  also use image content for things unrelated to the cube position. Treat them as diagnostic evidence.
- Caveat: seed 1 is not reproducible (11 to 13 of 20). Against the 11-episode repeat the ablation gap is smaller, but still large.

## 9. Gripper failure analysis

### 9.1 Teacher (offline, `outputs/metrics/phase2_gripper_offline_v1.json`)

- All 200 demonstrations close the gripper. The close step is 65.2 ± 0.5 (range 64 to 67). No demonstration reopens.
- Hand-to-cube distance at the close command: 9.65 ± 0.19 mm (minimum 9.32, maximum 9.99). Hand height at close: 30.6 mm.
- The hand's closest approach to the cube across all demonstrations is 8.3 mm (mean closest approach 8.55 mm). Within 10 mm before closing, the demonstrations spend zero steps.

### 9.2 Teacher forcing (offline, 40 validation episodes per profile)

Every profile, including `priv_state`, `vis_table` and `vis_wrist`, predicts the first close step within about 0 to 1 steps of the teacher in all 40 episodes.
The gripper command goes from about +0.5 to +1.0 before closing to about -0.3 to -1.0 at and after it. The sign agreement within chunks is about 0.99.
So the decision to close is learned on demonstration states.

### 9.3 Closed loop (`outputs/metrics/phase2_gripper_closedloop_v1.json`, `scripts/analyze_rollout_traces.py`, trace reruns)

Verdicts use a 15 mm zone around the cube: `never_in_zone`, `in_zone_never_closed`, `closed_early`, `closed_on_target_no_lift`, `success`.

| Run | Success | Verdicts | Failed: median closest (mm) | Failed: min closest (mm) | Failed: steps in zone (median) | Failed: episodes below teacher's 8.3 mm |
|---|---|---|---|---|---|---|
| priv_state s0 | 0 | never_in_zone 8, in_zone_never_closed 11, closed_early 1 | 13.5 | 8.2 | 172 | 1 |
| priv_state s1 | 0 | never_in_zone 17, in_zone_never_closed 3 | 16.7 | 14.7 | 0 | 0 |
| priv_state s2 | 0 | in_zone_never_closed 10, never_in_zone 10 | 15.0 | 9.0 | 1 | 0 |
| vis_table s0 | 0 | in_zone_never_closed 20 | 10.1 | 4.3 | 138 | 7 |
| vis_table s1 | 0 | never_in_zone 1, in_zone_never_closed 19 | 7.5 | 1.1 | 113 | 12 |
| vis_table s2 | 0 | in_zone_never_closed 9, never_in_zone 11 | 16.6 | 8.4 | 0 | 0 |
| vis_wrist s0 | 0 | never_in_zone 18, in_zone_never_closed 2 | 64.3 | 10.3 | 0 | 0 |
| vis_wrist s1 | 0 | never_in_zone 17, in_zone_never_closed 3 | 74.6 | 9.8 | 0 | 0 |
| vis_wrist s2 | 0 | never_in_zone 14, closed_early 6 | 90.5 | 15.4 | 0 | 0 |
| vis_both s0 | 9 | success 9, in_zone_never_closed 8, never_in_zone 3 | 10.4 | 5.2 | 24 | 0 |
| vis_both s1 (trace rerun) | 11 | success 11, in_zone_never_closed 9 | 6.0 | 2.8 | 52 | 13 |
| vis_both s2 | 0 | in_zone_never_closed 12, never_in_zone 8 | 12.5 | 6.8 | 40 | 0 |

(The `vis_both` s1 row is the trace rerun, which has 11 successes; the headline has 13. See section 6.)

Successful `vis_both` episodes closed the gripper at a median of 6.7 to 7.5 mm from the cube centre. The demonstrations closed at 9.3 to 10.0 mm (mean 9.65 mm), so the successful policies closed at distances the teacher never used.

Findings from the closed-loop traces:

1. **Most failures are `in_zone_never_closed` or `never_in_zone`, not early closures.** Early closures are rare: 1 episode in `priv_state` seed 0
   and 6 in `vis_wrist` seed 2. Most others hover in the zone without closing, or never reach it.
2. **Failures that reach the cube hover just outside the demonstration range.** Many failed `vis_table` and `vis_both` episodes come within 1 to 8 mm of the cube, a
   distance no demonstration reached. The policy then stays there with the gripper open.
3. **Seed variation.** `vis_both_s2` (0/20) has the same kind of failure as `s0` and `s1`: in-zone hovering. Its closest approaches (median 12.5 mm) are not systematically
   farther away than `s0` (10.4 mm). The teacher-forced metrics do not separate the seeds, and neither do the verdicts. What separates `s1` from `s2` is whether
   the hover ends in a close, not how close the hand gets.
4. **Wrist-only policies stay far.** `vis_wrist` failures have median closest approach 64 to 91 mm, so the wrist camera alone does not bring the hand near the cube in closed loop.

Figure: `outputs/figures/phase2_gripper_closedloop_v1/distance_traces.png`.

## 10. The single most likely failure mechanism (hypothesis)

The close decision is learned as a function of states the demonstrations pass through briefly. The teacher closes within one step of
reaching 9.65 mm. It never hovers there, and no demonstration comes closer than 8.3 mm to the cube centre at any step. With per-step replanning, the closed-loop hand reaches the cube's
vicinity more slowly and hovers at 4 to 15 mm, where the training data has almost no samples. The policy's close command there is not
well-defined, so it stays open.

This fits the observations: teacher-forced predictions are correct on demonstration states; closed-loop failures happen at distances
the demonstrations do not visit; every profile fails the same way, including the privileged reference, so it is not a vision-specific effect.
It does not explain why `vis_both` seeds 0 and 1 succeed. The successful runs close at 6.7 to 7.5 mm, so the hover is not the only route to
closing. This is a hypothesis. Nothing has tested it.

### Controlled experiment proposed (not run; needs approval)

Keep the architecture, the chunk length (20), the augmentation (none), the training budget (3000 steps), the seeds (0, 1, 2) and the
evaluation (20 episodes, `heldout_interp`, replan, simulator seed 1000 plus training seed). Change one thing: add **closed-loop states to the
training data**. Run the current `vis_both` policy for 20 episodes per seed, label every visited state with the teacher's action (the rule
v2 command for that state), add these samples to the training set, retrain, and evaluate with the protocol above.

If success rises in `s2` and `s0`/`s1` stay stable, the mechanism is state coverage near the cube. If it does not rise, the close decision
is not learned from states that the policy visits, and the next candidate is the close label itself.

This is a data change, not an architecture, chunk-length or augmentation change, so it has not been run.

## 11. Remaining limitations

- Three training seeds, one model per seed, and 20 episodes per cell. Per-seed differences are large, so the pooled intervals understate the uncertainty.
- Rollouts are not bit-reproducible for `vis_both` seed 1. Seed 0 and seed 2 were reproducible in the checks that were run.
- Trace reruns exist only for `heldout_interp`. `heldout_far` has no traces, so its gripper analysis is missing.
- Image ablations were run on `vis_both` seeds 0 and 1 only.
- The teacher is a script that knows the cube position. The visual policies imitate it; there is no human teleoperation.
- Lighting and camera pose are fixed per launch. Augmentation experiments and the action-representation, chunk-length and scene-variation groups in
  `configs/experiments.yaml` have **not** been run.
- Validation L1 is not a success metric.

## 12. Reproducibility

```bash
# data (Isaac Lab python; 11 min 51 s)
env_isaaclab/bin/python simulation/collect_demonstrations.py --config configs/simulation_collect_visual.yaml --num_episodes 200 \
    --wrist-camera --spawn train --seed 0 --teacher vertical_lift --output data/raw/sim_lift_visual_demos.hdf5
# offline (.venv): profiles, training, validation
PYTHONPATH= .venv/bin/python scripts/run_experiments.py data
PYTHONPATH= .venv/bin/python scripts/run_experiments.py train
# closed-loop headline rollouts (Isaac Lab python), one per checkpoint and spawn
PYTHONPATH= env_isaaclab/bin/python simulation/launch_simulation.py --mode rollout --checkpoint outputs/checkpoints/act_vis_both_s0/best \
    --episodes 20 --seed 1000 --spawn heldout_interp --execution replan --wrist-camera
# closed-loop traces and image ablations
PYTHONPATH= .venv/bin/python scripts/run_trace_and_ablation.py traces
PYTHONPATH= .venv/bin/python scripts/run_trace_and_ablation.py ablations
PYTHONPATH= .venv/bin/python scripts/run_trace_and_ablation.py check
# analysis
PYTHONPATH= .venv/bin/python scripts/analyze_gripper_closure.py
PYTHONPATH= .venv/bin/python scripts/analyze_rollout_traces.py --tag phase2_gripper_closedloop_v1 --suffix _traces
PYTHONPATH= .venv/bin/python scripts/summarize_visual_ablations.py
PYTHONPATH= .venv/bin/python scripts/headline_report.py
PYTHONPATH= .venv/bin/python scripts/check_poisoned_inference.py
```

Result files: `outputs/metrics/experiments/`, `outputs/metrics/*.json`, figures in `outputs/figures/`, logs in `outputs/logs/overnight/`.
