# Step 2: Verify existing visual ablations

Status: 2026-12-03. **Verification and analysis only.** No training, no new rollouts, no overwrites.

## 1. Inventory

### Required six ablation conditions

| Seed | Ablation | Result JSON | Log | Traces `.npz` | Videos dir |
|---|---|---|---|---|---|
| s0 | black | `…/vis_both_s0__heldout_interp__black__replan.json` | `outputs/logs/overnight/rollout_…_black__replan.log` | yes (20 eps) | yes |
| s0 | other_scene | `…/other_scene__replan.json` | yes | yes | yes |
| s0 | swap_cameras | `…/swap_cameras__replan.json` | yes | yes | yes |
| s1 | black | `…/vis_both_s1__…_black__replan.json` | yes | yes | yes |
| s1 | other_scene | yes | yes | yes | yes |
| s1 | swap_cameras | yes | yes | yes | yes |

### Baselines (normal images)

| Seed | File | Notes |
|---|---|---|
| s0 | `vis_both_s0__heldout_interp__none__replan.json` | Read-only baseline (`chmod a-w`); sha256 in `BASELINE_vis_both_s0.sha256`. Lacks `close_cmd_fraction` (written before that field existed). |
| s1 | `vis_both_s1__heldout_interp__none__replan.json` | Has close-command fields. Seed 1 is not bit-reproducible across reruns (headline 13/20; later repeats 11/20). |

### Supporting artefacts

- Aggregated table: `outputs/metrics/phase2_visual_ablation_v1.{json,md}` (matches the six + two baseline rows).
- Checkpoints on disk: `outputs/checkpoints/act_vis_both_s{0,1}/best`.
- Poisoned-coordinate check: `outputs/metrics/poison_headline_v1.json` — both checkpoints: visual keys only, 12/12 identical commands under poisoned cube coords.
- Config: `configs/experiments.yaml` defines `black`, `other_scene`, and `camera_swap` / `swap_cameras` for `vis_both`.

**Missing files among the six:** none.

---

## 2. Methodology (what was run)

From each log’s first command line (unchanged):

```text
env_isaaclab/bin/python simulation/launch_simulation.py --mode rollout \
  --episodes 20 --spawn heldout_interp --execution replan --wrist-camera \
  --checkpoint outputs/checkpoints/act_vis_both_s{0|1}/best \
  --seed {1000|1001} --ablate {black|other_scene|swap_cameras} \
  --save-traces --record-videos
```

| Setting | Value |
|---|---|
| Checkpoints | `act_vis_both_s0/best`, `act_vis_both_s1/best` |
| Train seeds in JSON | 0 and 1 |
| Env seeds | 1000 + train seed (1000 / 1001), same as headline protocol |
| Spawn | `heldout_interp` |
| Execution | `replan` |
| Cameras in result metadata | `table_cam`, `wrist_cam` |
| Observation mode | `visual`, `privileged_inputs: []` |
| Episodes per file | **20 / 20**, indices 0–19 contiguous |
| Success criterion | cube ≥ 0.1 m above spawn for 10 steps |

### Ablation operators (code)

- **black:** every camera frame replaced with zeros (`policy/rollout_analysis.ablate_image`).
- **other_scene:** each step shows a **frozen** RGB from another reset, not the live cameras. Implementation: one unused `env.reset()` supplies frames for episode 0; after each episode, `other_frames` is set to that episode’s first frames, so episodes 1–19 use the previous episode’s first frame frozen. Still not live scene content; not a single fixed “other scene” for all 20.
- **swap_cameras:** table and wrist feature slots exchanged (`swap_camera_frames`; requires exactly two cameras).

---

## 3. Completeness checks

| Check | Result |
|---|---|
| Six JSON files present | yes |
| 20 episodes each | yes |
| Outcome ↔ category consistent | yes (no mismatches) |
| Checkpoint path matches seed | yes |
| `rollout.ablate` matches filename | yes |
| Env seed matches headline protocol | yes |
| Trace NPZ: 20 arrays `ep00`…`ep19` | yes (ablations) |
| Logs record matching CLI | yes |
| Videos recorded | yes (1–3 clips per condition; representative categories) |
| `phase2_visual_ablation_v1` agrees with raw JSONs | yes |

**Inconsistencies (documented, not incomplete):**

1. **s0 baseline** has no `close_cmd_fraction` / `close_cmd_steps`. Ablation files and the s1 baseline do. Gripper-close rates for s0 normal images in the summary table come from the trace rerun when needed (`summarize_visual_ablations.py`).
2. **s1 baseline success (13/20)** is unstable across later reruns (11/20). Ablation comparisons below use the headline baseline file as specified; the qualitative drop under black/other_scene remains large even against 11/20.
3. **other_scene** is not one fixed alternate image for all episodes (see methodology). Results are still usable as “non-live / wrong scene content.”

No file is truncated; no condition lacks a result JSON.

---

## 4. Results vs normal-image baselines

Wilson 95% intervals treat the 20 episodes as independent.

| Seed | Condition | Successes | Rate | Wilson 95% | Failure categories | Mean gripper-close fraction | Median closest hand–cube (failed, mm) |
|---|---|---|---|---|---|---|---|
| s0 | **normal** | **9/20** | 45% | 26–66% | success 9, no_grasp_attempt 11 | (baseline file: n/a; traces ~0.09) | 10.6 |
| s0 | black | 0/20 | 0% | 0–16% | never_approached 20 | **1.000** | 348.9 |
| s0 | other_scene | 0/20 | 0% | 0–16% | never_approached 20 | 0.192 | 159.4 |
| s0 | swap_cameras | 0/20 | 0% | 0–16% | never_approached 14, no_grasp_attempt 6 | 0.057 | 64.0 |
| s1 | **normal** | **13/20** | 65% | 43–82% | success 13, no_grasp_attempt 7 | 0.150 | 6.8 |
| s1 | black | 0/20 | 0% | 0–16% | never_approached 20 | 0.252 | 264.1 |
| s1 | other_scene | 0/20 | 0% | 0–16% | never_approached 18, no_grasp_attempt 2 | 0.362 | 177.8 |
| s1 | swap_cameras | 4/20 | 20% | 8–42% | success 4, no_grasp_attempt 11, never_approached 5 | 0.044 | 31.9 |

`closed_near_cube`: normal s0 9/20, s1 13/20; black and other_scene **0/20** both seeds; swap_cameras s0 0/20, s1 4/20 (matches successes).

### Difference from baseline

| Seed | Ablation | Δ successes | Wilson vs baseline |
|---|---|---|---|
| s0 | black / other_scene / swap | −9 (9→0) | Ablation interval (0–16%) does not overlap baseline (26–66%) |
| s1 | black / other_scene | −13 (13→0) | Ablation (0–16%) does not overlap baseline (43–82%) |
| s1 | swap_cameras | −9 (13→4) | Ablation (8–42%) does not overlap baseline (43–82%) |

---

## 5. Interpretation

1. **Black and other-scene images remove success for both seeds** and shift failures to `never_approached` with large median hand–cube distances (150–350 mm). The policy does not keep the normal-image behaviour when pixels are removed or replaced with non-live content.
2. **Gripper behaviour also changes with the image.** Under black images, s0 commands close on essentially every step (`close_cmd_fraction` 1.0) while never getting near the cube — so closing is image-dependent, not a fixed open-loop schedule.
3. **Swapped cameras** destroy s0 (0/20) and cut s1 from 13/20 to 4/20. The policy depends on which view occupies which camera slot.
4. **Poisoned cube coordinates** leave commands unchanged for these checkpoints, so success under normal images is not explained by leaking `object_pos` into the policy.
5. **These results are diagnostic, not proof of cube localisation from pixels.** Dependence on image content is necessary for visual grounding claims but not sufficient; the policy could use appearance cues unrelated to accurate 3D localisation.

---

## 6. Limitations

- Two seeds only; 20 episodes per cell.
- s1 normal-image baseline is not run-to-run stable (13 vs 11).
- `other_scene` freeze source rotates after episode 0 (previous episode’s first frame).
- No ablations for `vis_both_s2` (0/20 normal) — out of Step 2 scope.
- Simulation + scripted teacher only.
- Do not merge ablation rates into the headline pooled 22/60 figure.

---

## 7. Conclusions

| Question | Answer from verified files |
|---|---|
| Do the six ablation result files exist and look complete? | **Yes.** |
| Correct checkpoints and protocol? | **Yes** (logs + JSON metadata). |
| Does performance drop vs normal images? | **Yes**, large drop for all six; black/other_scene → 0/20. |
| Evidence the visual policy uses image input? | **Yes** (success, approach distance, and gripper-close rates all change). |
| Claim full visual grounding? | **No** — diagnostic only. |

---

## 8. Step 2 status

**Step 2 is complete.**

No ablation condition among the six is missing, truncated, or mismatched on checkpoint/seed/ablate flag. No rerun is required for Step 2 verification.

Optional (not required for Step 2 completeness): a single fixed other-scene frame for all 20 episodes would make that ablation cleaner to describe; that would be a new experiment, not a fix of incomplete data.
