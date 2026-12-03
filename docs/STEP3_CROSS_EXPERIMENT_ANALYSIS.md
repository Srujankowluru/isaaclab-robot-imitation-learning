# Step 3: Cross-experiment analysis

Status: 2026-12-03. **Analysis only.** No training, rollouts, or new experiments.

## Sources

| Document / artefact | Role |
|---|---|
| `docs/STEP1_GRIPPER_FAILURE_ANALYSIS.md` | Teacher-forced vs closed-loop gripper behaviour |
| `docs/STEP2_VISUAL_ABLATION_ANALYSIS.md` | Verified black / other_scene / swap_cameras results |
| `docs/phase2_stage_reports.md` | Stages 1–5 collection, training, headline rollouts |
| `outputs/metrics/headline_v1.json` | Per-checkpoint training + rollout rows |
| `outputs/metrics/phase2_gripper_offline_v1.json` | Offline gripper metrics |
| `outputs/metrics/phase2_gripper_closedloop_v1.json` | Closed-loop trace verdicts |
| `outputs/metrics/phase2_visual_ablation_v1.json` | Ablation summary table |
| `outputs/metrics/poison_headline_v1.json` | Poisoned-coordinate check |

Convention below: **Measured** = reported in those files. **Hypothesis** = consistent with the measurements but not isolated by a controlled experiment.

---

## Headline facts (measured)

Held-out rollouts: 20 episodes per checkpoint × spawn, replan, env seed = 1000 + train seed.

| Profile | heldout_interp | per seed | heldout_far | per seed |
|---|---|---|---|---|
| `priv_state` | 0/60 | 0, 0, 0 | 0/60 | 0, 0, 0 |
| `vis_table` | 0/60 | 0, 0, 0 | 0/60 | 0, 0, 0 |
| `vis_both` | 22/60 (37%, Wilson 26–49%) | 9, 13, 0 | 4/60 (7%, Wilson 3–16%) | 4, 0, 0 |
| `vis_wrist` | 0/60 | 0, 0, 0 | 0/60 | 0, 0, 0 |

Best validation L1 (from `headline_v1.json`, heldout_interp rows): `vis_both` 0.023–0.027; `vis_table` 0.030–0.034; `priv_state` 0.032–0.034; `vis_wrist` 0.043–0.045. `vis_both_s2` has val L1 0.0269 (within the successful seeds’ range) and 0/20 closed-loop success.

Dominant heldout_interp failure category for non-successes: `no_grasp_attempt` (hand near cube, gripper not commanded shut near it), except wrist-only which is mostly `never_approached`.

---

## Q1. What does the teacher-forced gripper analysis establish?

**Measured**

- On all 200 demos the teacher closes once (step 65.2 ± 0.5) at 9.65 ± 0.19 mm hand–cube distance; closest approach in any demo is 8.27 mm; zero steps within 10 mm before close; no reopen.
- Under teacher forcing (40 val episodes, recorded observations), **all 12 checkpoints** predict first close within ±3 steps of the teacher in **40/40** episodes (`never`/`early`/`late` = 0). Chunk gripper sign agreement ≈ 0.99. Predicted gripper goes from open (~+1) to closed (~−1) around the teacher close.
- Offline position error near close is lower for `vis_both` (~8–10 mm) than for `priv_state` (~32–36 mm) and `vis_table` (~22–24 mm).

**Establishes:** the close *label* is learnable from demonstration states for every profile and seed tested, including seeds and profiles that get 0% closed-loop success. It does **not** establish that the same close will fire under closed-loop state distributions.

**Does not establish:** that validation L1 or offline close timing ranks closed-loop success (`vis_both_s2` matches s0/s1 offline and fails online).

---

## Q2. Why do teacher-forced predictions succeed while closed-loop execution fails?

**Measured (closed-loop traces, heldout_interp)**

- Failed episodes for `vis_table`, `priv_state`, and failed `vis_both` are dominated by `in_zone_never_closed` / headline `no_grasp_attempt`: the hand often reaches ~4–15 mm of the cube and the gripper stays open.
- Many failed visual episodes go **closer than any demonstration** (below 8.3 mm).
- Successful `vis_both` episodes close at median ~6.7–7.5 mm — outside the teacher’s close-distance band (9.3–10.0 mm).
- Wrist-only failures are mostly `never_in_zone` (median closest ~64–91 mm): a different failure mode (approach), still with correct teacher-forced close timing offline.

**Hypothesis (not separately tested):** closed-loop trajectories visit near-cube states the demos barely cover (no hover, never &lt; 8.3 mm). The close head was fit on a thin slice of states; under distribution shift it often stays open. Teacher forcing never compounds that shift.

**Not claimed as proven:** that adding closed-loop states to training would fix the gap; that chunk length, lag, or image cues near contact are the cause.

---

## Q3. What do the visual ablations establish?

**Measured** (`STEP2`; six complete conditions, verified against logs)

| Seed | Normal | Black | Other scene | Swap cameras |
|---|---|---|---|---|
| s0 | 9/20 | 0/20 | 0/20 | 0/20 |
| s1 | 13/20 | 0/20 | 0/20 | 4/20 |

- Black / other_scene: almost all `never_approached`; median closest failed distances ~150–350 mm; Wilson intervals (0–16%) do not overlap the normal-image baselines.
- Gripper-close fraction changes with the image (e.g. s0 black ≈ 1.0 while never near the cube).
- Swap cameras: s0 0/20; s1 13→4/20.
- Poisoned `object_pos` does not change commands for these visual checkpoints.

**Establishes:** under this protocol, success of `vis_both` s0/s1 **depends on image content and camera slot assignment**. Behaviour is not a vision-free open-loop motor program.

**Does not establish:** that the policy localises the cube from pixels (visual grounding in the strong sense). Diagnostic dependence ≠ localisation proof.

**Caveats (preserved):** s0 baseline lacks `close_cmd_fraction`; s1 normal baseline is not bit-stable (13 vs 11 on reruns); `other_scene` uses a rotating frozen frame after episode 0 (previous episode’s first frame), not one fixed alternate image for all 20.

---

## Q4. Why does `priv_state` fail to provide an upper bound?

**Measured**

- `priv_state` receives `object_pos` and still scores **0/60** on both spawns.
- Teacher-forced close timing is correct (40/40); closed-loop failures match the hover-without-close pattern (`no_grasp_attempt` / `in_zone_never_closed`).
- Offline position error near close is **worse** for `priv_state` than for `vis_both`.

**Establishes:** privileged cube coordinates in the observation are **not sufficient** for success with this dataset, ACT setup, and budget. Vision-specific perception failure cannot be inferred from “visual &lt; privileged,” because privileged also fails.

**Hypothesis:** same near-cube distribution-shift / close-trigger issue as the visual hover failures; not proven separately from the visual case.

---

## Q5. What explains seed variation in `vis_both`?

**Measured**

| | s0 | s1 | s2 |
|---|---|---|---|
| Headline heldout_interp | 9/20 | 13/20 | 0/20 |
| Trace rerun successes | 9/20 | 11/20 | 0/20 |
| Teacher-forced close | 40/40 on time | 40/40 | 40/40 |
| Offline pos. error near close | 10.2 mm | 8.2 mm | 8.3 mm |
| Failed trace verdicts | in_zone_never_closed 8, never_in_zone 3 | in_zone_never_closed 9 | in_zone_never_closed 12, never_in_zone 8 |

- Offline gripper timing and val L1 do **not** separate s2 from s0/s1.
- s2 still reaches the zone often but does not convert to successful closes.
- s1 closed-loop count is unstable across repeats (13 vs 11); s0 matched on outcome/category in checks.

**Hypothesis:** training seed changes whether the policy still closes in off-manifold near-cube hover states; not a difference in learning the demo close label.

**Not established:** a specific network feature, attention map, or hyperparameter that causes s2’s failure.

---

## Q6. Limitations of the experimental design

**Measured / structural**

- Scripted teacher that knows the cube pose; labels are not human teleoperation.
- One task, one action representation (`eef_relative`), chunk 20, 3000 steps, three seeds, 20 episodes per cell.
- Pooled Wilson intervals ignore seed-to-seed model variance (per-seed counts matter more for `vis_both`).
- Rollout non-determinism for `vis_both_s1`.
- Ablations only on s0/s1; no `heldout_far` traces in the gripper closed-loop analysis.
- `other_scene` rotating freeze; s0 baseline missing close-fraction fields.
- Optional groups in `configs/experiments.yaml` (absolute actions, augmentation, chunk length, scene variation) were **not** run — by design for this freeze.
- Image ablations are diagnostic, not grounding proofs.
- Entirely Isaac Sim; no real robot.

---

## Cross-cutting picture

```text
Demo states ──BC──► teacher-forced close OK (all profiles/seeds)
                      │
                      ▼
              closed-loop states near cube
              (often off demo manifold)
                      │
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
   wrist: never    table/priv/    vis_both s0/s1:
   approach        failed both:   sometimes close
                   hover, no close  (image-dependent)
```

The project’s strongest measured tension is: **BC metrics say the close is learned; closed-loop metrics say it often is not executed.** Visual ablations further show that when `vis_both` does succeed, that success is tied to image input—without elevating that to a localisation claim, and without treating `priv_state` as an oracle upper bound.

---

## Consistency notes for Step 4

| Claim | Consistent with |
|---|---|
| `vis_both` 22/60 interp, 4/60 far | `headline_v1` / experiment JSONs |
| All others 0/60 both spawns | same |
| Teacher-forced 40/40 on time × 12 ckpts | `phase2_gripper_offline_v1` |
| Ablations s0/s1 as in Step 2 table | raw ablation JSONs + Step 2 doc |
| `priv_state` 0/120 over both spawns | headline categories |
| s1 non-reproducibility | Step 1 / final report / Step 2 caveats |

No contradiction found that requires regenerating results for the agreed scope.
