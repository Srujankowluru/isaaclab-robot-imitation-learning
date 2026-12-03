# Franka visual ACT — final experimental conclusions

Status: **research scope frozen** as of 2026-12-03.

This document closes Steps 1–4 of the agreed completion plan. It does not modify models, datasets, or existing experimental outputs.

## Scope freeze

**In scope (executed and analysed)**

- 200 scripted visual demonstrations; four LeRobot profiles (`priv_state`, `vis_table`, `vis_wrist`, `vis_both`)
- 12 ACT headline trainings (3 seeds × 4 profiles), 3000 steps, chunk 20, `eef_relative`
- Closed-loop rollouts: heldout_interp + heldout_far, 20 episodes each, replan
- Offline teacher-forced gripper analysis; closed-loop trace analysis (heldout_interp)
- Image ablations for `vis_both` s0 and s1: black, other_scene, swap_cameras (verified)
- Poisoned-coordinate inference check on all headline checkpoints

**Out of scope (explicitly not required for freeze)**

- Retraining the 12 headline models; architecture / chunk / action-repr / augmentation changes
- Ablations for `vis_both_s2`; `heldout_far` gripper traces
- Optional `experiments.yaml` groups (`vis_both_abs`, aug, chunk lengths, scene_variation)
- Real-robot evaluation; human teleoperation data
- The proposed “add teacher-labelled closed-loop states” experiment (hypothesis follow-up only)

**Step status:** Step 1 complete · Step 2 complete · Step 3 complete · Step 4 (this file) complete.  
**No further experiments are necessary within the agreed scope.**

---

## Metric consistency check

| Quantity | Value | Source |
|---|---|---|
| heldout_interp success | priv/table/wrist 0/60; vis_both **22/60** (9, 13, 0) | experiment JSONs / `headline_v1.json` |
| heldout_far success | priv/table/wrist 0/60; vis_both **4/60** (4, 0, 0) | same |
| Teacher-forced close | **40/40 on time** for all 12 checkpoints | `phase2_gripper_offline_v1.json` |
| Closed-loop failure mode (non-wrist) | mostly in-zone / no_grasp_attempt | Step 1 / traces |
| Ablations s0 | 9→0, 0, 0 (normal→black/other/swap) | Step 2 |
| Ablations s1 | 13→0, 0, 4 | Step 2 |
| Poisoned coords (visual) | 12/12 identical commands; no cube keys | `poison_headline_v1.json` |
| `priv_state` | 0/60 both spawns | headline |

Documented caveats remain in force: s1 rollout non-reproducibility (13 vs 11); s0 baseline missing `close_cmd_fraction`; `other_scene` rotating frozen frame after episode 0; pooled Wilson intervals understate seed variance.

No inconsistency was found that requires regenerating headline or ablation outputs for this freeze.

---

## Contributions

1. **End-to-end visual ACT pipeline** without cube/target coordinates in the policy observation, with a privileged reference trained on the same demos.
2. **Honest headline comparison** showing that two-camera ACT can lift under held-out interpolation for some seeds, while privileged-state ACT does not succeed under the same protocol.
3. **Teacher-forced vs closed-loop gripper investigation** showing that close timing is learned on demo states even when closed-loop success is zero.
4. **Verified image ablations** showing image- and camera-slot dependence for the successful seeds, without over-claiming visual grounding.
5. **Reproducible artefacts:** checkpoints, rollout JSONs, traces, logs, videos, and analysis docs (`STEP1`–`STEP3`, `PHASE2_FINAL_REPORT`, this freeze).

---

## Findings (measured)

1. **Does visual ACT learn pick-and-lift?** Partially. Only `vis_both` succeeds on heldout_interp (**22/60**), and only for two of three seeds. heldout_far is weak (**4/60**, all from seed 0).
2. **vs privileged-state ACT:** `priv_state` is **0/60** on both spawns. It is a failed reference, not an upper bound. Privileged coordinates do not buy success here.
3. **Camera configuration:** Table-only and wrist-only are **0/60**. Two cameras are necessary among the profiles tested for any measured success. Wrist-only fails mainly by never approaching; table-only by approaching without closing.
4. **Seed variation:** `vis_both` seeds 9 / 13 / 0 on interp. Offline close timing does not explain it; s2 still fails closed-loop with on-time teacher-forced closes. s1 counts are run-unstable.
5. **Validation loss vs rollout:** Best val L1 places `vis_both_s2` with the successful seeds while rollout success is 0/20. **Val L1 is not a reliable proxy for closed-loop success** in this setup.
6. **Gripper:** Policies learn *when* to close under teacher forcing; closed-loop failures are mostly hover-without-close (or never-approach for wrist), not early close.
7. **Vision dependence (diagnostic):** Black and other-scene images drop s0/s1 to **0/20**; swap cameras drops s0 to 0 and s1 to 4/20. Success under normal images depends on image content; that is not proof of cube localisation from pixels.

---

## Hypotheses (not established)

- Closed-loop hovering visits near-cube states outside the demo manifold, so the close action is poorly constrained there.
- Adding teacher-labelled closed-loop states (or otherwise covering that region) might improve seed stability — **not run**.

Do not treat these as results.

---

## Limitations

- Scripted teacher with privileged knowledge; sim only; DetachableJoint-style issues N/A here but still no real robot.
- Small N (3 seeds, 20 episodes/cell); large seed effects.
- Ablations and deep gripper traces focused on heldout_interp and on successful seeds for vision tests.
- Image ablations ≠ grounding proof; `other_scene` implementation detail (rotating freeze).
- Unrun optional architecture/augmentation/chunk experiments by agreement.

---

## Future work (outside this freeze)

1. Controlled coverage of near-cube closed-loop states (e.g. teacher-labelled policy rollouts) with architecture held fixed.
2. Fixed-frame `other_scene` ablation; ablations on seed 2; `heldout_far` traces.
3. More seeds or longer training only if tied to a specific hypothesis.
4. Real-robot or human-demo transfer — new project scope.

---

## Answers to the six research questions (compact)

| # | Question | Answer |
|---|---|---|
| 1 | Visual ACT learn pick-and-lift? | Yes for some `vis_both` seeds on interp; not reliable; poor far transfer. |
| 2 | vs privileged ACT? | Privileged fails (0/60); not an upper bound. |
| 3 | Camera config? | Only table+wrist shows success; single-camera profiles fail differently (approach vs close). |
| 4 | Seed variation? | Closed-loop execution gap, not offline close learning; s1 also noisy. |
| 5 | Val loss vs success? | Does not reliably predict rollout success. |
| 6 | Limitations? | Sim+scripted teacher, small N, diagnostic ablations, unrun optional axes — see above. |

---

## Final statement

Within the agreed Franka ACT completion plan, the experimental programme is **finished**. The durable result is not a high success rate; it is a documented gap between **teacher-forced competence** and **closed-loop execution**, plus diagnostic evidence that successful two-camera runs use image input, while privileged state alone does not solve the task under this protocol.

Primary analysis entry points: `docs/STEP1_GRIPPER_FAILURE_ANALYSIS.md`, `docs/STEP2_VISUAL_ABLATION_ANALYSIS.md`, `docs/STEP3_CROSS_EXPERIMENT_ANALYSIS.md`, `docs/PHASE2_FINAL_REPORT.md`.
