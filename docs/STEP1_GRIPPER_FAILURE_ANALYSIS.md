# Step 1: Offline gripper and failure analysis

Status: 2026-12-03. **No new training or rollouts.** All numbers come from files already under `outputs/metrics/`.

Sources:
- Teacher + teacher-forced predictions: `outputs/metrics/phase2_gripper_offline_v1.json` (`scripts/analyze_gripper_closure.py`)
- Closed-loop traces (held-out interpolation): `outputs/metrics/phase2_gripper_closedloop_v1.json` (`scripts/analyze_rollout_traces.py`, suffix `_traces`)
- Headline rollouts: `outputs/metrics/experiments/*__heldout_interp__none__replan.json`
- Inventory checked: 12 checkpoints, 12 trace JSONs, 200 demos converted, offline + closed-loop analyses already present

---

## 1. What the teacher does

| Quantity | Value |
|---|---|
| Demonstrations that close | 200 / 200 |
| Close step | 65.2 ± 0.5 (range 64–67) |
| Hand–cube distance at close | 9.65 ± 0.19 mm (min 9.32, max 9.99) |
| Closest approach in any demo | **8.27 mm** (never closer) |
| Steps within 10 mm before close | **0** |
| Reopen after close | 0 |

The close decision sits at the edge of the demonstration distribution: the hand reaches ~9.3–10.0 mm and closes immediately. There is no hovering and no states closer than 8.3 mm.

---

## 2. Does the policy learn *when* to close? (teacher forcing)

On the 40 validation episodes, with recorded observations (no compounding error), **every** checkpoint of every profile predicts the first close within the ±3-step tolerance in **40/40** episodes (`never` 0, `early` 0, `late` 0).

| Checkpoint | Lag (pred − teacher) | Gripper sign agreement | Median dist at first predicted close (mm) | Pos. error near close (mm) |
|---|---|---|---|---|
| priv_state s0/s1/s2 | +0.95 to +1.00 | 0.987–0.988 | ~9.05 | 32–36 |
| vis_table s0/s1/s2 | +1.00 | 0.986–0.992 | ~9.05 | 22–24 |
| **vis_both s0** | **−0.53** | **0.994** | **9.96** | **10.2** |
| **vis_both s1** | **−0.03** | **0.995** | **9.76** | **8.2** |
| **vis_both s2** | **−0.12** | **0.995** | **9.78** | **8.3** |
| vis_wrist s0/s1/s2 | −0.40 to +0.60 | 0.992–0.997 | 9.2–9.9 | 9–20 |

Predicted gripper command: open (~+1) during approach → negative at and after the teacher close.

**Conclusion:** the close *decision* is learned under teacher forcing for all profiles, including the privileged reference and `vis_both_s2` (0/20 closed-loop). Offline timing does **not** separate successful seeds from failed ones.

`vis_both` also has the lowest position error near close (~8–10 mm vs 22–36 mm for table-only / priv_state). That correlates with closed-loop success better than gripper timing does.

---

## 3. What happens in closed loop (held-out interpolation traces)

Verdicts use a 15 mm zone around the cube.

| Run | Success | Main failure verdicts | Failed: median closest (mm) | Failed: steps in zone (median) | Failed episodes closer than any demo (8.3 mm) |
|---|---|---|---|---|---|
| priv_state s0 | 0 | in_zone_never_closed 11, never_in_zone 8 | 13.5 | 172 | 1 |
| priv_state s1 | 0 | never_in_zone 17 | 16.7 | 0 | 0 |
| priv_state s2 | 0 | in_zone_never_closed 10, never_in_zone 10 | 15.0 | 1 | 0 |
| vis_table s0 | 0 | **in_zone_never_closed 20** | 10.1 | 138 | 7 |
| vis_table s1 | 0 | in_zone_never_closed 19 | 7.5 | 113 | 12 |
| vis_table s2 | 0 | mix | 16.6 | 0 | 0 |
| **vis_both s0** | **9** | in_zone_never_closed 8, never_in_zone 3 | 10.4 | 24 | 5 |
| **vis_both s1** | **11*** | in_zone_never_closed 9 | 6.0 | 52 | 7 |
| **vis_both s2** | **0** | in_zone_never_closed 12, never_in_zone 8 | 12.5 | 40 | 4 |
| vis_wrist s0–s2 | 0 | **never_in_zone** (median closest 64–91 mm); s2 also 6 closed_early | 64–91 | 0 | 0 |

\*Trace rerun for `vis_both_s1` is 11/20; the headline file is 13/20. Seed 1 is not bit-reproducible (documented earlier). Use ~11–13/20 for that seed.

Successful `vis_both` episodes close at median **6.7–7.5 mm** from the cube centre — closer than any demonstration close (9.65 mm).

---

## 4. Failure mechanism by profile

### Privileged reference (`priv_state`) — 0/60 held-out interp
Not an upper bound. Failures are mostly hover-without-close or never entering the 15 mm zone. Teacher-forced close timing is correct; closed-loop position error near close is large (~32–36 mm offline). Losing vision is not the cause of the common close failure.

### Table-only (`vis_table`) — 0/60
Dominant closed-loop verdict: **in_zone_never_closed**. The hand often reaches 1–10 mm (many episodes closer than any demo) and never commands close. Approach works; **grasp timing / close trigger fails under distribution shift**.

### Wrist-only (`vis_wrist`) — 0/60
Dominant verdict: **never_in_zone** (hand stays ~6–9 cm away). Failure is **approach / spatial targeting**, not grasp timing. Seed 2 also closes early far from the cube (6 episodes).

### Two cameras (`vis_both`) — 22/60 headline (9, 13, 0 per seed)
Only profile with any success. Failures of the failing episodes match table-only: **in_zone_never_closed** (and some never_in_zone for s0/s2). Successes do close, at distances the demos never used.

---

## 5. Why seed variation (`vis_both` s0 / s1 / s2)?

| Evidence | s0 | s1 | s2 |
|---|---|---|---|
| Teacher-forced close | 40/40 on time | 40/40 on time | 40/40 on time |
| Offline pos. error near close | 10.2 mm | 8.2 mm | 8.3 mm |
| Closed-loop success (traces) | 9/20 | 11/20 | 0/20 |
| Failed median closest | 10.4 mm | 6.0 mm | 12.5 mm |
| Failed steps in 15 mm zone | 24 | 52 | 40 |

Offline metrics do **not** explain s2. s2 reaches the cube’s vicinity often (12/20 in-zone-never-closed) but never issues a successful close. The difference is **closed-loop execution of the close**, not whether the close label was learned on demo states.

Most likely mechanism (hypothesis, not a new experiment): the close policy is only constrained on states the teacher visits briefly (~9.3–10 mm). Closed-loop hovering at 4–15 mm is off the demonstration manifold; whether a seed still closes there is unstable across training seeds.

---

## 6. Approach vs grasp timing vs execution — summary

| Profile | Primary closed-loop failure mode |
|---|---|
| `vis_wrist` | Approach (never near the cube) |
| `vis_table`, `priv_state`, failed `vis_both` | Grasp timing: near cube, gripper stays open (`in_zone_never_closed` / `no_grasp_attempt`) |
| Successful `vis_both` episodes | Approach + close both work; close distance differs from the teacher |

Early close is rare (exceptions: 1× `priv_state_s0`, 6× `vis_wrist_s2`).

---

## 7. Step 1 deliverable (answers)

1. **Policies do learn when to close on demonstration states** (teacher forcing: 40/40 on time for all 12 checkpoints).
2. **Closed-loop failures are mostly not “never learned to close” in the BC sense**; they are **state-distribution / execution** failures near the cube, except wrist-only which fails earlier (approach).
3. **Privileged-state ACT is not better** than vision here (0/60); it shares the hover-without-close pattern.
4. **Seed gaps for `vis_both` are closed-loop**, not offline gripper timing; s2 looks like s0/s1 under teacher forcing and still gets 0/20.
5. **Validation L1 / offline close timing cannot rank rollout success** among these checkpoints.

---

## 8. What already exists for Step 2 (inventory only — not re-run here)

Ablation JSONs for `vis_both_s0` and `vis_both_s1` already exist:
`black`, `other_scene`, `swap_cameras` under `outputs/metrics/experiments/` and summary `outputs/metrics/phase2_visual_ablation_v1.json`.

Per the plan: use Step 1 findings to decide whether to **verify** those files as Step 2 or treat them as complete. No ablation was launched in this Step 1 pass.
