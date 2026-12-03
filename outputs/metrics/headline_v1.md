# Headline Franka runs: ablation `none`

One row per trained checkpoint (best validation step) and held-out spawn, 20 closed-loop episodes each, replan every step, simulator seed 1000+train seed.

| run | spawn | seed | best step | val L1 | success | Wilson 95% | categories | eps with close cmd near cube | mean close-cmd frac | failed: min hand-cube [mm] | rollout [s] | peak GPU [MiB] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| priv_state_s0 | heldout_interp | 0 | 2750 | 0.0338 | 0/20 | [0%, 16%] | never_approached:1, no_grasp_attempt:19 | 0/20 | 0.039 | 8 | 201.1 | 3062 |
| priv_state_s0 | heldout_far | 0 | 2750 | 0.0338 | 0/20 | [0%, 16%] | missed_grasp:1, never_approached:15, no_grasp_attempt:4 | 1/20 | 0.460 | 17 | 204.1 | 3062 |
| priv_state_s1 | heldout_interp | 1 | 3000 | 0.0321 | 0/20 | [0%, 16%] | no_grasp_attempt:20 | 0/20 | 0.000 | 15 | 197.8 | 3062 |
| priv_state_s1 | heldout_far | 1 | 3000 | 0.0321 | 0/20 | [0%, 16%] | never_approached:2, no_grasp_attempt:18 | 0/20 | 0.079 | 18 | 200.4 | 3062 |
| priv_state_s2 | heldout_interp | 2 | 2500 | 0.0320 | 0/20 | [0%, 16%] | no_grasp_attempt:20 | 0/20 | 0.000 | 9 | 200.4 | 3062 |
| priv_state_s2 | heldout_far | 2 | 2500 | 0.0320 | 0/20 | [0%, 16%] | missed_grasp:3, never_approached:13, no_grasp_attempt:4 | 3/20 | 0.590 | 9 | 205.3 | 2982 |
| vis_table_s0 | heldout_interp | 0 | 3000 | 0.0338 | 0/20 | [0%, 16%] | no_grasp_attempt:20 | 0/20 | 0.000 | 4 | 238.2 | 3076 |
| vis_table_s0 | heldout_far | 0 | 3000 | 0.0338 | 0/20 | [0%, 16%] | missed_grasp:4, never_approached:16 | 4/20 | 0.306 | 36 | 237.8 | 3076 |
| vis_table_s1 | heldout_interp | 1 | 2500 | 0.0327 | 0/20 | [0%, 16%] | no_grasp_attempt:20 | 0/20 | 0.000 | 1 | 239.2 | 3140 |
| vis_table_s1 | heldout_far | 1 | 2500 | 0.0327 | 0/20 | [0%, 16%] | never_approached:9, no_grasp_attempt:11 | 0/20 | 0.000 | 2 | 239.5 | 3140 |
| vis_table_s2 | heldout_interp | 2 | 2750 | 0.0296 | 0/20 | [0%, 16%] | no_grasp_attempt:20 | 0/20 | 0.000 | 8 | 239.1 | 3140 |
| vis_table_s2 | heldout_far | 2 | 2750 | 0.0296 | 0/20 | [0%, 16%] | missed_grasp:2, never_approached:18 | 2/20 | 0.198 | 37 | 237.8 | 3140 |
| vis_both_s0 | heldout_interp | 0 | 3000 | 0.0251 | 9/20 | [26%, 66%] | no_grasp_attempt:11, success:9 | 9/20 | - | 5 | - | - |
| vis_both_s0 | heldout_far | 0 | 3000 | 0.0251 | 4/20 | [8%, 42%] | never_approached:4, no_grasp_attempt:12, success:4 | 4/20 | 0.028 | 8 | 328.0 | 3156 |
| vis_both_s1 | heldout_interp | 1 | 2500 | 0.0234 | 13/20 | [43%, 82%] | no_grasp_attempt:7, success:13 | 13/20 | 0.150 | 3 | 153.8 | 3140 |
| vis_both_s1 | heldout_far | 1 | 2500 | 0.0234 | 0/20 | [0%, 16%] | never_approached:5, no_grasp_attempt:15 | 0/20 | 0.000 | 9 | 270.5 | 3140 |
| vis_both_s2 | heldout_interp | 2 | 2750 | 0.0269 | 0/20 | [0%, 16%] | never_approached:2, no_grasp_attempt:18 | 0/20 | 0.000 | 7 | 248.9 | 3156 |
| vis_both_s2 | heldout_far | 2 | 2750 | 0.0269 | 0/20 | [0%, 16%] | never_approached:11, no_grasp_attempt:9 | 0/20 | 0.000 | 5 | 261.2 | 3140 |
| vis_wrist_s0 | heldout_interp | 0 | 3000 | 0.0427 | 0/20 | [0%, 16%] | never_approached:15, no_grasp_attempt:5 | 0/20 | 0.000 | 10 | 246.8 | 3140 |
| vis_wrist_s0 | heldout_far | 0 | 3000 | 0.0427 | 0/20 | [0%, 16%] | never_approached:20 | 0/20 | 0.000 | 99 | 238.5 | 3125 |
| vis_wrist_s1 | heldout_interp | 1 | 2500 | 0.0447 | 0/20 | [0%, 16%] | never_approached:14, no_grasp_attempt:6 | 0/20 | 0.000 | 10 | 235.1 | 3125 |
| vis_wrist_s1 | heldout_far | 1 | 2500 | 0.0447 | 0/20 | [0%, 16%] | never_approached:20 | 0/20 | 0.000 | 85 | 233.8 | 3140 |
| vis_wrist_s2 | heldout_interp | 2 | 2750 | 0.0431 | 0/20 | [0%, 16%] | never_approached:17, no_grasp_attempt:3 | 0/20 | 0.077 | 15 | 238.3 | 3140 |
| vis_wrist_s2 | heldout_far | 2 | 2750 | 0.0431 | 0/20 | [0%, 16%] | never_approached:20 | 0/20 | 0.005 | 79 | 237.4 | 3060 |

## Pooled over training seeds (episodes pooled; the interval ignores seed-to-seed variation, per-seed counts are shown)

| run | spawn | success | Wilson 95% | per seed | gap vs priv_state (Newcombe 95%) |
|---|---|---|---|---|---|
| priv_state | heldout_interp | 0/60 = 0% | [0%, 6%] | 0/20 0/20 0/20 | - |
| priv_state | heldout_far | 0/60 = 0% | [0%, 6%] | 0/20 0/20 0/20 | - |
| vis_table | heldout_interp | 0/60 = 0% | [0%, 6%] | 0/20 0/20 0/20 | +0% [-6%, +6%] |
| vis_table | heldout_far | 0/60 = 0% | [0%, 6%] | 0/20 0/20 0/20 | +0% [-6%, +6%] |
| vis_both | heldout_interp | 22/60 = 37% | [26%, 49%] | 9/20 13/20 0/20 | +37% [+24%, +49%] |
| vis_both | heldout_far | 4/60 = 7% | [3%, 16%] | 4/20 0/20 0/20 | +7% [-1%, +16%] |
| vis_wrist | heldout_interp | 0/60 = 0% | [0%, 6%] | 0/20 0/20 0/20 | +0% [-6%, +6%] |
| vis_wrist | heldout_far | 0/60 = 0% | [0%, 6%] | 0/20 0/20 0/20 | +0% [-6%, +6%] |
