"""Summarise the held-out-interp visual ablations against the normal-image baselines.

Writes outputs/metrics/phase2_visual_ablation_v1.{json,md}. Baselines are the headline rollouts
(*__none__replan.json). Gripper-close fields come from the headline file when it has them, otherwise from the trace rerun
(*__none__replan_traces.json): the older vis_both_s0 headline predates close_cmd_fraction.
"""
import json, math, statistics as st
from pathlib import Path

E = Path("outputs/metrics/experiments")
OUT = Path("outputs/metrics/phase2_visual_ablation_v1")
SEEDS = ["s0", "s1"]
CONDS = ["none", "black", "other_scene", "swap_cameras"]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(seed, cond):
    if cond == "none":
        head = json.loads((E / f"vis_both_{seed}__heldout_interp__none__replan.json").read_text())
        traces = json.loads((E / f"vis_both_{seed}__heldout_interp__none__replan_traces.json").read_text())
        has_close = "close_cmd_fraction" in head["episodes"][0]
        return head["episodes"], (head["episodes"] if has_close else traces["episodes"])
    d = json.loads((E / f"vis_both_{seed}__heldout_interp__{cond}__replan.json").read_text())
    return d["episodes"], d["episodes"]


rows, summary = [], {}
for seed in SEEDS:
    for cond in CONDS:
        eps, close_src = load(seed, cond)
        n = len(eps)
        k = sum(e["outcome"] == "success" for e in eps)
        lo, hi = wilson(k, n)
        cats = {}
        for e in eps:
            cats[e["category"]] = cats.get(e["category"], 0) + 1
        close_frac = st.mean(e.get("close_cmd_fraction", 0.0) for e in close_src)
        closest_fail = [e["closest_eef_to_cube_m"] * 1000 for e in eps if e["outcome"] != "success"]
        rec = dict(seed=seed, condition=cond, successes=k, episodes=n, rate=k / n,
                   wilson95=[lo, hi], categories=cats, mean_gripper_close_fraction=close_frac,
                   median_closest_failed_mm=st.median(closest_fail) if closest_fail else None)
        rows.append(rec)
        summary[f"{seed}_{cond}"] = rec

OUT.with_suffix(".json").write_text(json.dumps({"rows": rows}, indent=2))
lines = ["| Seed | Condition | Success | Wilson 95% | Failure categories | Mean gripper-close fraction | Median closest failed (mm) |",
         "|---|---|---|---|---|---|---|"]
for r in rows:
    cats = ", ".join(f"{c} {v}" for c, v in sorted(r["categories"].items()))
    med = "-" if r["median_closest_failed_mm"] is None else f"{r['median_closest_failed_mm']:.1f}"
    lines.append(f"| {r['seed']} | {r['condition']} | {r['successes']}/{r['episodes']} | "
                 f"{100*r['wilson95'][0]:.0f}-{100*r['wilson95'][1]:.0f}% | {cats} | "
                 f"{r['mean_gripper_close_fraction']:.3f} | {med} |")
OUT.with_suffix(".md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
print("->", OUT.with_suffix(".json"), OUT.with_suffix(".md"))
