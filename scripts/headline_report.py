"""Report of the headline Franka runs (priv_state, vis_table, vis_both, vis_wrist): one row per checkpoint and condition.

    python scripts/headline_report.py --tag headline_v1 [--ablate none] [--runs priv_state vis_table vis_both vis_wrist]

Reads outputs/metrics/experiments/*.json (rollouts), outputs/checkpoints/act_<run>/best/metadata.json (best step, validation
L1), outputs/metrics/training_summary_<run>.json (train time, peak VRAM) and outputs/logs/overnight/resources.jsonl (rollout
wall time, peak whole-GPU memory). Missing things are printed as `-` or NOT RUN; nothing is filled in. Writes
outputs/metrics/<tag>.{json,md}; refuses to overwrite.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from policy.rollout_analysis import newcombe_difference, wilson_interval  # noqa: E402

EXP = REPO / "outputs" / "metrics" / "experiments"
SPAWNS = ["heldout_interp", "heldout_far"]


def resources() -> dict:
    f = REPO / "outputs" / "logs" / "overnight" / "resources.jsonl"
    out = {}
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            out[r["job"]] = r
    return out


def rollout_file(run: str, spawn: str, ablate: str, execution: str = "replan") -> Path:
    return EXP / f"{run}__{spawn}__{ablate}__{execution}.json"


def row(run: str, spawn: str, ablate: str, res: dict) -> dict | None:
    f = rollout_file(run, spawn, ablate)
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    eps = d["episodes"]
    k, n = sum(e["outcome"] == "success" for e in eps), len(eps)
    failed = [e for e in eps if e["outcome"] != "success"]
    meta = json.loads((REPO / "outputs/checkpoints" / f"act_{run}" / "best" / "metadata.json").read_text())
    tsum_f = REPO / "outputs/metrics" / f"training_summary_{run}.json"
    tsum = json.loads(tsum_f.read_text()) if tsum_f.exists() else {}
    fr = [e["close_cmd_fraction"] for e in eps if "close_cmd_fraction" in e]
    job = f"rollout_{run}__{spawn}__{ablate}__replan"
    return {
        "run": run, "spawn": spawn, "ablate": ablate, "train_seed": d.get("train_seed"),
        "best_step": meta["step"], "best_val_l1": meta.get("val_l1"), "episodes": n, "successes": k,
        "rate": k / n, "wilson95": wilson_interval(k, n), "categories": d["summary"]["categories"],
        "episodes_with_close_cmd_near_cube": sum(bool(e["closed_near_cube"]) for e in eps),
        "mean_close_cmd_fraction": statistics.mean(fr) if fr else None,
        "failed_min_hand_cube_m": min((e["closest_eef_to_cube_m"] for e in failed), default=None),
        "failed_median_closest_m": statistics.median(e["closest_eef_to_cube_m"] for e in failed) if failed else None,
        "rollout_wall_time_s": d.get("rollout_wall_time_s") or res.get(job, {}).get("wall_s"),
        "rollout_launch_wall_s": res.get(job, {}).get("wall_s"),
        "rollout_peak_gpu_mib": res.get(job, {}).get("peak_gpu_mib"),
        "train_time_s": tsum.get("train_time_s"), "train_peak_vram_mb": tsum.get("peak_vram_allocated_mb"),
        "observation_mode": d.get("observation_mode"), "privileged_inputs": d.get("privileged_inputs"),
        "videos": [v["path"] for v in d.get("videos", [])],
    }


def f2(x, p=3):
    return "-" if x is None else f"{x:.{p}f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ablate", default="none")
    ap.add_argument("--runs", nargs="+", default=["priv_state", "vis_table", "vis_both", "vis_wrist"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    a = ap.parse_args()
    out_json, out_md = REPO / "outputs/metrics" / f"{a.tag}.json", REPO / "outputs/metrics" / f"{a.tag}.md"
    if out_json.exists() or out_md.exists():
        raise SystemExit(f"{a.tag} exists; use a new --tag")
    res = resources()
    rows = []
    for base in a.runs:
        for s in a.seeds:
            for spawn in SPAWNS:
                r = row(f"{base}_s{s}", spawn, a.ablate, res)
                if r:
                    rows.append(r)
    L = [f"# Headline Franka runs: ablation `{a.ablate}`", "",
         "One row per trained checkpoint (best validation step) and held-out spawn, 20 closed-loop episodes each, replan every step, simulator seed 1000+train seed.", "",
         "| run | spawn | seed | best step | val L1 | success | Wilson 95% | categories | eps with close cmd near cube | mean close-cmd frac | failed: min hand-cube [mm] | rollout [s] | peak GPU [MiB] |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lo, hi = r["wilson95"]
        cats = ", ".join(f"{k}:{v}" for k, v in sorted(r["categories"].items()))
        mm = "-" if r["failed_min_hand_cube_m"] is None else f"{r['failed_min_hand_cube_m'] * 1000:.0f}"
        L.append(f"| {r['run']} | {r['spawn']} | {r['train_seed']} | {r['best_step']} | {f2(r['best_val_l1'], 4)} | {r['successes']}/{r['episodes']} | [{lo:.0%}, {hi:.0%}] | {cats} | "
                 f"{r['episodes_with_close_cmd_near_cube']}/{r['episodes']} | {f2(r['mean_close_cmd_fraction'])} | {mm} | {r['rollout_wall_time_s'] or '-'} | {r['rollout_peak_gpu_mib'] or '-'} |")
    L += ["", "## Pooled over training seeds (episodes pooled; the interval ignores seed-to-seed variation, per-seed counts are shown)", "",
          "| run | spawn | success | Wilson 95% | per seed | gap vs priv_state (Newcombe 95%) |", "|---|---|---|---|---|---|"]
    pooled = {}
    for base in a.runs:
        for spawn in SPAWNS:
            rs = [r for r in rows if r["run"].rsplit("_s", 1)[0] == base and r["spawn"] == spawn]
            if rs:
                pooled[(base, spawn)] = (sum(r["successes"] for r in rs), sum(r["episodes"] for r in rs), [f"{r['successes']}/{r['episodes']}" for r in rs], len(rs))
    for (base, spawn), (k, n, per, ns) in pooled.items():
        lo, hi = wilson_interval(k, n)
        g = "-"
        ref = pooled.get(("priv_state", spawn))
        if ref and base != "priv_state":
            d, dl, dh = newcombe_difference(k, n, ref[0], ref[1])
            g = f"{d:+.0%} [{dl:+.0%}, {dh:+.0%}]"
        note = "" if ns == len(a.seeds) else f" ({ns}/{len(a.seeds)} seeds)"
        L.append(f"| {base} | {spawn} | {k}/{n} = {k / n:.0%}{note} | [{lo:.0%}, {hi:.0%}] | {' '.join(per)} | {g} |")
    out_md.write_text("\n".join(L) + "\n")
    out_json.write_text(json.dumps({"rows": rows}, indent=2))
    print("\n".join(L))


if __name__ == "__main__":
    main()
