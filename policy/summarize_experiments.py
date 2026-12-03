"""Collect closed-loop rollout files into comparison tables with intervals.

    python policy/summarize_experiments.py [--out outputs/metrics/experiments_summary.md]

Reads outputs/metrics/experiments/<run>__<spawn>__<ablation>__<execution>[__variation].json (written by
`simulation/launch_simulation.py --mode rollout` on an experiment checkpoint). Anything without a file is
printed as NOT RUN; no cell is ever filled in from anywhere else.

Per run and condition the table pools the episodes of all training seeds and gives the Wilson 95%
interval of the pooled rate, plus each seed's own rate. The pooled interval treats episodes as
independent and so ignores seed-to-seed variation of the TRAINED model; the per-seed rates are there to
show how large that variation is. A gap whose interval overlaps zero, or that is smaller than the
seed-to-seed spread, is not a finding.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from policy.experiments import condition_tag, load_experiments, rollout_conditions, seeded_name  # noqa: E402
from policy.rollout_analysis import FAILURE_CATEGORIES, newcombe_difference, wilson_interval  # noqa: E402

METRICS = REPO_ROOT / "outputs" / "metrics"


def load_condition(run_base: str, seeds: list[int], cond: dict, root: Path = METRICS / "experiments") -> dict | None:
    """Pooled outcome of one run under one rollout condition, or None if no seed has been rolled out."""
    tag = condition_tag(cond)
    per_seed, cats = {}, {}
    for s in seeds:
        f = root / f"{seeded_name(run_base, s)}__{tag}.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        eps = d["episodes"]
        per_seed[s] = (sum(e["outcome"] == "success" for e in eps), len(eps))
        for e in eps:
            cats[e["category"]] = cats.get(e["category"], 0) + 1
    if not per_seed:
        return None
    k, n = sum(v[0] for v in per_seed.values()), sum(v[1] for v in per_seed.values())
    return {"k": k, "n": n, "rate": k / n, "wilson95": wilson_interval(k, n), "per_seed": per_seed, "categories": cats, "missing_seeds": [s for s in seeds if s not in per_seed]}


def fmt(c: dict | None) -> str:
    if c is None:
        return "NOT RUN"
    lo, hi = c["wilson95"]
    seeds = " ".join(f"{k}/{n}" for k, n in c["per_seed"].values())
    miss = f" (seeds missing: {c['missing_seeds']})" if c["missing_seeds"] else ""
    return f"{c['k']}/{c['n']} = {c['rate']:.0%} [{lo:.0%}, {hi:.0%}]; seeds {seeds}{miss}"


def gap(a: dict | None, b: dict | None) -> str:
    if a is None or b is None:
        return "NOT RUN"
    d, lo, hi = newcombe_difference(a["k"], a["n"], b["k"], b["n"])
    return f"{d:+.0%} [{lo:+.0%}, {hi:+.0%}]"


def summarize(exp_cfg: dict) -> tuple[str, dict]:
    seeds = [int(s) for s in exp_cfg["defaults"]["seeds"]]
    lines = ["# Visual-policy experiment results", "", "Cells read `successes/episodes = rate [Wilson 95%]; per-seed successes/episodes`. `NOT RUN` means no rollout file exists.", ""]
    data: dict = {}
    for cname, comp in exp_cfg["comparisons"].items():
        lines += [f"## {cname}", ""]
        ref = comp["reference"]
        conds = []
        for r in comp["runs"]:
            for c in rollout_conditions(exp_cfg, r):
                if condition_tag(c) not in [condition_tag(x) for x in conds]:
                    conds.append(c)
        for cond in conds:
            tag = condition_tag(cond)
            res = {r: load_condition(r, seeds, cond) for r in comp["runs"]}
            if all(v is None for v in res.values()):
                continue
            lines += [f"### condition `{tag}`", "", f"| run | success | gap vs `{ref}` |", "|---|---|---|"]
            for r in comp["runs"]:
                lines.append(f"| {r} | {fmt(res[r])} | {'-' if r == ref else gap(res[r], res[ref])} |")
            lines.append("")
            data.setdefault(cname, {})[tag] = {r: res[r] for r in comp["runs"]}
        if cname not in data:
            lines += ["NOT RUN: no rollout files for any run in this comparison.", ""]
    lines += ["## failure categories (pooled over all rollouts found)", "", "| run | " + " | ".join(FAILURE_CATEGORIES) + " |", "|---|" + "---|" * len(FAILURE_CATEGORIES)]
    for r in exp_cfg["runs"]:
        tot: dict[str, int] = {}
        for cond in rollout_conditions(exp_cfg, r):
            if cond.get("ablate", "none") != "none" or cond.get("light_intensity") is not None or cond.get("table_cam_shift") is not None:
                continue  # categories of perturbed runs are not failure modes of the policy itself
            c = load_condition(r, seeds, cond)
            for k, v in (c or {"categories": {}})["categories"].items():
                tot[k] = tot.get(k, 0) + v
        if tot:
            lines.append(f"| {r} | " + " | ".join(str(tot.get(k, 0)) for k in FAILURE_CATEGORIES) + " |")
    return "\n".join(lines) + "\n", data


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=str(METRICS / "experiments_summary.md"))
    a = p.parse_args()
    cfg = load_experiments(a.config) if a.config else load_experiments()
    text, _ = summarize(cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
