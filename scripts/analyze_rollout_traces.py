"""Closed-loop gripper analysis from per-step rollout traces (`--save-traces`) against the teacher's demonstrations.

    PYTHONPATH= .venv/bin/python scripts/analyze_rollout_traces.py --tag phase2_gripper_closedloop_v1 \
        [--suffix _traces] [--ablate none]

Per episode (trace columns: eef_pos 0:3, finger_pos 3:5, object_pos 5:8, command 8:16, gripper command = column 15):
first close command and the hand-to-cube distance / hand height above the cube when it is issued, closest approach, time spent
inside the teacher's closing zone, whether the hand went closer to the cube than ANY teacher demonstration ever did, and a closure
verdict: never_in_zone, in_zone_never_closed, closed_early, closed_on_target (+ lifted or not). Compared with the teacher's own
numbers from the raw demonstrations. Writes outputs/metrics/<tag>.json and outputs/figures/<tag>/*.png; refuses to overwrite.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from dataset.demo_io import read_episodes  # noqa: E402

EXP = REPO / "outputs" / "metrics" / "experiments"
RAW = REPO / "data" / "raw" / "sim_lift_visual_demos.hdf5"
RUNS = ["priv_state", "vis_table", "vis_both", "vis_wrist"]
ZONE_MM = 15.0  # "in the closing zone": the teacher closes at 9.3-10.0 mm; 15 mm leaves margin


def teacher_reference() -> dict:
    d_all, dxy_close, dz_close, dist_close = [], [], [], []
    for ep in read_episodes(RAW):
        rel = ep.obs["eef_pos"] - ep.obs["object_pos"]
        d = np.linalg.norm(rel, axis=1)
        t = int(np.flatnonzero(ep.actions[:, -1] < 0)[0])
        d_all.append(d.min())
        dist_close.append(d[t] * 1000)
        dxy_close.append(np.linalg.norm(rel[t, :2]) * 1000)
        dz_close.append(rel[t, 2] * 1000)
    return {"min_dist_any_demo_mm": float(np.min(d_all) * 1000), "closest_approach_mm_mean": float(np.mean(d_all) * 1000),
            "dist_at_close_mm_mean": float(np.mean(dist_close)), "xy_offset_at_close_mm_mean": float(np.mean(dxy_close)), "dz_above_cube_centre_at_close_mm_mean": float(np.mean(dz_close))}


def analyse_episode(tr: np.ndarray, outcome: str, ref_min_mm: float) -> dict:
    eef, finger, obj, act = tr[:, 0:3], tr[:, 3:5], tr[:, 5:8], tr[:, 8:16]
    rel = eef - obj
    d = np.linalg.norm(rel, axis=1) * 1000
    closed = np.flatnonzero(act[:, -1] < 0)
    t_close = int(closed[0]) if len(closed) else None
    tmin = int(d.argmin())
    in_zone = d < ZONE_MM
    out = {
        "outcome": outcome, "steps": len(tr), "closest_mm": float(d.min()), "t_closest": tmin,
        "hand_dz_at_closest_mm": float(rel[tmin, 2] * 1000), "hand_xy_offset_at_closest_mm": float(np.linalg.norm(rel[tmin, :2]) * 1000),
        "steps_in_zone": int(in_zone.sum()), "steps_below_teacher_min": int((d < ref_min_mm).sum()),
        "first_close_cmd_step": t_close, "dist_at_first_close_cmd_mm": None if t_close is None else float(d[t_close]),
        "close_cmd_steps": int(len(closed)), "max_finger_mean_mm": float(finger.mean(1).max() * 1000), "min_finger_mean_mm": float(finger.mean(1).min() * 1000),
        "mean_gripper_cmd_in_zone": float(act[in_zone, -1].mean()) if in_zone.any() else None,
        "final_dist_mm": float(d[-1]), "final_dz_mm": float(rel[-1, 2] * 1000), "final_xy_offset_mm": float(np.linalg.norm(rel[-1, :2]) * 1000),
        "t_first_below_40mm": int(np.flatnonzero(d < 40)[0]) if (d < 40).any() else None,
        "hand_speed_mm_per_step_near_closest": float(np.linalg.norm(np.diff(eef[max(tmin - 3, 0) : tmin + 1], axis=0), axis=1).mean() * 1000) if tmin > 0 else None,
    }
    if outcome == "success":
        out["verdict"] = "success"
    elif t_close is None:
        out["verdict"] = "in_zone_never_closed" if in_zone.any() else "never_in_zone"
    elif d[t_close] > ZONE_MM:
        out["verdict"] = "closed_early"
    else:
        out["verdict"] = "closed_on_target_no_lift"
    out["went_closer_than_any_demo"] = bool(d.min() < ref_min_mm)
    return out


def load(run: str, ablate: str, suffix: str):
    name = f"{run}__heldout_interp__{ablate}__replan{suffix}"
    f = EXP / f"{name}.json"
    if not f.exists():
        return None
    meta = json.loads(f.read_text())
    tf = REPO / meta["traces"]["file"] if meta.get("traces") else None
    return meta, (np.load(tf) if tf and tf.exists() else None)


def agg(rows: list[dict], key: str):
    v = [r[key] for r in rows if r[key] is not None]
    return {"n": len(v), "median": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v))} if v else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--suffix", default="_traces")
    ap.add_argument("--ablate", default="none")
    ap.add_argument("--runs", nargs="+", default=None, help="full run names (default: all 12 headline checkpoints)")
    a = ap.parse_args()
    out_json = REPO / "outputs" / "metrics" / f"{a.tag}.json"
    figdir = REPO / "outputs" / "figures" / a.tag
    if out_json.exists():
        raise SystemExit(f"{out_json} exists; use a new --tag")
    ref = teacher_reference()
    print("[teacher]", {k: round(v, 2) for k, v in ref.items()})
    runs = a.runs or [f"{b}_s{s}" for b in RUNS for s in (0, 1, 2)]
    res, per_run_rows = {}, {}
    for run in runs:
        got = load(run, a.ablate, a.suffix)
        if got is None or got[1] is None:
            print(f"[{run}] no traces")
            continue
        meta, tr = got
        rows = []
        for e in meta["episodes"]:
            r = analyse_episode(tr[f"ep{e['episode']:02d}"], e["outcome"], ref["min_dist_any_demo_mm"])
            r["episode"] = e["episode"]
            rows.append(r)
        per_run_rows[run] = (rows, tr)
        verdicts = {}
        for r in rows:
            verdicts[r["verdict"]] = verdicts.get(r["verdict"], 0) + 1
        fails = [r for r in rows if r["outcome"] != "success"]
        wins = [r for r in rows if r["outcome"] == "success"]
        res[run] = {
            "n": len(rows), "successes": len(wins), "verdicts": verdicts,
            "failed_went_closer_than_any_demo": sum(r["went_closer_than_any_demo"] for r in fails), "failed": len(fails),
            "success_stats": {k: agg(wins, k) for k in ("closest_mm", "first_close_cmd_step", "dist_at_first_close_cmd_mm", "t_first_below_40mm", "hand_speed_mm_per_step_near_closest")},
            "failed_stats": {k: agg(fails, k) for k in ("closest_mm", "steps_in_zone", "steps_below_teacher_min", "hand_dz_at_closest_mm", "hand_xy_offset_at_closest_mm",
                                                        "mean_gripper_cmd_in_zone", "final_dist_mm", "final_xy_offset_mm", "t_first_below_40mm", "hand_speed_mm_per_step_near_closest")},
            "episodes": rows,
        }
        print(f"[{run}] {verdicts}; failed that went closer than any demo ({ref['min_dist_any_demo_mm']:.1f} mm): {res[run]['failed_went_closer_than_any_demo']}/{len(fails)}", flush=True)
    out_json.write_text(json.dumps({"teacher_reference": ref, "zone_mm": ZONE_MM, "ablate": a.ablate, "runs": res}, indent=1))

    # figures
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir.mkdir(parents=True, exist_ok=True)
    names = list(per_run_rows)
    if names:
        cols = 3
        fig, axes = plt.subplots((len(names) + cols - 1) // cols, cols, figsize=(5 * cols, 3.2 * ((len(names) + cols - 1) // cols)), squeeze=False)
        for ax, run in zip(axes.ravel(), names):
            rows, tr = per_run_rows[run]
            for r in rows:
                t = tr[f"ep{r['episode']:02d}"]
                d = np.linalg.norm(t[:, 0:3] - t[:, 5:8], axis=1) * 1000
                ax.plot(d, color="tab:green" if r["outcome"] == "success" else "tab:red", lw=0.7, alpha=0.7)
                if r["first_close_cmd_step"] is not None:
                    ax.plot(r["first_close_cmd_step"], d[r["first_close_cmd_step"]], "k.", ms=4)
            ax.axhline(ref["dist_at_close_mm_mean"], color="k", ls="--", lw=0.8)
            ax.axhline(ref["min_dist_any_demo_mm"], color="tab:blue", ls=":", lw=0.8)
            ax.set(title=f"{run}: {res[run]['successes']}/{res[run]['n']}", ylim=(0, 120), xlabel="step", ylabel="hand-cube [mm]")
        for ax in axes.ravel()[len(names):]:
            ax.axis("off")
        fig.suptitle("Closed loop: hand-cube distance (green = success, red = failure; black dot = first close command; dashed = teacher closes here; dotted = closest any demo ever got)", fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / "distance_traces.png", dpi=110)
        plt.close(fig)
    print(f"-> {out_json}\n-> {figdir}")


if __name__ == "__main__":
    main()
