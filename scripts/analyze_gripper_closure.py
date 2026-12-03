"""Offline analysis of the gripper-close decision: what the teacher does, and what each trained checkpoint predicts for it.

    PYTHONPATH= HF_DATASETS_CACHE=$PWD/.cache/huggingface/datasets .venv/bin/python scripts/analyze_gripper_closure.py \
        --tag phase2_gripper_offline_v1

Nothing is trained or changed; no simulator. Checkpoints are only loaded for inference.

A. Teacher (all 200 demonstrations of data/raw/sim_lift_visual_demos.hdf5): step of the first close command, hand-to-cube distance
   and hand height when it is issued, how long the hand spends within 4 / 2 / 1 cm of the cube before closing, share of frames
   labelled "close".
B. Teacher-forced predictions of every headline checkpoint (3 profiles x ... x 3 seeds) on the 40 validation episodes (cube
   positions never trained on) and 40 training episodes: for every frame the policy sees the RECORDED observation and predicts
   the action chunk; the first action is what a replan-every-step rollout would execute. Reported against the teacher's label:
   first predicted close step relative to the teacher's (never / early / on time / late), predicted gripper value in windows around
   the teacher's close step, 20-step chunk agreement, position error of the predicted target near closure.
Teacher forcing removes compounding error: it tells what the network has learned about the decision, not how it behaves closed loop
(see analyze_rollout_traces.py for that).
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
from dataset.process_dataset import ACTION, ENV_STATE, STATE, load_episodes  # noqa: E402
from policy.inference import IMAGE_PREFIX, ACTInference  # noqa: E402

RAW = REPO / "data" / "raw" / "sim_lift_visual_demos.hdf5"
DATASET = REPO / "data" / "lerobot" / "lift_vis_both"
CKPT = REPO / "outputs" / "checkpoints"
RUNS = ["priv_state", "vis_table", "vis_both", "vis_wrist"]
WINDOWS = {"far_before(-30..-11)": (-30, -11), "approach(-10..-3)": (-10, -3), "just_before(-2..-1)": (-2, -1), "at_close(0..2)": (0, 2), "holding(3..10)": (3, 10)}


def teacher_stats(raw_eps) -> dict:
    rows = []
    for ep in raw_eps:
        g = ep.actions[:, -1]
        closed = np.flatnonzero(g < 0)
        if len(closed) == 0:
            rows.append({"closes": False})
            continue
        t = int(closed[0])
        d = np.linalg.norm(ep.obs["eef_pos"] - ep.obs["object_pos"], axis=1)
        within = lambda r: int(np.sum(d[:t] < r))  # noqa: E731
        rows.append({
            "closes": True, "t_close": t, "steps": len(ep), "dist_at_close_mm": float(d[t] * 1000), "min_dist_before_close_mm": float(d[: t + 1].min() * 1000),
            "hand_z_at_close_mm": float(ep.obs["eef_pos"][t, 2] * 1000), "steps_within_40mm_before_close": within(0.04),
            "steps_within_20mm_before_close": within(0.02), "steps_within_10mm_before_close": within(0.01),
            "closed_fraction_of_episode": float(len(closed) / len(ep)), "reopens": bool(np.any(g[t:] > 0)),
            "finger_mean_at_close_mm": float(ep.obs["finger_pos"][t].mean() * 1000),
        })
    ok = [r for r in rows if r["closes"]]

    def q(key):
        v = np.array([r[key] for r in ok], dtype=float)
        return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "p50": float(np.median(v)), "max": float(v.max())}

    return {"episodes": len(rows), "episodes_that_close": len(ok), "reopen_after_close": int(sum(r["reopens"] for r in ok)),
            **{k: q(k) for k in ("t_close", "steps", "dist_at_close_mm", "min_dist_before_close_mm", "hand_z_at_close_mm", "steps_within_40mm_before_close",
                                 "steps_within_20mm_before_close", "steps_within_10mm_before_close", "closed_fraction_of_episode", "finger_mean_at_close_mm")},
            "per_episode_t_close": [r.get("t_close") for r in rows]}


def frames_for(inf: ACTInference, ep: dict, obj: np.ndarray, rows: np.ndarray) -> dict:
    frames = {STATE: ep[STATE][rows]}
    if inf.env_state_keys:
        frames[ENV_STATE] = obj[rows].astype(np.float32)
    for cam in inf.image_keys:
        frames[IMAGE_PREFIX + cam] = ep[IMAGE_PREFIX + cam][rows]
    return frames


def predict_episode(inf: ACTInference, ep: dict, obj: np.ndarray, bs: int = 64) -> np.ndarray:
    n = len(ep[STATE])
    out = []
    for s in range(0, n, bs):
        out.append(inf.predict_chunks(frames_for(inf, ep, obj, np.arange(s, min(s + bs, n)))))
    return np.concatenate(out)  # (T, chunk, 8)


def episode_metrics(pred: np.ndarray, label: np.ndarray, dist: np.ndarray) -> dict:
    t_teacher = int(np.flatnonzero(label[:, -1] < 0)[0])
    p0 = pred[:, 0, -1]
    closes = np.flatnonzero(p0 < 0)
    t_pred = int(closes[0]) if len(closes) else None
    out = {"t_teacher": t_teacher, "t_pred_first_close": t_pred, "lag_steps": None if t_pred is None else t_pred - t_teacher,
           "dist_at_first_pred_close_mm": None if t_pred is None else float(dist[t_pred] * 1000),
           "pred_close_steps": int(len(closes)), "teacher_close_steps": int(np.sum(label[:, -1] < 0)),
           "pred_gripper_min": float(p0.min())}
    for name, (a, b) in WINDOWS.items():
        lo, hi = max(t_teacher + a, 0), min(t_teacher + b, len(p0) - 1)
        out[f"mean_pred_gripper[{name}]"] = float(p0[lo : hi + 1].mean()) if hi >= lo else None
    # position error of the first predicted action vs the label, in the window around closure
    lo, hi = max(t_teacher - 5, 0), min(t_teacher + 5, len(p0) - 1)
    out["pos_err_mm_near_close"] = float(np.linalg.norm(pred[lo : hi + 1, 0, :3] - label[lo : hi + 1, :3], axis=1).mean() * 1000)
    out["pos_err_mm_all"] = float(np.linalg.norm(pred[:, 0, :3] - label[:, :3], axis=1).mean() * 1000)
    # whole-chunk gripper agreement (sign) against the label chunk, over all frames that have a full chunk
    n_full = len(label) - pred.shape[1] + 1
    if n_full > 0:
        idx = np.arange(n_full)[:, None] + np.arange(pred.shape[1])[None]
        out["chunk_gripper_sign_agreement"] = float(np.mean(np.sign(pred[:n_full, :, -1]) == np.sign(label[:, -1][idx])))
    return out


def classify(lag: int | None, tol: int = 3) -> str:
    if lag is None:
        return "never"
    return "early" if lag < -tol else "late" if lag > tol else "on_time"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--train-episodes", type=int, default=40, help="training episodes to compare with the validation ones")
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    out_json = REPO / "outputs" / "metrics" / f"{a.tag}.json"
    if out_json.exists():
        raise SystemExit(f"{out_json} exists; use a new --tag")

    raw = list(read_episodes(RAW))
    teacher = teacher_stats(raw)
    print(f"[teacher] {teacher['episodes_that_close']}/{teacher['episodes']} close; t_close {teacher['t_close']['mean']:.1f}+-{teacher['t_close']['std']:.1f}, "
          f"dist at close {teacher['dist_at_close_mm']['mean']:.1f} mm, steps within 10 mm before close {teacher['steps_within_10mm_before_close']['mean']:.1f}")

    split = json.loads((DATASET / "split.json").read_text())
    val_ids, train_ids = list(split["val"]), list(split["train"])[: a.train_episodes]
    eps = load_episodes(DATASET, "local/lift_vis_both")
    obj = {i: raw[i].obs["object_pos"] for i in range(len(raw))}
    dist = {i: np.linalg.norm(raw[i].obs["eef_pos"] - raw[i].obs["object_pos"], axis=1) for i in range(len(raw))}

    results = {}
    for base in RUNS:
        for s in a.seeds:
            run = f"{base}_s{s}"
            inf = ACTInference(CKPT / f"act_{run}" / "best", device=a.device)
            res = {}
            for split_name, ids in (("val", val_ids), ("train", train_ids)):
                per = []
                for i in ids:
                    pred = predict_episode(inf, eps[i], obj[i])
                    m = episode_metrics(pred, eps[i][ACTION], dist[i])
                    m["episode"] = i
                    m["category"] = classify(m["lag_steps"])
                    per.append(m)
                cats = {c: sum(m["category"] == c for m in per) for c in ("never", "early", "on_time", "late")}
                lags = [m["lag_steps"] for m in per if m["lag_steps"] is not None]
                res[split_name] = {
                    "episodes": len(per), "categories": cats,
                    "lag_steps_mean": float(np.mean(lags)) if lags else None, "lag_steps_median": float(np.median(lags)) if lags else None,
                    "mean_pos_err_mm_near_close": float(np.mean([m["pos_err_mm_near_close"] for m in per])),
                    "mean_pos_err_mm_all": float(np.mean([m["pos_err_mm_all"] for m in per])),
                    "chunk_gripper_sign_agreement": float(np.mean([m["chunk_gripper_sign_agreement"] for m in per if "chunk_gripper_sign_agreement" in m])),
                    "window_mean_pred_gripper": {w: float(np.mean([m[f"mean_pred_gripper[{w}]"] for m in per if m[f"mean_pred_gripper[{w}]"] is not None])) for w in WINDOWS},
                    "dist_at_first_pred_close_mm_median": float(np.median([m["dist_at_first_pred_close_mm"] for m in per if m["dist_at_first_pred_close_mm"] is not None])) if lags else None,
                    "per_episode": per,
                }
            results[run] = res
            v = res["val"]
            print(f"[{run}] val: {v['categories']}, median lag {v['lag_steps_median']}, pos err near close {v['mean_pos_err_mm_near_close']:.1f} mm, "
                  f"pred gripper at_close {v['window_mean_pred_gripper']['at_close(0..2)']:+.2f} / just_before {v['window_mean_pred_gripper']['just_before(-2..-1)']:+.2f}", flush=True)
            del inf
    out_json.write_text(json.dumps({"teacher": teacher, "checkpoints": results, "tolerance_steps": 3,
                                    "note": "teacher-forced: recorded observations, no compounding error; lag = first predicted close step minus teacher's"}, indent=1))
    print(f"-> {out_json}")


if __name__ == "__main__":
    main()
