"""Do the converted action labels describe the behaviour the scripted teacher actually performed?

    .venv/bin/python scripts/analyze_action_semantics.py data/raw/smoke/sim_lift_visual_smoke_5ep_with_failures.hdf5 \
        --tag phase2_stage2_semantics [--profile lift_vis_both] [--target-stats data/raw/sim_lift_scripted_demos.hdf5]

Reads a raw teacher file (it needs the privileged fields: this is an offline label audit, not policy input),
applies the profile's relabelling exactly as `dataset/process_dataset.py` does, and compares
  RAW      what the teacher commanded and what the robot then did, with
  LABEL    what the converted dataset says the action is.
Reported per episode: phase boundaries in both versions, how many steps were relabelled and by how much, how far
the hand moved sideways while the label says "straight up", and how much sideways motion the 20-step label
chunks contain. `--target-stats` additionally checks whether the random lift target (the label the teacher
actually used) can be predicted from anything a visual policy sees.

Writes outputs/metrics/<tag>.json and outputs/figures/<tag>/action_semantics.png. Refuses to overwrite a tag.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataset.demo_io import read_episodes  # noqa: E402
from dataset.process_dataset import episode_to_frames, get_profile, label_keys, load_train_config  # noqa: E402

KEYS = ["eef_pos", "object_pos", "target_pos", "joint_pos"]
CHUNK = 20


def first(mask: np.ndarray):
    idx = np.flatnonzero(mask)
    return int(idx[0]) if len(idx) else None


def analyse_episode(prof: dict, ep, fps: int, chunk: int = CHUNK) -> dict:
    ep.obs["finger_pos"] = ep.obs["joint_pos"][:, -2:]
    raw = ep.actions
    # labels do not depend on images; drop them so the audit does not load pixels
    lab = episode_to_frames(dict(prof, image_keys=[]), ep)["action"]
    eef, cube, tgt = ep.obs["eef_pos"], ep.obs["object_pos"], ep.obs["target_pos"]
    T = len(raw)
    raw_closed = raw[:, -1] < 0
    raw_lift = raw_closed & (np.linalg.norm(raw[:, :3] - tgt, axis=1) < 1e-5)
    fixed_z = prof.get("vertical_lift_fixed_z")
    lab_lift = np.abs(lab[:, 2] - fixed_z) < 1e-6 if fixed_z is not None else np.zeros(T, bool)
    lab_closed = lab[:, -1] < 0
    changed = np.abs(lab - raw).max(axis=1) > 1e-6

    r_close, r_lift = first(raw_closed), first(raw_lift)
    l_close, l_lift = first(lab_closed), first(lab_lift)
    out = {
        "success": bool(ep.success),
        "termination": ep.termination,
        "steps": T,
        "raw_close_cmd_step": r_close,
        "raw_lift_cmd_step": r_lift,
        "label_close_cmd_step": l_close,
        "label_lift_cmd_step": l_lift,
        "steps_changed_by_relabel": int(changed.sum()),
        "steps_closed_in_label_but_open_in_raw": int((lab_closed & ~raw_closed).sum()),
        "label_lift_starts_steps_before_raw_lift": None if None in (r_lift, l_lift) else int(r_lift - l_lift),
    }
    lift_start = r_lift if r_lift is not None else l_lift  # vertical-lift teachers have no target-directed command
    if lift_start is not None and r_lift is None:
        out["raw_lift_cmd_step"] = None
        out["lift_start_is_label_lift"] = True
    # grasp quality: where the hand was when the fingers were told to close, and whether the cube moved or was dropped
    if r_close is not None:
        c, rest_z = r_close, float(cube[r_close, 2])
        after = slice(c, min(T, c + 12))
        out["grasp"] = {
            "hand_to_cube_distance_at_close_cmd_m": float(np.linalg.norm(eef[c] - cube[c])),
            "hand_z_minus_cube_centre_z_at_close_cmd_m": float(eef[c, 2] - rest_z),
            "cube_xy_displacement_within_12_steps_after_close_m": float(np.linalg.norm(cube[after][:, :2] - cube[c, :2], axis=1).max()),
            "finger_mean_min_after_close_m": float(ep.obs["finger_pos"][c:].mean(axis=1).min()),
            "finger_mean_median_10_steps_after_close_m": float(np.median(ep.obs["finger_pos"][c : c + 10].mean(axis=1))),
            "cube_final_height_m": float(cube[-1, 2]),
            "cube_max_height_m": float(cube[:, 2].max()),
        }
    if lift_start is not None:
        r_lift_ = lift_start
        seg = slice(r_lift_, T)
        d = eef[seg] - eef[r_lift_]
        out["executed_lift"] = {
            "steps": int(T - r_lift_),
            "lateral_hand_travel_m": float(np.linalg.norm(d[-1, :2])),
            "vertical_hand_travel_m": float(d[-1, 2]),
            "lateral_share_of_motion": float(np.linalg.norm(d[-1, :2]) / max(np.linalg.norm(d[-1]), 1e-9)),
            "peak_lateral_speed_m_s": float(np.linalg.norm(np.diff(eef[seg, :2], axis=0), axis=1).max() * fps) if T - r_lift_ > 1 else 0.0,
            "max_cube_minus_hand_xy_m": float(np.linalg.norm(cube[seg, :2] - eef[seg, :2], axis=1).max()),
            "final_cube_height_m": float(cube[-1, 2]),
        }
        out["raw_command_vs_label_m"] = {
            "mean_position_difference_over_raw_lift_steps": float(np.linalg.norm(raw[seg, :3] - lab[seg, :3], axis=1).mean()),
            "raw_command_lateral_distance_from_cube_m": float(np.linalg.norm(tgt[r_lift_, :2] - cube[r_lift_, :2])),
            "raw_command_z_m": float(raw[r_lift_, 2]),
            "label_z_m": None if fixed_z is None else float(fixed_z),
        }
    if l_lift is not None:
        # what the 20-step label chunk says the hand does, relative to where it is when the chunk starts
        drift_xy, drift_z, idx = [], [], range(l_lift, T)
        for t in idx:
            c = lab[t : t + chunk, :3]  # a chunk shorter than `chunk` at the episode end is padded by LeRobot
            drift_xy.append(float(np.linalg.norm(c[:, :2] - eef[t, :2], axis=1).max()))
            drift_z.append(float(np.abs(c[:, 2] - eef[t, 2]).max()))
        out["label_chunks_in_lift"] = {
            "n": len(drift_xy),
            "first_label_xy_offset_from_hand_m": float(np.linalg.norm(lab[l_lift, :2] - eef[l_lift, :2])),
            "max_label_xy_offset_within_chunk_m_mean": float(np.mean(drift_xy)),
            "max_label_xy_offset_within_chunk_m_max": float(np.max(drift_xy)),
            "max_label_z_offset_within_chunk_m_mean": float(np.mean(drift_z)),
        }
    out["_arrays"] = {"eef": eef, "cube": cube, "raw": raw, "lab": lab, "r_lift": lift_start, "l_lift": l_lift}
    return out


def target_predictability(path: str) -> dict:
    """Is the random lift target (the teacher's real lift command) predictable from visual-policy inputs?"""
    rows = []
    for ep in read_episodes(path, obs_keys=["eef_pos", "object_pos", "target_pos"], successful_only=False):
        tgt = ep.obs["target_pos"]
        rows.append({"cube": ep.obs["object_pos"][0], "eef0": ep.obs["eef_pos"][0], "tgt": tgt[0], "const": bool(np.allclose(tgt, tgt[0]))})
    cube = np.stack([r["cube"] for r in rows])
    tgt = np.stack([r["tgt"] for r in rows])
    n = len(rows)
    feats = np.c_[np.ones(n), cube[:, :2]]
    loo = np.zeros_like(tgt)
    for i in range(n):  # leave-one-out least squares on the cube position (best case: the cube position IS observable)
        keep = np.arange(n) != i
        w, *_ = np.linalg.lstsq(feats[keep], tgt[keep], rcond=None)
        loo[i] = feats[i] @ w
    base = np.stack([np.delete(tgt, i, axis=0).mean(0) for i in range(n)])
    sse, sse0 = ((loo - tgt) ** 2).sum(0), ((base - tgt) ** 2).sum(0)
    return {
        "episodes": n,
        "target_constant_within_episode": all(r["const"] for r in rows),
        "target_mean_m": tgt.mean(0).tolist(),
        "target_std_m": tgt.std(0, ddof=1).tolist(),
        "target_min_m": tgt.min(0).tolist(),
        "target_max_m": tgt.max(0).tolist(),
        "lateral_distance_cube_to_target_m": {
            "mean": float(np.linalg.norm(tgt[:, :2] - cube[:, :2], axis=1).mean()),
            "max": float(np.linalg.norm(tgt[:, :2] - cube[:, :2], axis=1).max()),
        },
        "leave_one_out_R2_target_from_cube_xy_per_axis": (1 - sse / sse0).tolist(),
        "note": "R2 <= 0 means the target is not predictable even from the true cube position; a visual policy has less than that.",
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--profile", default="lift_vis_both")
    ap.add_argument("--target-stats", default=None, help="a raw file whose lift targets are summarised (state fields only)")
    a = ap.parse_args()

    out_json = ROOT / "outputs" / "metrics" / f"{a.tag}.json"
    out_dir = ROOT / "outputs" / "figures" / a.tag
    if out_json.exists() or out_dir.exists():
        sys.exit(f"{a.tag} already exists; choose a new --tag (results are not overwritten)")

    cfg = load_train_config()
    prof = get_profile(cfg, a.profile)
    need = list(dict.fromkeys(KEYS + label_keys(prof) + [k for k in prof["state_keys"] if k != "finger_pos"]))
    fps = int(prof["fps"])
    eps = list(read_episodes(a.path, obs_keys=need, successful_only=False))
    per = [analyse_episode(prof, ep, fps) for ep in eps]
    arrays = [p.pop("_arrays") for p in per]

    ok = [p for p in per if p["success"] and "executed_lift" in p]
    summary = {
        "file": a.path,
        "profile": a.profile,
        "episodes": len(per),
        "success": sum(p["success"] for p in per),
        "mean_lateral_hand_travel_during_teacher_lift_m": float(np.mean([p["executed_lift"]["lateral_hand_travel_m"] for p in ok])) if ok else None,
        "mean_vertical_hand_travel_during_teacher_lift_m": float(np.mean([p["executed_lift"]["vertical_hand_travel_m"] for p in ok])) if ok else None,
        "mean_label_xy_offset_within_chunk_m": float(np.mean([p["label_chunks_in_lift"]["max_label_xy_offset_within_chunk_m_mean"] for p in per if "label_chunks_in_lift" in p])) if per else None,
    }
    result = {"summary": summary, "episodes": per}
    if a.target_stats:
        result["target_predictability"] = target_predictability(a.target_stats)
        result["target_predictability"]["file"] = a.target_stats
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))

    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for i, (p, ar) in enumerate(zip(per, arrays)):
        eef, cube, raw, lab, rl = ar["eef"], ar["cube"], ar["raw"], ar["lab"], ar["r_lift"]
        col = f"C{i}"
        ls = "--" if not p["success"] else "-"
        if rl is not None:
            ax[0].plot(eef[rl:, 1], eef[rl:, 0], ls, color=col, label=f"ep{i} hand (executed lift)")
            ax[0].plot(raw[rl:, 1], raw[rl:, 0], ":", color=col, lw=1)
            ax[0].plot(cube[rl, 1], cube[rl, 0], "k+", ms=8)
            t = np.arange(len(eef)) - rl
            ax[1].plot(t, eef[:, 2], ls, color=col)
            ax[1].plot(t, raw[:, 2], ":", color=col, lw=1)
    ax[0].set(xlabel="y [m]", ylabel="x [m]", title="top view, from lift start\nsolid: hand; dotted: teacher command; +: grasp point; label = no sideways motion")
    ax[0].legend(fontsize=7)
    ax[0].axis("equal")
    ax[1].axhline(prof.get("vertical_lift_fixed_z", np.nan), color="k", lw=1.5, label="label z (visual profile)")
    ax[1].axhline(0.155, color="gray", lw=0.8)
    ax[1].set(xlabel="steps from teacher lift start", ylabel="z [m]", xlim=(-20, 40), title="hand z (solid), teacher z command (dotted)\nlabel: constant 0.30; success line 0.155 (cube)")
    ax[1].legend(fontsize=7)
    for i, (p, ar) in enumerate(zip(per, arrays)):
        ll = ar["l_lift"]
        if ll is not None:
            d = [np.linalg.norm(ar["lab"][t : t + CHUNK, :2] - ar["eef"][t, :2], axis=1).max() for t in range(ll, len(ar["eef"]))]
            ax[2].plot(np.arange(len(d)), d, color=f"C{i}", label=f"ep{i}")
    ax[2].set(xlabel="steps from label lift start", ylabel="max xy offset inside the 20-step label chunk [m]", title="sideways motion contained in the converted labels")
    ax[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "action_semantics.png", dpi=110)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    for i, p in enumerate(per):
        e = p.get("executed_lift", {})
        print(
            f"ep{i} ok={p['success']} raw close/lift @ {p['raw_close_cmd_step']}/{p['raw_lift_cmd_step']}, label close/lift @ {p['label_close_cmd_step']}/{p['label_lift_cmd_step']}, "
            f"changed {p['steps_changed_by_relabel']}/{p['steps']}, label-closed-but-raw-open {p['steps_closed_in_label_but_open_in_raw']}, "
            f"lateral {e.get('lateral_hand_travel_m', float('nan')):.3f} m vs vertical {e.get('vertical_hand_travel_m', float('nan')):.3f} m"
        )
    if a.target_stats:
        print(json.dumps(result["target_predictability"], indent=2))
    print(f"-> {out_json}\n-> {out_dir}/action_semantics.png")


if __name__ == "__main__":
    main()
