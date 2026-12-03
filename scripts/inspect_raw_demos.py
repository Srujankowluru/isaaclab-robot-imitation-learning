"""Inspect a raw demonstration HDF5: success, timing, camera/action synchronisation, gripper, termination.

    .venv/bin/python scripts/inspect_raw_demos.py data/raw/smoke/sim_lift_visual_smoke_3ep.hdf5 \
        --tag phase2_stage1 [--success-lift 0.10 --hold-steps 10]

Writes outputs/metrics/<tag>_inspection.json and outputs/figures/<tag>/{trajectories,frames}.png.
Refuses to overwrite an existing inspection with the same tag.

What is checked, per episode and in total:
  * shapes, dtypes, NaN/inf, action dimension and quaternion norm
  * success recomputed from the recorded cube height (the cube must stay `success_lift` above its first
    height for `hold_steps` steps). The step that triggers success is not stored (observations are recorded
    before each step), so the recorded trace can show hold_steps-1 consecutive steps at the end.
  * the gripper command (open +1 / close -1), the finger opening, and whether the cube rises only while closed
  * timing: the file stores `fps` and step order, not per-step timestamps; they are step / fps
  * synchronisation: camera motion energy |frame[t+1]-frame[t]| against end-effector speed |eef[t+1]-eef[t]|
    at lags -4..+4. A peak at lag 0 means the image at index t shows the state recorded at index t.
  * which observation keys are privileged (cube / target coordinates). They exist in the raw file as the
    teacher's inputs; the visual profiles must drop them (checked in Stage 2).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PRIVILEGED = {"object_pos", "target_pos", "cube_positions"}
CAMERAS = ["table_cam", "wrist_cam"]


def lag_corr(motion: np.ndarray, speed: np.ndarray, lags=range(-4, 5)) -> dict[int, float]:
    out = {}
    for L in lags:
        if L >= 0:
            a, b = motion[L:], speed[: len(speed) - L]
        else:
            a, b = motion[: len(motion) + L], speed[-L:]
        n = min(len(a), len(b))
        out[int(L)] = float(np.corrcoef(a[:n], b[:n])[0, 1]) if n > 3 and a[:n].std() > 0 and b[:n].std() > 0 else float("nan")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--success-lift", type=float, default=0.10)
    ap.add_argument("--hold-steps", type=int, default=10)
    ap.add_argument("--cube-default-xy", type=float, nargs=2, default=[0.5, 0.0],
                    help="stock cube position; the spawn regions in the config are x/y OFFSETS from it")
    args = ap.parse_args()

    out_json = ROOT / "outputs" / "metrics" / f"{args.tag}_inspection.json"
    fig_dir = ROOT / "outputs" / "figures" / args.tag
    if out_json.exists():
        raise SystemExit(f"{out_json} exists; use a new --tag")
    fig_dir.mkdir(parents=True, exist_ok=True)

    f = h5py.File(args.path, "r")
    d = f["data"]
    fps = int(d.attrs["fps"])
    env_args = json.loads(d.attrs["env_args"])
    spawn_cfg = env_args["sim_config"]["spawn"][env_args["spawn"]]
    report = {"file": str(args.path), "source": str(d.attrs["source"]), "fps": fps, "task": str(d.attrs["task"]),
              "spawn": env_args["spawn"], "spawn_region": spawn_cfg, "cameras": env_args["cameras"],
              "episodes": {}, "problems": []}
    eps = sorted(d.keys(), key=lambda s: int(s.split("_")[1]))
    pooled = {c: {L: [] for L in range(-4, 5)} for c in CAMERAS}
    series = {}
    for name in eps:
        g = d[name]
        a = g["actions"][:]
        obs = {k: g["obs"][k][:] for k in g["obs"]}
        T = a.shape[0]
        info: dict = {"steps": int(T), "duration_s": T / fps, "success_attr": bool(g.attrs["success"]),
                      "termination": str(g.attrs["termination"]), "attempt": int(g.attrs["attempt"])}
        info["obs_keys"] = {k: [list(v.shape), str(v.dtype)] for k, v in obs.items()}
        info["privileged_keys_present"] = sorted(set(obs) & PRIVILEGED)
        bad = [k for k, v in obs.items() if v.dtype.kind == "f" and not np.isfinite(v).all()]
        bad += ["actions"] if not np.isfinite(a).all() else []
        info["non_finite"] = bad
        info["all_lengths_equal"] = all(v.shape[0] == T for v in obs.values())
        info["action_dim"] = int(a.shape[1])
        qn = np.linalg.norm(a[:, 3:7], axis=1)
        info["action_quat_norm_range"] = [float(qn.min()), float(qn.max())]
        info["gripper_action_values"] = sorted({float(x) for x in a[:, 7]})
        # task outcome recomputed from the recorded cube height
        z = obs["object_pos"][:, 2]
        lift = z - z[0]
        ok = lift >= args.success_lift
        run = best = 0
        for v in ok:
            run = run + 1 if v else 0
            best = max(best, run)
        tail = 0
        for v in ok[::-1]:
            if not v:
                break
            tail += 1
        info["cube_start_xyz"] = [float(x) for x in obs["object_pos"][0]]
        info["cube_max_lift_m"] = float(lift.max())
        info["cube_lift_consecutive_best"] = best
        info["cube_lift_consecutive_at_end"] = tail
        info["success_recomputed"] = bool(tail >= args.hold_steps - 1)
        sx, sy = spawn_cfg["x"], spawn_cfg["y"]
        x0, y0 = obs["object_pos"][0, :2] - np.array(args.cube_default_xy)
        info["cube_spawn_offset_xy"] = [float(x0), float(y0)]
        info["spawn_xy_inside_region"] = bool(sx[0] - 1e-3 <= x0 <= sx[1] + 1e-3 and sy[0] - 1e-3 <= y0 <= sy[1] + 1e-3)
        # approach: closest the hand gets to the cube
        dist = np.linalg.norm(obs["eef_pos"] - obs["object_pos"], axis=1)
        info["min_hand_cube_dist_m"] = float(dist.min())
        # gripper: command, finger opening, and when the cube leaves the table
        close_idx = np.where(a[:, 7] < 0)[0]
        info["gripper_close_command_step"] = int(close_idx[0]) if len(close_idx) else None
        fingers = obs["finger_pos"].mean(axis=1)
        info["finger_open_at_start_m"] = float(fingers[0])
        info["finger_at_end_m"] = float(fingers[-1])
        leave = np.where(ok)[0]
        first_lift = int(leave[0]) if len(leave) else None
        info["first_step_cube_above_threshold"] = first_lift
        info["cube_rises_only_after_close_command"] = bool(
            first_lift is not None and info["gripper_close_command_step"] is not None
            and first_lift > info["gripper_close_command_step"])
        # synchronisation: camera motion vs end-effector speed
        speed = np.linalg.norm(np.diff(obs["eef_pos"], axis=0), axis=1)
        info["sync_corr_by_lag"] = {}
        for cam in CAMERAS:
            fr = obs[cam].astype(np.float32)
            motion = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2, 3))
            cc = lag_corr(motion, speed)
            info["sync_corr_by_lag"][cam] = cc
            for L, v in cc.items():
                if np.isfinite(v):
                    pooled[cam][L].append(v)
            info.setdefault("image_changes", {})[cam] = {"unique_frames": int(len({fr[i].tobytes() for i in range(T)})),
                                                         "mean_motion": float(motion.mean())}
        info["image_shape"] = list(obs["table_cam"].shape[1:])
        for k in ("steps",):
            pass
        report["episodes"][name] = info
        series[name] = (a, obs, lift)
        if info["success_recomputed"] != info["success_attr"]:
            report["problems"].append(f"{name}: success flag ({info['success_attr']}) disagrees with the recorded cube height")
        if info["non_finite"]:
            report["problems"].append(f"{name}: non-finite values in {info['non_finite']}")
        if not info["spawn_xy_inside_region"]:
            report["problems"].append(f"{name}: cube spawn outside region {spawn_cfg}")
    report["sync_mean_corr_by_lag"] = {
        cam: {str(L): (float(np.mean(v)) if v else None) for L, v in pooled[cam].items()} for cam in CAMERAS}
    report["sync_best_lag"] = {cam: int(max(pooled[cam], key=lambda L: np.mean(pooled[cam][L]) if pooled[cam][L] else -9))
                               for cam in CAMERAS}
    report["n_episodes"] = len(eps)
    report["terminations"] = {t: sum(e["termination"] == t for e in report["episodes"].values())
                              for t in sorted({e["termination"] for e in report["episodes"].values()})}
    report["n_success_attr"] = sum(e["success_attr"] for e in report["episodes"].values())
    report["n_success_recomputed"] = sum(e["success_recomputed"] for e in report["episodes"].values())
    out_json.write_text(json.dumps(report, indent=2))

    # --- figures
    n = len(eps)
    fig, ax = plt.subplots(n, 3, figsize=(15, 3.2 * n), squeeze=False)
    for i, name in enumerate(eps):
        a, obs, lift = series[name]
        t = np.arange(len(a)) / fps
        ax[i, 0].plot(t, obs["eef_pos"][:, 2], label="hand z")
        ax[i, 0].plot(t, obs["object_pos"][:, 2], label="cube z")
        ax[i, 0].axhline(obs["object_pos"][0, 2] + args.success_lift, color="gray", ls="--", label="success height")
        ax[i, 0].set(title=f"{name}: heights [m]", xlabel="time [s]")
        ax[i, 0].legend(fontsize=7)
        ax[i, 1].plot(t, a[:, 7], label="gripper command (+1 open / -1 close)")
        ax[i, 1].plot(t, obs["finger_pos"].mean(axis=1) * 20, label="finger opening x20")
        ax[i, 1].set(title="gripper", xlabel="time [s]")
        ax[i, 1].legend(fontsize=7)
        ax[i, 2].plot(obs["eef_pos"][:, 0], obs["eef_pos"][:, 1], label="hand xy")
        ax[i, 2].scatter(*obs["object_pos"][0, :2], c="r", label="cube start")
        ax[i, 2].set(title="top-down", xlabel="x [m]", ylabel="y [m]")
        ax[i, 2].legend(fontsize=7)
        ax[i, 2].set_aspect("equal", "datalim")
    fig.tight_layout()
    fig.savefig(fig_dir / "trajectories.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(2 * n, 6, figsize=(14, 4.7 * n), squeeze=False)
    for i, name in enumerate(eps):
        a, obs, _ = series[name]
        idx = np.linspace(0, len(a) - 1, 6).astype(int)
        for r, cam in enumerate(CAMERAS):
            for c, k in enumerate(idx):
                ax[2 * i + r, c].imshow(obs[cam][k])
                ax[2 * i + r, c].set_title(f"{name} {cam} t={k}", fontsize=7)
                ax[2 * i + r, c].axis("off")
    fig.tight_layout()
    fig.savefig(fig_dir / "frames.png", dpi=90)
    plt.close(fig)
    print(json.dumps({k: report[k] for k in ("n_episodes", "n_success_attr", "n_success_recomputed", "terminations", "problems")}, indent=2))
    print("wrote", out_json, fig_dir)


if __name__ == "__main__":
    main()
