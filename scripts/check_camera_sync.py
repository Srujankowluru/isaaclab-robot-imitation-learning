"""Sharper camera / state synchronisation checks on a raw demonstration HDF5.

    .venv/bin/python scripts/check_camera_sync.py data/raw/smoke/sim_lift_visual_smoke_3ep.hdf5 --tag phase2_stage1_sync

Three independent checks, each writing its numbers to outputs/metrics/<tag>.json:

  1. Stale first frame. After `env.reset()` a camera can return the previous episode's last image. For every
     episode k >= 1 the image at step t (t = 0..4) is compared with the LAST stored image of episode k-1, and
     with the image at t+1 of the same episode. A first image that is nearly identical to the previous episode's
     end and far from its own next image is a stale frame.
  2. Lift event (table camera). The cube is tracked by colour (yellow or cyan). During the lift, the step at
     which the cube's vertical pixel position has covered half of its travel is compared with the step at which
     the recorded cube height has covered half of its travel. The difference is the image-to-state lag in steps.
  4. Gripper-closing event. The step at which the finger opening has covered half of its travel (state) is compared
     with the step at which the number of bright finger pixels at the bottom of the wrist image has done so, and
     with the step of the close command (how many steps the state takes to respond).
  3. Wrist camera lag. The cube's pixel position in the wrist image is regressed (degree-2 polynomial) on the
     recorded cube-minus-hand position, for image lags -3..+3 steps; the lag with the lowest residual is the best.

Lags are image minus state: +1 means the image at index t shows the state of index t-1 (a delayed image).
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations_with_replacement
from pathlib import Path

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def cube_mask(img: np.ndarray) -> np.ndarray:
    hsv = mcolors.rgb_to_hsv(img.astype(np.float32) / 255.0)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    yellow = (h > 0.11) & (h < 0.20) & (s > 0.5) & (v > 0.6)
    cyan = (h > 0.46) & (h < 0.54) & (s > 0.5) & (v > 0.6)
    return yellow | cyan


def track(frames: np.ndarray, min_area: int = 12) -> np.ndarray:
    """(T, 3): cx, cy, area of the cube-coloured pixels; NaN centre if too few pixels."""
    out = np.full((len(frames), 3), np.nan)
    for i, fr in enumerate(frames):
        m = cube_mask(fr)
        a = int(m.sum())
        out[i, 2] = a
        if a >= min_area:
            ys, xs = np.nonzero(m)
            out[i, 0], out[i, 1] = xs.mean(), ys.mean()
    return out


def half_cross(curve: np.ndarray, t0: int, t1: int) -> float:
    """Fractional step at which curve[t0:t1+1], normalised to 0..1, first reaches 0.5."""
    seg = curve[t0 : t1 + 1].astype(np.float64)
    lo, hi = seg[0], seg[-1]
    if abs(hi - lo) < 1e-9:
        return float("nan")
    p = (seg - lo) / (hi - lo)
    idx = np.where(p >= 0.5)[0]
    if len(idx) == 0 or idx[0] == 0:
        return float("nan")
    i = idx[0]
    return t0 + (i - 1) + (0.5 - p[i - 1]) / (p[i] - p[i - 1])


def poly_features(x: np.ndarray) -> np.ndarray:
    cols = [np.ones(len(x))] + [x[:, i] for i in range(x.shape[1])]
    cols += [x[:, i] * x[:, j] for i, j in combinations_with_replacement(range(x.shape[1]), 2)]
    return np.stack(cols, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    out_json = ROOT / "outputs" / "metrics" / f"{args.tag}.json"
    if out_json.exists():
        raise SystemExit(f"{out_json} exists; use a new --tag")
    fig_dir = ROOT / "outputs" / "figures" / args.tag
    fig_dir.mkdir(parents=True, exist_ok=True)

    f = h5py.File(args.path, "r")
    d = f["data"]
    eps = sorted(d.keys(), key=lambda s: int(s.split("_")[1]))
    data = {n: ({k: d[n]["obs"][k][:] for k in d[n]["obs"]}, d[n]["actions"][:]) for n in eps}
    rep: dict = {"file": str(args.path), "stale_first_frame": {}, "lift_event_table_cam": {}, "wrist_cam_lag": {}}

    # 1. stale first frame
    for k in range(1, len(eps)):
        prev_last = {c: data[eps[k - 1]][0][c][-1].astype(np.float32) for c in ("table_cam", "wrist_cam")}
        cur = data[eps[k]][0]
        row = {}
        for c in ("table_cam", "wrist_cam"):
            fr = cur[c].astype(np.float32)
            row[c] = {
                "diff_to_previous_episode_last_frame": [float(np.abs(fr[t] - prev_last[c]).mean()) for t in range(5)],
                "diff_to_own_next_frame": [float(np.abs(fr[t + 1] - fr[t]).mean()) for t in range(5)],
            }
        rep["stale_first_frame"][eps[k]] = row

    # 2. lift event, table camera
    fig, ax = plt.subplots(1, len(eps), figsize=(5 * len(eps), 3.4), squeeze=False)
    for i, n in enumerate(eps):
        obs, a = data[n]
        tr = track(obs["table_cam"])
        z = obs["object_pos"][:, 2]
        close = int(np.where(a[:, 7] < 0)[0][0])
        T = len(z)
        t0 = max(close, int(np.argmax(z > z.min() + 0.01)) - 4)      # a few steps before the cube leaves the table
        t0 = min(t0, T - 6)
        cy = np.where(np.isnan(tr[:, 1]), np.nan, tr[:, 1])
        ok = np.isfinite(cy[t0:])
        row = {"window": [int(t0), int(T - 1)], "frames_with_cube": int(ok.sum()), "of": int(T - t0)}
        if ok.sum() >= 6:
            cyi = np.interp(np.arange(T), np.where(np.isfinite(cy))[0], cy[np.isfinite(cy)])
            t_state = half_cross(z, t0, T - 1)
            t_img = half_cross(-cyi, t0, T - 1)
            row.update(state_half_step=t_state, image_half_step=t_img, lag_image_minus_state=t_img - t_state)
        rep["lift_event_table_cam"][n] = row
        zz = (z - z[t0:].min()) / max(np.ptp(z[t0:]), 1e-9)
        cc = (-(cy) - np.nanmin(-cy[t0:])) / max(np.nanmax(-cy[t0:]) - np.nanmin(-cy[t0:]), 1e-9) if ok.any() else np.full(T, np.nan)
        ax[0, i].plot(np.arange(t0, T), zz[t0:], label="cube height (state)")
        ax[0, i].plot(np.arange(t0, T), cc[t0:], label="cube pixel row (table image)")
        ax[0, i].set(title=f"{n}: lift event", xlabel="step")
        ax[0, i].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(fig_dir / "lift_event.png", dpi=110)
    plt.close(fig)

    # 3. wrist camera lag
    res = {}
    for L in range(-3, 4):
        X, Y = [], []
        for n in eps:
            obs, _ = data[n]
            tr = track(obs["wrist_cam"])
            rel = obs["object_pos"] - obs["eef_pos"]
            T = len(rel)
            # cube still on the table: exclude the lift (the cube moves with the hand there)
            still = np.abs(obs["object_pos"][:, 2] - obs["object_pos"][:, 2].min()) < 0.02
            for t in range(T):
                u = t + L
                if 0 <= u < T and still[t] and np.isfinite(tr[u, 0]) and tr[u, 2] >= 30:
                    X.append(rel[t])
                    Y.append(tr[u, :2])
        X, Y = np.array(X), np.array(Y)
        if len(X) < 30:
            res[L] = None
            continue
        F = poly_features(X)
        coef, *_ = np.linalg.lstsq(F, Y, rcond=None)
        rmse = float(np.sqrt(((F @ coef - Y) ** 2).mean()))
        res[L] = {"n": int(len(X)), "rmse_px": rmse}
    # 4. gripper-closing event: command -> finger state -> wrist image (the fingers are visible at the image bottom)
    rep["gripper_event"] = {}
    for n in eps:
        obs, a = data[n]
        T = len(a)
        c = int(np.where(a[:, 7] < 0)[0][0])
        w0, w1 = max(c - 4, 0), min(c + 14, T - 1)
        fingers = obs["finger_pos"].mean(axis=1)
        wr = obs["wrist_cam"][:, 104:, :, :].astype(np.float32)
        white = (wr.min(axis=3) > 200).sum(axis=(1, 2)).astype(np.float64)   # bright finger pixels in the bottom rows
        row = {"close_command_step": c}
        t_state = half_cross(fingers, w0, w1)
        t_img = half_cross(white, w0, w1)
        row.update(finger_state_half_step=t_state, wrist_image_half_step=t_img,
                   state_response_after_command_steps=t_state - c, image_minus_state_steps=t_img - t_state)
        rep["gripper_event"][n] = row
    rep["wrist_cam_lag"] = {str(L): v for L, v in res.items()}
    valid = {L: v["rmse_px"] for L, v in res.items() if v}
    rep["wrist_cam_best_lag"] = int(min(valid, key=valid.get)) if valid else None
    out_json.write_text(json.dumps(rep, indent=2))
    print(json.dumps({k: rep[k] for k in ("lift_event_table_cam", "gripper_event", "wrist_cam_best_lag")}, indent=1, default=str)[:5000])


if __name__ == "__main__":
    main()
