"""Data-integrity checks that run on raw demonstrations before they become training data.

Stale first frame: after `env.reset()` a camera can return the previous episode's last image (found in the
Phase 2 stage-1 smoke test; fixed in simulation/environment_config.py by `num_rerenders_on_reset = 1`).
Data collected without that fix has one wrong image per episode, so it is refused for visual policies.

Detection is by content, not by a flag in the file: the first image of episode k is compared with the last image
of the PREVIOUS ATTEMPT (episode k-1 of the file) and with its own second image. A first image that is closer to
the previous episode's end than to its own next frame is stale. Measured margins: stale data 1.7-1.9 against
3.8-4.2 (table) and 1.1-2.0 against 74 (wrist); fixed data 3.4-6.8 against 0.6-1.3 (table) and 73-75 against 4-6 (wrist).
Episodes that follow a discarded attempt cannot be checked (their predecessor is not in the file); they are listed.
"""

from __future__ import annotations

import numpy as np


class StaleFrameError(ValueError):
    pass


def _mad(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.abs(a.astype(np.float32) - b.astype(np.float32)).mean())


def stale_first_frames(episodes: list[dict], cameras: list[str]) -> dict:
    """`episodes`: list of {"name": str, "attempt": int | None, "images": {camera: (T, H, W, 3) uint8}}.

    Returns {"checked": [...], "stale": [...], "unverifiable": [...], "details": {...}}.
    """
    out: dict = {"checked": [], "stale": [], "unverifiable": [], "details": {}}
    for k in range(1, len(episodes)):
        cur, prev = episodes[k], episodes[k - 1]
        consecutive = cur.get("attempt") is None or prev.get("attempt") is None or int(cur["attempt"]) == int(prev["attempt"]) + 1
        if not consecutive:
            out["unverifiable"].append(cur["name"])
            continue
        row, stale = {}, False
        for cam in cameras:
            fr = cur["images"][cam]
            if len(fr) < 2:
                continue
            d_prev, d_next = _mad(fr[0], prev["images"][cam][-1]), _mad(fr[0], fr[1])
            row[cam] = {"diff_to_previous_episode_last_frame": d_prev, "diff_to_own_next_frame": d_next, "stale": d_prev < d_next}
            stale = stale or d_prev < d_next
        out["checked"].append(cur["name"])
        out["details"][cur["name"]] = row
        if stale:
            out["stale"].append(cur["name"])
    return out


def main() -> None:
    """    .venv/bin/python dataset/integrity.py data/raw/a.hdf5 data/raw/b.hdf5 --tag phase2_stage2_stale_scan"""
    import argparse
    import json
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    from dataset.demo_io import read_episodes

    ap = argparse.ArgumentParser(description="Scan raw demonstration files for a stale first camera frame in each episode.")
    ap.add_argument("files", nargs="+")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    out_path = root / "outputs" / "metrics" / f"{a.tag}.json"
    if out_path.exists():
        sys.exit(f"{out_path} exists; choose a new --tag")
    import h5py

    report = {}
    for f in a.files:
        with h5py.File(f, "r") as h:
            first = next(iter(h["data"].values()))
            cams = [k for k in first["obs"] if k.endswith("_cam")]
        eps = [
            {"name": e.attrs["name"], "attempt": e.attrs.get("attempt"), "images": {c: e.obs[c] for c in cams}}
            for e in read_episodes(f, obs_keys=cams, successful_only=False)
        ]
        r = stale_first_frames(eps, cams)
        report[f] = {"episodes": len(eps), "cameras": cams, "checked": len(r["checked"]), "stale": r["stale"], "unverifiable": r["unverifiable"], "details": r["details"]}
        verdict = "STALE FIRST FRAME" if r["stale"] else "clean"
        print(f"{f}: {len(eps)} episodes, {len(r['checked'])} boundaries checked, {len(r['stale'])} stale, {len(r['unverifiable'])} unverifiable -> {verdict}")
    out_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
