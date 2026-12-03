"""Does the cube position reach the policy at inference? Feeds a trained checkpoint real dataset frames with two different
(and absurd) `object_pos` / `target_pos` values and compares the commands.

    PYTHONPATH= .venv/bin/python scripts/check_poisoned_inference.py --tag poison_headline_v1 \
        outputs/checkpoints/act_vis_both_s0/best outputs/checkpoints/act_priv_state_s0/best ...

A visual checkpoint must give bit-identical commands (and list no cube key in `observation_keys`). A privileged-state
checkpoint (the reference) must NOT: the check is its own negative control. CPU only. Refuses to overwrite a result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from dataset.process_dataset import ENV_STATE, STATE, load_episodes  # noqa: E402
from policy.inference import IMAGE_PREFIX, ACTInference  # noqa: E402

SIZES = {"eef_pos": 3, "eef_quat": 4, "finger_pos": 2}
CUBE_KEYS = ("object_pos", "target_pos", "cube_positions", "environment_state")


def obs_at(inf: ACTInference, ep: dict, t: int) -> dict:
    obs, state, i = {}, ep[STATE][t], 0
    for k in inf.state_keys:
        n = SIZES[k]
        obs[k] = np.asarray(state[i : i + n], dtype=np.float32)
        i += n
    if inf.env_state_keys:
        env, i = ep[ENV_STATE][t], 0
        for k in inf.env_state_keys:
            obs[k] = np.asarray(env[i : i + 3], dtype=np.float32)
            i += 3
    for cam in inf.image_keys:
        obs[cam] = ep[IMAGE_PREFIX + cam][t]
    return obs


def check(ckpt: str, n_frames: int) -> dict:
    inf = ACTInference(ckpt, device="cpu")
    eps = load_episodes(inf.meta["dataset_root"])
    rng = np.random.default_rng(0)
    privileged = bool(inf.env_state_keys)
    diffs, identical = [], 0
    for j in range(n_frames):
        ep = eps[int(rng.integers(len(eps)))]
        t = int(rng.integers(len(ep[STATE])))
        obs = obs_at(inf, ep, t)
        a = {"object_pos": rng.uniform(-3, 3, 3).astype(np.float32), "target_pos": rng.uniform(-3, 3, 3).astype(np.float32)}
        b = {"object_pos": rng.uniform(-3, 3, 3).astype(np.float32), "target_pos": rng.uniform(-3, 3, 3).astype(np.float32)}
        if privileged:  # its own input is the cube position: poison THAT key
            a = {k: obs[k] + 1.0 for k in inf.env_state_keys}
            b = {k: obs[k] - 1.0 for k in inf.env_state_keys}
        inf.reset()
        ua = inf.act({**obs, **a})
        inf.reset()
        ub = inf.act({**obs, **b})
        diffs.append(float(np.abs(ua - ub).max()))
        identical += int(np.array_equal(ua, ub))
    return {
        "checkpoint": ckpt, "run": inf.meta.get("run"), "observation_mode": inf.meta.get("observation_mode"),
        "observation_keys": inf.observation_keys, "cube_keys_in_observation_keys": [k for k in inf.observation_keys if k in CUBE_KEYS],
        "frames": n_frames, "identical_commands": identical, "max_abs_command_change": max(diffs),
        "expectation": "commands change with the cube position (privileged reference)" if privileged else "commands identical (visual policy)",
        "ok": (identical < n_frames) if privileged else (identical == n_frames and not [k for k in inf.observation_keys if k in CUBE_KEYS]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--tag", required=True)
    p.add_argument("--frames", type=int, default=12)
    a = p.parse_args()
    out = REPO / "outputs" / "metrics" / f"{a.tag}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; use a new --tag")
    rows = [check(c, a.frames) for c in a.checkpoints]
    for r in rows:
        print(f"{'OK  ' if r['ok'] else 'FAIL'} {r['run']}: {r['identical_commands']}/{r['frames']} identical, max change {r['max_abs_command_change']:.2e}, "
              f"cube keys in observation_keys: {r['cube_keys_in_observation_keys']}  [{r['expectation']}]")
    out.write_text(json.dumps(rows, indent=2))
    if not all(r["ok"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
