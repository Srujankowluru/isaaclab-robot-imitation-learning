"""Audit a converted LeRobot dataset: what the policy is given, and whether it matches the raw teacher data.

    HF_DATASETS_CACHE=$PWD/.cache/huggingface/datasets .venv/bin/python scripts/audit_converted_dataset.py \
        data/lerobot_smoke/diagA_lift_vis_both_5ep --raw data/raw/smoke/sim_lift_visual_smoke_5ep_rerender.hdf5 \
        --tag phase2_stage2_audit_vis_both [--expect-privileged] [--no-poison]

Offline (CPU only, no simulator). Writes outputs/metrics/<tag>.json and refuses to overwrite a tag.

A. Privileged-information path (the dataset a visual policy trains on)
   1. feature names in meta/info.json, columns of the parquet table, keys of meta/stats.json (normalisation)
   2. keys of a real training batch (the same make_datasets / DataLoader as policy/train.py), before and after the
      normalising preprocessor
   3. input features of the ACT model built from the dataset (ACT reads only observation.state, optional
      observation.environment_state, the image features, and the action as the training target)
   4. functional invariance: model outputs do not change when every non-input batch entry (indices, timestamps,
      task text, ground-truth action) is scrambled, and DO change when state or an image changes
   5. poison test: the raw file is copied, object_pos / target_pos are overwritten with random numbers, and
      converted again. Observation tensors (state and every image) must be bit-identical; only the labels may differ
      (the teacher's labels are defined with the cube position, which is the expert's knowledge, not an input).
B. Faithfulness to the raw file: state, images, action, timestamps, episode boundaries, success / termination
   bookkeeping, stale first frames across episode boundaries (both cameras).
C. Conventions: quaternion convention of state vs command, command frame vs hand frame at the grasp, which step an
   action first moves the hand, gripper command / finger opening.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_DATASETS_CACHE", str(ROOT / ".cache" / "huggingface" / "datasets"))
sys.path.insert(0, str(ROOT))

from dataset.demo_io import read_episodes  # noqa: E402
from dataset.integrity import stale_first_frames  # noqa: E402
from dataset.privileged import PRIVILEGED_ENV_KEYS  # noqa: E402
from dataset.process_dataset import (  # noqa: E402
    ACTION,
    ENV_STATE,
    IMAGE_PREFIX,
    STATE,
    convert,
    get_profile,
    load_dataset_info,
    load_episodes,
    load_train_config,
    relabel_actions,
)

FORBIDDEN_SUBSTRINGS = ("object", "target", "cube", "goal")
BOOKKEEPING = {"timestamp", "frame_index", "episode_index", "index", "task_index"}


class Report:
    def __init__(self):
        self.checks: list[dict] = []

    def add(self, name: str, ok: bool, detail="", expected_fail: bool = False):
        self.checks.append({"check": name, "passed": bool(ok), "detail": detail if isinstance(detail, (int, float, bool, str, list, dict)) else str(detail), "expected_to_fail": expected_fail})
        print(f"  [{'ok' if ok else ('expected' if expected_fail else 'FAIL')}] {name}" + (f": {detail}" if detail != "" and not ok else ""))

    @property
    def failed(self):
        return [c for c in self.checks if not c["passed"] and not c["expected_to_fail"]]


def _cp(v):
    import copy

    return v.clone() if hasattr(v, "clone") else copy.deepcopy(v)


def has_forbidden(name: str) -> bool:
    n = name.lower()
    return any(s in n for s in FORBIDDEN_SUBSTRINGS) or n in PRIVILEGED_ENV_KEYS


def poison_copy(raw: Path, dst: Path, seed: int = 123) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(raw, dst)
    rng = np.random.default_rng(seed)
    with h5py.File(dst, "r+") as f:
        for demo in f["data"].values():
            for k in ("object_pos", "target_pos"):
                if k in demo["obs"]:
                    shape = demo["obs"][k].shape
                    demo["obs"][k][...] = rng.uniform(-1.0, 1.0, size=shape).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root")
    ap.add_argument("--raw", required=True, help="raw HDF5 the dataset was converted from")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--expect-privileged", action="store_true", help="negative control: this dataset is meant to contain ground truth")
    ap.add_argument("--no-poison", action="store_true")
    ap.add_argument("--allow-relabel", action="store_true", help="the dataset is a diagnostic conversion with relabelled actions")
    a = ap.parse_args()

    out_json = ROOT / "outputs" / "metrics" / f"{a.tag}.json"
    if out_json.exists():
        sys.exit(f"{a.tag} exists; choose a new --tag")
    import torch

    from policy.act_model import build_policy
    from policy.train import make_datasets

    root = Path(a.root).resolve()
    prov, split = load_dataset_info(root)
    info = json.loads((root / "meta" / "info.json").read_text())
    stats = json.loads((root / "meta" / "stats.json").read_text())
    meta = json.loads((root / "episodes_meta.json").read_text())
    cfg = load_train_config()
    fps = int(info["fps"])
    exp_priv = a.expect_privileged
    R = Report()
    summary: dict = {"dataset": str(root), "raw": a.raw, "profile": prov["profile"], "expect_privileged": exp_priv}

    # ------------------------------------------------------------------ A1 features / columns / stats
    print("A1 features, columns, normalisation statistics")
    feats = info["features"]
    model_feats = [k for k in feats if k.startswith("observation") or k == ACTION]
    summary["dataset_features"] = {k: feats[k]["shape"] for k in model_feats}
    leaks = [k for k in model_feats if has_forbidden(k)]
    state_names = feats[STATE]["names"]
    leaks += [f"{STATE}:{n}" for n in state_names if has_forbidden(n)]
    env_state = ENV_STATE in feats
    R.add("no ground-truth feature in the dataset" if not exp_priv else "ground-truth feature present (negative control)", (not leaks and not env_state) != exp_priv, leaks or env_state, expected_fail=False)
    summary["state_names"] = state_names
    R.add("state is proprioception only (eef_pos, eef_quat, finger_pos)", all(n.rsplit("_", 1)[0] in ("eef_pos", "eef_quat", "finger_pos") for n in state_names), state_names)
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    table_cols = list(LeRobotDataset("local/" + root.name, root=root).hf_dataset.column_names)
    summary["parquet_columns"] = table_cols
    extra = [c for c in table_cols if c not in model_feats and c not in BOOKKEEPING]
    R.add("parquet columns = declared features + bookkeeping", not extra, extra)
    stat_keys = sorted(stats)
    summary["stats_keys"] = stat_keys
    bad_stats = [k for k in stat_keys if has_forbidden(k)]
    R.add("normalisation statistics cover no ground-truth quantity" if not exp_priv else "stats cover ground truth (negative control)", (not bad_stats and ENV_STATE not in stats) != exp_priv, bad_stats)
    R.add("provenance records observation mode", prov.get("observation_mode") == ("privileged" if exp_priv else "visual"), prov.get("observation_mode"))
    R.add("provenance privileged_inputs matches", (prov.get("privileged_inputs") == []) != exp_priv, prov.get("privileged_inputs"))

    # ------------------------------------------------------------------ A2 training batch, A3 model inputs, A4 invariance
    print("A2-A4 training batch, model inputs, functional invariance")
    pcfg = dict(cfg["policy"])
    prof_like = {"repo_id": "local/" + root.name, "root": str(root), "fps": fps}
    train_ds, _ = make_datasets(prof_like, split, int(pcfg["chunk_size"]))
    loader = torch.utils.data.DataLoader(train_ds, batch_size=4, shuffle=False, num_workers=0)
    batch = next(iter(loader))
    summary["training_batch"] = {k: (list(v.shape) if hasattr(v, "shape") else type(v).__name__) for k, v in batch.items()}
    batch_leaks = [k for k in batch if has_forbidden(k)]
    allowed = {STATE, ACTION, "action_is_pad", "task", *BOOKKEEPING} | {k for k in batch if k.startswith(IMAGE_PREFIX)}
    unexpected = [k for k in batch if k not in allowed and not (exp_priv and k == ENV_STATE)]
    R.add("training batch carries no ground-truth key" if not exp_priv else "batch carries ground truth (negative control)", (not batch_leaks and ENV_STATE not in batch) != exp_priv, batch_leaks)
    R.add("training batch has no unexpected key", not unexpected, unexpected)
    torch.manual_seed(0)
    policy, pre, _post = build_policy(pcfg, feats, stats, "cpu")
    in_feats = sorted(policy.config.input_features)
    summary["model_input_features"] = in_feats
    R.add("model input features are state + cameras only" if not exp_priv else "model reads ground truth (negative control)", (in_feats == sorted([STATE] + [k for k in feats if k.startswith(IMAGE_PREFIX)])) != exp_priv, in_feats)
    R.add("model has no environment-state input" if not exp_priv else "model has env-state input (negative control)", (policy.config.env_state_feature is None) != exp_priv)
    pb = pre({k: _cp(v) for k, v in batch.items()})
    summary["preprocessed_batch_keys"] = sorted(pb)
    R.add("normalised batch has no ground-truth key" if not exp_priv else "normalised batch carries ground truth (negative control)", (not [k for k in pb if has_forbidden(k)] and ENV_STATE not in pb) != exp_priv)

    policy.eval()

    def run(b):
        with torch.no_grad():
            return policy.predict_action_chunk({k: _cp(v) for k, v in b.items()})

    base = run(pb)
    scr = {k: _cp(v) for k, v in pb.items()}
    g = torch.Generator().manual_seed(5)
    for k in list(scr):
        if k in BOOKKEEPING:
            scr[k] = torch.randint(0, 10_000, scr[k].shape, generator=g).to(scr[k].dtype)
        elif k == "task":
            scr[k] = ["scrambled"] * len(scr[k])
        elif k in (ACTION, "action_is_pad"):
            scr[k] = torch.randn(scr[k].shape, generator=g).to(scr[k].dtype) if k == ACTION else ~scr[k]
    R.add("outputs unchanged when indices, timestamps, task text and target actions are scrambled", torch.equal(base, run(scr)))
    s2 = {k: _cp(v) for k, v in pb.items()}
    s2[STATE] = s2[STATE] + 1.0
    R.add("sanity: outputs change when the state changes", not torch.equal(base, run(s2)))
    for cam in [k for k in pb if k.startswith(IMAGE_PREFIX)]:
        s3 = {k: _cp(v) for k, v in pb.items()}
        s3[cam] = torch.zeros_like(s3[cam])
        R.add(f"sanity: outputs change when {cam} changes", not torch.equal(base, run(s3)))

    # ------------------------------------------------------------------ A5 poison test
    if not a.no_poison and not exp_priv:
        print("A5 poison test (cube / target coordinates replaced by random numbers in a copy of the raw file)")
        tmp = ROOT / "outputs" / "_tmp_poison"
        shutil.rmtree(tmp, ignore_errors=True)
        poison_copy(Path(a.raw), tmp / "raw_poisoned.hdf5")
        prof = get_profile(cfg, prov["profile"])
        prof.update(raw_hdf5=str(tmp / "raw_poisoned.hdf5"), root=str(tmp / "ds"), repo_id="local/_poison")
        convert(prof, cfg["split"], overwrite=True, successful_only=prov["successful_only"], allow_relabel=True)
        a_eps, b_eps = load_episodes(root, "local/" + root.name), load_episodes(tmp / "ds", "local/_poison")
        same_obs = len(a_eps) == len(b_eps) and all(
            np.array_equal(x[STATE], y[STATE]) and all(np.array_equal(x[k], y[k]) for k in x if k.startswith(IMAGE_PREFIX)) for x, y in zip(a_eps, b_eps, strict=True)
        )
        label_diff = float(np.mean([np.abs(x[ACTION] - y[ACTION]).max(axis=1).__gt__(1e-6).mean() for x, y in zip(a_eps, b_eps, strict=True)]))
        R.add("observation tensors bit-identical with poisoned cube/target coordinates", same_obs)
        summary["poison_test"] = {"observations_identical": bool(same_obs), "fraction_of_label_steps_that_differ": label_diff}
        shutil.rmtree(tmp, ignore_errors=True)

    # ------------------------------------------------------------------ B faithfulness to the raw file
    print("B raw-file cross-check")
    need = ["eef_pos", "eef_quat", "joint_pos", "object_pos"] + list(prov["keys"]["images"])
    raw = {e.attrs["name"]: e for e in read_episodes(a.raw, obs_keys=need, successful_only=False)}
    conv = [m for m in meta if m["converted"]]
    eps = load_episodes(root, "local/" + root.name)
    R.add("episode count = converted episodes in episodes_meta.json", len(eps) == len(conv), f"{len(eps)} vs {len(conv)}")
    n_fail = sum(not m["success"] for m in conv)
    R.add("failed episodes are listed as not suitable and excluded from train/val", all((not m["suitable_for_training"]) and m["dataset_episode_index"] in split.get("excluded", []) and m["dataset_episode_index"] not in split["train"] + split["val"] for m in conv if not m["success"]), split.get("excluded"))
    R.add("every successful converted episode is in train or val", all(m["dataset_episode_index"] in split["train"] + split["val"] for m in conv if m["success"]))
    if not a.allow_relabel and prov["action_labels"]["profile_relabels_actions"]:
        R.add("labels ARE the recorded teacher actions (profile changed 0 steps)", prov["action_labels"]["recorded_steps_changed_by_profile"] == 0, prov["action_labels"])
    summary["episodes"] = {"in_raw_file": len(meta), "converted": len(conv), "converted_success": len(conv) - n_fail, "converted_failed": n_fail, "skipped": [m["raw_demo"] for m in meta if not m["converted"]]}
    quat_dot, grasp_err, lag_rows = [], [], []
    align = {1: [], 2: [], 3: []}
    lift_resp, close_resp = [], []
    for ep, m in zip(eps, conv, strict=True):
        rw = raw[m["raw_demo"]]
        T = len(rw)
        e = m["dataset_episode_index"]
        R.add(f"ep{e} ({m['raw_demo']}) length = raw length", len(ep[ACTION]) == T, f"{len(ep[ACTION])} vs {T}")
        fp = rw.obs["joint_pos"][:, -2:]
        expect_state = np.concatenate([rw.obs[k] if k != "finger_pos" else fp for k in prov["keys"]["state"]], axis=1).astype(np.float32)
        R.add(f"ep{e} state equals raw {prov['keys']['state']}", np.array_equal(ep[STATE], expect_state))
        for cam in prov["keys"]["images"]:
            R.add(f"ep{e} {cam} frames identical to raw (lossless)", np.array_equal(ep[IMAGE_PREFIX + cam], rw.obs[cam]))
        lab_expected = (
            relabel_actions({**get_profile(cfg, prov["profile"]), "image_keys": []}, SimpleNamespace(actions=rw.actions, obs={**rw.obs, "finger_pos": fp}))
            if prov["action_labels"]["profile_relabels_actions"]
            else rw.actions
        )
        if prov.get("action_xy_relative_to") is None:
            R.add(f"ep{e} labels = what the profile defines", np.allclose(ep[ACTION], lab_expected, atol=1e-6))
        changed = int((np.abs(ep[ACTION] - rw.actions).max(axis=1) > 1e-6).sum())
        R.add(f"ep{e} changed steps = recorded in episodes_meta ({m['relabelled_steps']})", changed == m["relabelled_steps"], changed)
        R.add(f"ep{e} frame_index 0..T-1 and timestamp = frame_index / {fps}", np.array_equal(ep["frame_index"], np.arange(T)) and np.allclose(ep["timestamp"], np.arange(T) / fps, atol=1e-5))
        # C conventions
        q_state, q_cmd = rw.obs["eef_quat"], rw.actions[:, 3:7]
        close = int(np.argmax(rw.actions[:, -1] < 0))
        quat_dot.append(float(abs(np.dot(q_state[close], q_cmd[close]))))
        grasp_err.append(float(np.linalg.norm(rw.obs["eef_pos"][close] - rw.actions[close, :3])))
        resp = np.flatnonzero(fp.mean(axis=1) < 0.035)
        lag_rows.append(None if not len(resp) else int(resp[0] - close))
        approach = np.arange(0, close - 1)
        err = rw.actions[approach, :3] - rw.obs["eef_pos"][approach]
        for k in align:
            vel = rw.obs["eef_pos"][approach + k] - rw.obs["eef_pos"][approach + k - 1]
            n = np.linalg.norm(err, axis=1) * np.linalg.norm(vel, axis=1)
            ok = n > 1e-7
            align[k].append(float(np.mean(np.sum(err[ok] * vel[ok], axis=1) / n[ok])))
        # first visible response to a step change in the command: the observation at index t is recorded BEFORE action t
        # is applied, so a correctly aligned file shows the response at t+1 (never at t, and not several steps later).
        after = np.linalg.norm(rw.actions[close:, :3] - rw.actions[close, :3], axis=1) > 0.05
        raw_lift = int(close + np.argmax(after)) if after.any() else None
        if raw_lift is not None and raw_lift > close:
            dz = np.abs(np.diff(rw.obs["eef_pos"][:, 2]))  # dz[t] = z[t+1] - z[t]
            first = np.flatnonzero((dz > 0.002) & (np.arange(T - 1) >= raw_lift - 1))
            lift_resp.append(None if not len(first) else int(first[0] + 1 - raw_lift))
        dfin = np.abs(np.diff(fp.mean(axis=1)))
        first_f = np.flatnonzero((dfin > 0.001) & (np.arange(T - 1) >= close - 1))
        close_resp.append(None if not len(first_f) else int(first_f[0] + 1 - close))
    summary["conventions"] = {
        "abs_dot_state_quat_command_quat_at_close": quat_dot,
        "hand_to_command_distance_at_first_close_m": grasp_err,
        "steps_from_close_command_to_fingers_below_0.035_in_raw": lag_rows,
        "first_visible_hand_z_response_after_lift_command_steps": lift_resp,
        "first_visible_finger_response_after_close_command_steps": close_resp,
        "approach_cosine_between_command_error_and_hand_velocity_at_lag": {f"+{k}": float(np.mean(v)) for k, v in align.items()},
    }
    R.add("state and command quaternions use one convention (|dot| > 0.99 at the grasp)", min(quat_dot) > 0.99, quat_dot)
    R.add("command frame = state frame (hand within 1.2 cm of the command at the first close)", max(grasp_err) < 0.012, grasp_err)
    R.add("a lift command first shows in the hand height on the next observation (+1 step)", bool(lift_resp) and all(r == 1 for r in lift_resp), lift_resp)
    R.add("a close command first shows in the finger opening on the next observation (+1 step)", bool(close_resp) and all(r == 1 for r in close_resp), close_resp)
    grip = np.concatenate([ep[ACTION][:, -1] for ep in eps])
    R.add("gripper command is exactly +1 (open) or -1 (close)", set(np.unique(grip)) <= {-1.0, 1.0}, np.unique(grip).tolist())
    fing = np.concatenate([ep[STATE][:, -2:] for ep in eps]).ravel()
    R.add("finger opening within 0..0.045 m (0 = shut on nothing, e.g. after a drop; fully open is 0.04; PhysX overshoots by about 0.5 mm)", -1e-3 <= fing.min() and fing.max() <= 0.045, [float(fing.min()), float(fing.max())])
    R.add("episode_index covers 0..N-1", sorted({int(ep["episode_index"]) for ep in eps}) == list(range(len(eps))))

    cams = prov["keys"]["images"]
    if cams:
        s = stale_first_frames(
            [{"name": f"ep{m['dataset_episode_index']}", "attempt": m["attempt"], "images": {c: ep[IMAGE_PREFIX + c] for c in cams}} for ep, m in zip(eps, conv, strict=True)],
            cams,
        )
        summary["stale_first_frame_in_converted_dataset"] = {"checked": s["checked"], "stale": s["stale"], "unverifiable": s["unverifiable"]}
        R.add("no stale first frame across episode boundaries (all cameras)", not s["stale"], s["stale"])

    out = {"summary": summary, "num_checks": len(R.checks), "num_failed": len(R.failed), "failed": R.failed, "checks": R.checks}
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2, default=str))
    print(f"\n{len(R.checks) - len(R.failed)}/{len(R.checks)} checks passed -> {out_json}")
    for c in R.failed:
        print(f"  FAIL {c['check']}: {c['detail']}")
    sys.exit(1 if R.failed else 0)


if __name__ == "__main__":
    main()
