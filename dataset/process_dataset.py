"""Convert raw demonstration HDF5 files to LeRobot v3.0 datasets and create train/val splits.

    python dataset/process_dataset.py --profile nvidia_stack_human
    python dataset/process_dataset.py --profile synthetic_lift --overwrite

Per frame the LeRobot dataset holds:
    observation.state              concat(state_keys)       float32
    observation.environment_state  concat(env_state_keys)   float32   (if any)
    observation.images.<cam>       (H, W, 3) uint8 image    (if any)
    action                         raw action               float32
Side files in the dataset root (ignored by LeRobot):
    provenance.json   where the demonstrations come from (synthetic / simulator / human), what the labels are
                      (how many recorded actions the profile replaced), and the stale-first-frame check
    split.json        episode indices of the train / val split
    episodes_meta.json  every episode of the raw file: success flag, termination, converted or not, steps relabelled
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.demo_io import SOURCES, read_episodes, read_file_attrs  # noqa: E402
from dataset.lift_rule import RULE_VERSION, apply_vertical_lift_rule, rule_params  # noqa: E402
from dataset.privileged import audit_profile  # noqa: E402

DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "training.yaml"
STATE, ENV_STATE, ACTION = "observation.state", "observation.environment_state", "action"
IMAGE_PREFIX = "observation.images."


def load_train_config(path: str | Path = DEFAULT_TRAIN_CONFIG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def get_profile(cfg: dict, name: str | None = None) -> dict:
    name = name or cfg["profile"]
    if name not in cfg["profiles"]:
        raise KeyError(f"unknown dataset profile {name!r}; available: {sorted(cfg['profiles'])}")
    prof = dict(cfg["profiles"][name])
    prof["name"] = name
    for k in ("raw_hdf5", "root"):
        prof[k] = str(REPO_ROOT / prof[k]) if not Path(prof[k]).is_absolute() else prof[k]
    return prof


def infer_source(raw_attrs: dict) -> str:
    """Isaac Lab's own recorder does not write a `source` attr; NVIDIA's public file is recognised by env name."""
    if "source" in raw_attrs:
        return str(raw_attrs["source"])
    env_args = json.loads(raw_attrs.get("env_args", "{}") or "{}")
    if "Stack-Cube-Franka" in env_args.get("env_name", ""):
        return "nvidia_isaaclab_human"
    return "isaaclab_teleop"


def build_features(prof: dict, first_episode) -> dict:
    def names(keys):
        return [f"{k}_{i}" for k in keys for i in range(first_episode.obs[k].shape[1])]

    features = {
        STATE: {"dtype": "float32", "shape": (len(names(prof["state_keys"])),), "names": names(prof["state_keys"])},
        ACTION: {
            "dtype": "float32",
            "shape": (first_episode.actions.shape[1],),
            "names": [f"action_{i}" for i in range(first_episode.actions.shape[1])],
        },
    }
    if prof["env_state_keys"]:
        n = names(prof["env_state_keys"])
        features[ENV_STATE] = {"dtype": "float32", "shape": (len(n),), "names": n}
    for cam in prof["image_keys"]:
        h, w, c = first_episode.obs[cam].shape[1:]
        features[IMAGE_PREFIX + cam] = {"dtype": "image", "shape": (h, w, c), "names": ["height", "width", "channels"]}
    return features


def label_keys(prof: dict) -> list[str]:
    """Raw observations that only the LABELS need (the demonstrator knows the cube; the policy does not)."""
    if prof.get("vertical_lift_fixed_z") is not None or prof.get("vertical_lift_when_grasped"):
        return ["object_pos", "eef_pos", "joint_pos"] + (["target_pos"] if prof.get("vertical_lift_when_grasped") else [])
    return []


def relabels_actions(prof: dict) -> bool:
    """True when the profile replaces the teacher's recorded actions with different ones."""
    return bool(prof.get("vertical_lift_fixed_z") is not None or prof.get("vertical_lift_when_grasped") or prof.get("lift_on_close"))


def relabel_actions(prof: dict, ep) -> np.ndarray:
    """The profile's action labels BEFORE any representation change (xy offsets). Equal to the recorded actions
    when the profile does not relabel, or when the teacher already acted by the profile's rule."""
    actions = ep.actions.astype(np.float32, copy=True)
    fixed_z = prof.get("vertical_lift_fixed_z")
    if fixed_z is not None:
        # Grasp, then lift straight up from where the hand already is, to one fixed height. Nothing about the
        # cube reaches the policy: the cube position only decides WHEN the hand is on the cube (a label, not an
        # input). The rule lives in dataset/lift_rule.py so the collector can apply the very same one.
        actions = apply_vertical_lift_rule(
            actions,
            ep.obs["eef_pos"],
            ep.obs["object_pos"],
            ep.obs["finger_pos"],
            float(fixed_z),
            **rule_params(prof),
        )
    # Close as soon as the hand is on the cube, and only then lift straight up. The recorded close
    # command is a single frame, so a reactive policy never emits it. A sideways lift sweeps the cube
    # out of the fingers; the goal height with the cube's own xy does not.
    elif prof.get("vertical_lift_when_grasped"):
        obj = ep.obs["object_pos"]
        dist = np.linalg.norm(ep.obs["eef_pos"] - obj, axis=1)
        shut = ep.obs["finger_pos"].mean(axis=1) < 0.03
        hold = (dist < 0.025) & ~shut
        actions[hold, :3] = obj[hold]
        actions[hold, -1] = -1.0
        lift = shut & ((actions[:, -1] < 0) | (dist < 0.025))
        actions[lift, :2] = obj[lift, :2]
        actions[lift, 2] = ep.obs["target_pos"][lift, 2]
        actions[lift, -1] = -1.0
    elif prof.get("lift_on_close"):
        actions[actions[:, -1] < 0, :3] = ep.obs["target_pos"][actions[:, -1] < 0]
    return actions


def episode_to_frames(prof: dict, ep) -> dict[str, np.ndarray]:
    actions = relabel_actions(prof, ep)
    # Predict xy as an offset from the measured cube. An absolute command drifts onto the wrong cube
    # once the hand leaves the demonstrated path; adding the cube position back each step cannot.
    if prof.get("action_xy_relative_to") == "object_pos":
        actions[:, :2] -= ep.obs["object_pos"][:, :2]
    out = {
        STATE: np.concatenate([ep.obs[k] for k in prof["state_keys"]], axis=1).astype(np.float32),
        ACTION: actions,
    }
    if prof["env_state_keys"]:
        out[ENV_STATE] = np.concatenate([ep.obs[k] for k in prof["env_state_keys"]], axis=1).astype(np.float32)
    for cam in prof["image_keys"]:
        out[IMAGE_PREFIX + cam] = ep.obs[cam].astype(np.uint8)
    return out


def make_split(num_episodes: int, val_fraction: float, seed: int) -> dict[str, list[int]]:
    if num_episodes < 2:
        raise ValueError("need at least 2 episodes for a train/val split")
    idx = np.random.default_rng(seed).permutation(num_episodes)
    n_val = min(max(1, round(num_episodes * val_fraction)), num_episodes - 1)
    return {"train": sorted(int(i) for i in idx[n_val:]), "val": sorted(int(i) for i in idx[:n_val])}


class RelabelError(ValueError):
    """The profile would replace what the teacher did with different actions, and nobody said that is intended."""


def convert(
    prof: dict,
    split_cfg: dict,
    overwrite: bool = False,
    successful_only: bool = True,
    allow_relabel: bool = False,
    allow_stale_first_frame: bool = False,
) -> Path:
    """Raw HDF5 -> LeRobot dataset.

    Refuses (unless explicitly allowed) when
      * the profile's labels differ from the teacher's recorded actions (`RelabelError`): demonstrations whose
        actions are replaced by a different behaviour are a different experiment, not a conversion;
      * a camera profile is built from data whose first image of an episode is the previous episode's last
        (`StaleFrameError`, dataset/integrity.py).
    Failed episodes are dropped only when `successful_only` (default); either way every episode of the raw file is
    listed in `episodes_meta.json` with its success flag, termination and whether it was converted.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from dataset.integrity import StaleFrameError, stale_first_frames

    root = Path(prof["root"])
    if root.exists():
        if not overwrite:
            raise FileExistsError(f"{root} exists (use --overwrite)")
    raw_attrs = read_file_attrs(prof["raw_hdf5"])
    source = infer_source(raw_attrs)
    privacy = audit_profile(prof)
    keys = prof["state_keys"] + prof["env_state_keys"] + prof["image_keys"]
    load_keys = [k for k in keys if k != "finger_pos"]
    for k in label_keys(prof):
        if k not in load_keys:
            load_keys.append(k)
    if "finger_pos" in keys and "joint_pos" not in load_keys:
        load_keys.append("joint_pos")
    all_episodes = list(read_episodes(prof["raw_hdf5"], obs_keys=load_keys, successful_only=False))
    if not all_episodes:
        raise RuntimeError(f"no episodes in {prof['raw_hdf5']}")
    if "finger_pos" in keys or label_keys(prof):
        for ep in all_episodes:
            ep.obs["finger_pos"] = ep.obs["joint_pos"][:, -2:]

    # A teacher that already follows the vertical-lift rule must have followed THIS version of it. The rule only overwrites
    # hold / lift commands, so data from an older rule can pass the step comparison below while embodying another behaviour.
    env_args = json.loads(raw_attrs.get("env_args", "{}") or "{}")
    if prof.get("vertical_lift_fixed_z") is not None and env_args.get("teacher") == "vertical_lift" and not allow_relabel:
        used = env_args.get("vertical_lift_rule") or {"version": 1}
        want = {"version": RULE_VERSION, "lift_z": float(prof["vertical_lift_fixed_z"]), **rule_params(prof)}
        diff = {k: (used.get(k), v) for k, v in want.items() if used.get(k) != v}
        if diff:
            raise RelabelError(f"{prof['raw_hdf5']} was collected with a different vertical-lift rule than profile {prof['name']!r} (file, profile): {diff}")
    episodes = [e for e in all_episodes if e.success or not successful_only]
    if not episodes:
        raise RuntimeError(f"no episodes to convert in {prof['raw_hdf5']} (successful_only={successful_only})")
    selected = {e.attrs["name"] for e in episodes}

    # --- integrity gates, before anything is written (only for episodes that will be converted)
    stale = {"checked": [], "stale": [], "unverifiable": [], "details": {}}
    if prof["image_keys"]:
        stale = stale_first_frames(
            [{"name": e.attrs["name"], "attempt": e.attrs.get("attempt"), "images": {c: e.obs[c] for c in prof["image_keys"]}} for e in all_episodes],
            prof["image_keys"],
        )
        stale_used = [n for n in stale["stale"] if n in selected]
        if stale_used and not allow_stale_first_frame:
            raise StaleFrameError(
                f"{prof['raw_hdf5']}: first camera image equals the previous episode's last image in {stale_used}; "
                "collect again with num_rerenders_on_reset >= 1 (or pass allow_stale_first_frame=True for analysis only)"
            )
    relabel_counts = []
    for ep in all_episodes:
        rec = ep.actions.astype(np.float32)
        lab = relabel_actions(prof, ep)
        relabel_counts.append(int((np.abs(lab - rec).max(axis=1) > 1e-6).sum()))
    relabelled = int(sum(c for e, c in zip(all_episodes, relabel_counts, strict=True) if e.attrs["name"] in selected))
    if relabels_actions(prof) and relabelled and not allow_relabel:
        per_ep = [c for e, c in zip(all_episodes, relabel_counts, strict=True) if e.attrs["name"] in selected]
        raise RelabelError(
            f"profile {prof['name']!r} would change {relabelled} of {sum(len(e) for e in episodes)} recorded teacher actions "
            f"({per_ep} per converted episode). Collect demonstrations whose actions already follow the profile, "
            "or pass allow_relabel=True (--allow-relabel) for a diagnostic conversion."
        )

    if root.exists():
        shutil.rmtree(root)

    ds = LeRobotDataset.create(
        repo_id=prof["repo_id"],
        fps=int(prof["fps"]),
        features=build_features(prof, episodes[0]),
        root=root,
        robot_type="franka_panda",
        use_videos=False,
    )
    for ep in episodes:
        frames = episode_to_frames(prof, ep)
        for t in range(len(ep)):
            ds.add_frame({k: v[t] for k, v in frames.items()} | {"task": prof["task"]})
        ds.save_episode()
    ds.finalize()

    # Failed demonstrations stay in the dataset (for analysis) but are listed under "excluded" and are in neither the train
    # nor the val split, so nothing that trains or validates on split.json can use them.
    suitable = [i for i, e in enumerate(episodes) if e.success]
    excluded = [i for i, e in enumerate(episodes) if not e.success]
    sub = make_split(len(suitable), float(split_cfg["val_fraction"]), int(split_cfg["seed"]))
    split = {"train": sorted(suitable[i] for i in sub["train"]), "val": sorted(suitable[i] for i in sub["val"]), "excluded": excluded}
    (root / "split.json").write_text(json.dumps(split, indent=2))
    meta = []
    converted = {id(e) for e in episodes}
    out_index = 0
    for raw_i, (e, n_rel) in enumerate(zip(all_episodes, relabel_counts, strict=True)):
        is_conv = id(e) in converted
        meta.append(
            {
                "dataset_episode_index": out_index if is_conv else None,
                "raw_demo": e.attrs["name"],
                "attempt": e.attrs.get("attempt"),
                "success": bool(e.success),
                "termination": e.termination,
                "steps": len(e),
                "converted": is_conv,
                "relabelled_steps": n_rel,
                "suitable_for_training": bool(is_conv and e.success),
                "training_note": None
                if not is_conv
                else ("demonstration succeeded" if e.success else f"failed demonstration ({e.termination}); kept for analysis, excluded from the train/val split"),
            }
        )
        out_index += int(is_conv)
    (root / "episodes_meta.json").write_text(json.dumps(meta, indent=2))
    provenance = {
        "source": source,
        "source_description": SOURCES.get(source, "unknown"),
        "synthetic": source == "synthetic",
        "raw_file": str(Path(prof["raw_hdf5"]).relative_to(REPO_ROOT))
        if Path(prof["raw_hdf5"]).is_relative_to(REPO_ROOT)
        else prof["raw_hdf5"],
        "raw_env_args": raw_attrs.get("env_args", ""),
        "raw_task": raw_attrs.get("task", ""),
        "profile": prof["name"],
        "num_episodes": len(episodes),
        "num_frames": int(sum(len(e) for e in episodes)),
        "successful_only": successful_only,
        "episodes_in_raw_file": len(all_episodes),
        "episodes_successful": int(sum(e.success for e in episodes)),
        "episodes_failed_included": int(sum(not e.success for e in episodes)),
        "keys": {"state": prof["state_keys"], "env_state": prof["env_state_keys"], "images": prof["image_keys"]},
        "lift_on_close": bool(prof.get("lift_on_close", False)),
        "vertical_lift_when_grasped": bool(prof.get("vertical_lift_when_grasped", False)),
        "vertical_lift_fixed_z": prof.get("vertical_lift_fixed_z"),
        "vertical_lift_rule": {"version": RULE_VERSION, **rule_params(prof)} if prof.get("vertical_lift_fixed_z") is not None else None,
        "action_labels": {
            "profile_relabels_actions": relabels_actions(prof),
            "recorded_steps_changed_by_profile": relabelled,
            "steps_converted": int(sum(len(e) for e in episodes)),
            "relabel_allowed_by_caller": bool(allow_relabel),
            "meaning": "labels are the teacher's recorded actions"
            if relabelled == 0
            else "labels DIFFER from the recorded teacher actions (diagnostic conversion)",
        },
        "stale_first_frame": {"stale": [n for n in stale["stale"] if n in selected], "unverifiable": stale["unverifiable"], "checked": len(stale["checked"]), "allowed": bool(allow_stale_first_frame)},
        **privacy,
        "action_xy_relative_to": prof.get("action_xy_relative_to"),
    }
    (root / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(
        f"[process] {provenance['num_episodes']} episodes / {provenance['num_frames']} frames "
        f"(source={source}) -> {root}; split train={len(split['train'])} val={len(split['val'])} excluded={len(split['excluded'])}"
    )
    if relabelled:
        print(f"[process] WARNING: {relabelled} recorded teacher action steps were replaced by the profile's labels")
    return root


def load_dataset_info(root: str | Path) -> tuple[dict, dict]:
    root = Path(root)
    return json.loads((root / "provenance.json").read_text()), json.loads((root / "split.json").read_text())


def load_episodes(root: str | Path, repo_id: str = "local/dataset") -> list[dict[str, np.ndarray]]:
    """Load every episode of a local LeRobot dataset as dict[feature -> (T, ...) numpy array]."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset(repo_id, root=root)
    table = ds.hf_dataset.with_format(None)
    ep_index = np.asarray(table["episode_index"])
    keys = [k for k in (STATE, ENV_STATE, ACTION, "frame_index", "timestamp") if k in ds.meta.features]
    columns = {k: np.asarray(table[k]) for k in keys}
    image_keys = [k for k in ds.meta.features if k.startswith(IMAGE_PREFIX)]
    episodes = []
    for e in range(ds.meta.total_episodes):
        rows = np.flatnonzero(ep_index == e)
        ep = {k: v[rows] for k, v in columns.items()}
        for k in image_keys:
            ep[k] = np.stack([np.asarray(table[int(r)][k].convert("RGB")) for r in rows])
        ep["episode_index"] = e
        episodes.append(ep)
    return episodes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_TRAIN_CONFIG))
    p.add_argument("--profile", default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--include-failed", action="store_true", help="also convert episodes with success=False")
    p.add_argument("--raw-hdf5", default=None, help="convert this raw file instead of the profile's")
    p.add_argument("--root", default=None, help="write the dataset here instead of the profile's root (e.g. a smoke-test directory)")
    p.add_argument("--allow-relabel", action="store_true", help="diagnostic: accept labels that differ from the recorded teacher actions")
    p.add_argument("--allow-stale-first-frame", action="store_true", help="analysis only: accept data whose first image per episode is stale")
    a = p.parse_args()
    cfg = load_train_config(a.config)
    prof = get_profile(cfg, a.profile)
    if a.raw_hdf5:
        prof["raw_hdf5"] = str(Path(a.raw_hdf5).resolve())
    if a.root:
        prof["root"] = str(Path(a.root).resolve())
        prof["repo_id"] = "local/" + Path(a.root).name
    convert(
        prof,
        cfg["split"],
        overwrite=a.overwrite,
        successful_only=not a.include_failed,
        allow_relabel=a.allow_relabel,
        allow_stale_first_frame=a.allow_stale_first_frame,
    )


if __name__ == "__main__":
    main()
