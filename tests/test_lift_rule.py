"""The pick-and-vertical-lift rule, the relabelling gate and the stale-first-frame gate (no simulator needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from dataset.demo_io import DemoWriter, Episode
from dataset.integrity import StaleFrameError, stale_first_frames
from dataset.lift_rule import apply_vertical_lift_rule, rule_params
from dataset.process_dataset import RelabelError, convert, load_train_config

ROOT = Path(__file__).resolve().parents[1]
DOWN = [0.0, 1.0, 0.0, 0.0]


def one(eef, cube, fingers, grip=1.0, pos=None, z=0.30):
    a = np.array([[*(cube if pos is None else pos), *DOWN, grip]], np.float32)
    return apply_vertical_lift_rule(a, np.array([eef], np.float32), np.array([cube], np.float32), np.array([[fingers, fingers]], np.float32), z)[0]


CUBE = [0.5, 0.1, 0.021]


def test_hold_closes_only_when_the_hand_is_on_the_cube_with_open_fingers():
    a = one([0.5, 0.1, 0.03], CUBE, 0.04)
    assert a[-1] == -1.0 and np.allclose(a[:3], CUBE)
    assert one([0.5, 0.1, 0.045], CUBE, 0.04)[-1] == 1.0  # 2.4 cm away: still approaching (this closed at version 1)


def test_lift_needs_the_cube_in_the_hand_and_fingers_at_cube_width():
    a = one([0.51, 0.09, 0.03], CUBE, 0.024)
    assert a[-1] == -1.0 and a[2] == pytest.approx(0.30) and np.allclose(a[:2], [0.51, 0.09])  # straight up from the hand
    assert one([0.51, 0.09, 0.03], CUBE, 0.017)[-1] == 1.0  # fingers closed on nothing: reopen, no lift
    assert one([0.5, 0.3, 0.2], CUBE, 0.024)[-1] == 1.0  # cube left behind: no lift
    assert one([0.5, 0.1, 0.03], CUBE, 0.035)[-1] == -1.0  # still closing around the cube (hold)


def test_rule_is_idempotent_and_never_reads_a_target():
    rng = np.random.default_rng(0)
    T = 200
    eef = rng.uniform(0.0, 0.1, (T, 3)).astype(np.float32) + np.array([0.45, 0.05, 0.0], np.float32)
    cube = np.tile(np.array(CUBE, np.float32), (T, 1))
    fingers = rng.choice([0.04, 0.035, 0.024, 0.017], size=(T, 2)).astype(np.float32)
    base = np.tile(np.array([*CUBE, *DOWN, 1.0], np.float32), (T, 1))
    once = apply_vertical_lift_rule(base, eef, cube, fingers, 0.3)
    twice = apply_vertical_lift_rule(once, eef, cube, fingers, 0.3)
    np.testing.assert_array_equal(once, twice)


def test_config_files_agree_on_the_rule():
    sim = yaml.safe_load(open(ROOT / "configs" / "simulation.yaml"))
    cfg = load_train_config()
    expected = rule_params(sim["lift_rule"])
    assert expected == rule_params(None)  # code defaults = simulation.yaml
    visual = [p for n, p in cfg["profiles"].items() if n.startswith("lift_")]
    assert len(visual) == 4
    for prof in visual:
        assert rule_params(prof) == expected
        assert prof["vertical_lift_fixed_z"] == sim["lift_z"]


# ----------------------------------------------------------------------------- the gates in convert()
def _episode(rng, lateral: bool, T=30, size=8) -> Episode:
    """A hand that descends onto the cube, closes, and rises. Actions come from the rule (or a lateral target lift)."""
    eef = np.zeros((T, 3), np.float32)
    fingers = np.full((T, 2), 0.04, np.float32)
    cube = np.tile(np.array(CUBE, np.float32), (T, 1))
    for t in range(T):
        eef[t] = [0.5, 0.1, max(0.03, 0.2 - 0.02 * t)] if t < 12 else [0.5, 0.1, 0.03 + 0.01 * (t - 12)]
        if t >= 11:
            fingers[t] = 0.024
    base = np.tile(np.array([*CUBE, *DOWN, 1.0], np.float32), (T, 1))
    actions = apply_vertical_lift_rule(base, eef, cube, fingers, 0.30)
    if lateral:  # same grasp, but the lift goes to a (random) target off to the side
        lift = actions[:, 2] == np.float32(0.30)
        actions[lift, :3] = [0.45, -0.2, 0.40]
    joint = np.zeros((T, 9), np.float32)
    joint[:, -2:] = fingers
    obs = {"eef_pos": eef, "eef_quat": np.tile(np.array(DOWN, np.float32), (T, 1)), "joint_pos": joint, "object_pos": cube,
           "target_pos": np.tile(np.array([0.45, -0.2, 0.40], np.float32), (T, 1)),
           # a scene that changes slowly within an episode and differs between episodes
           "table_cam": np.clip(rng.integers(0, 200, (1, size, size, 3)) + 2 * np.arange(T)[:, None, None, None], 0, 255).astype(np.uint8)}
    return Episode(actions=actions, obs=obs, success=True, termination="success")


def _write(path, episodes):
    with DemoWriter(path, source="isaaclab_scripted", task="test", fps=50) as w:
        for i, ep in enumerate(episodes):
            ep.attrs["attempt"] = i + 1
            w.add_episode(ep)


def _profile(tmp, raw):
    return {"name": "t", "raw_hdf5": str(raw), "root": str(tmp / "ds"), "repo_id": "local/t", "fps": 50, "task": "x",
            "state_keys": ["eef_pos", "eef_quat", "finger_pos"], "env_state_keys": [], "image_keys": ["table_cam"],
            "observation_mode": "visual", "vertical_lift_fixed_z": 0.30}


SPLIT = {"val_fraction": 0.5, "seed": 0}


def test_teacher_that_already_follows_the_rule_converts_with_zero_relabelled_steps(tmp_path):
    rng = np.random.default_rng(1)
    _write(tmp_path / "raw.hdf5", [_episode(rng, lateral=False) for _ in range(2)])
    root = convert(_profile(tmp_path, tmp_path / "raw.hdf5"), SPLIT)
    prov = json.loads((root / "provenance.json").read_text())
    assert prov["action_labels"]["recorded_steps_changed_by_profile"] == 0
    assert prov["action_labels"]["meaning"] == "labels are the teacher's recorded actions"
    assert prov["vertical_lift_rule"]["version"] == 2 and prov["observation_mode"] == "visual"
    meta = json.loads((root / "episodes_meta.json").read_text())
    assert [m["converted"] for m in meta] == [True, True]


def test_lateral_lift_teacher_is_refused_not_silently_relabelled(tmp_path):
    rng = np.random.default_rng(2)
    _write(tmp_path / "raw.hdf5", [_episode(rng, lateral=True) for _ in range(2)])
    with pytest.raises(RelabelError):
        convert(_profile(tmp_path, tmp_path / "raw.hdf5"), SPLIT)
    assert not (tmp_path / "ds").exists()
    root = convert(_profile(tmp_path, tmp_path / "raw.hdf5"), SPLIT, allow_relabel=True)  # explicit, diagnostic
    assert json.loads((root / "provenance.json").read_text())["action_labels"]["recorded_steps_changed_by_profile"] > 0


def test_failed_episodes_are_listed_and_dropped_only_when_asked(tmp_path):
    rng = np.random.default_rng(3)
    good, bad = _episode(rng, lateral=False), _episode(rng, lateral=False)
    bad.success, bad.termination = False, "time_out"
    _write(tmp_path / "raw.hdf5", [good, bad, _episode(rng, lateral=False)])
    root = convert(_profile(tmp_path, tmp_path / "raw.hdf5"), SPLIT)
    meta = json.loads((root / "episodes_meta.json").read_text())
    assert [(m["success"], m["converted"]) for m in meta] == [(True, True), (False, False), (True, True)]
    root2 = convert(dict(_profile(tmp_path, tmp_path / "raw.hdf5"), root=str(tmp_path / "ds2")), SPLIT, successful_only=False)
    meta2 = json.loads((root2 / "episodes_meta.json").read_text())
    assert [m["dataset_episode_index"] for m in meta2] == [0, 1, 2] and meta2[1]["termination"] == "time_out"
    assert [m["suitable_for_training"] for m in meta2] == [True, False, True]
    split2 = json.loads((root2 / "split.json").read_text())
    assert split2["excluded"] == [1] and 1 not in split2["train"] + split2["val"]  # kept for analysis, never trained on
    assert json.loads((root2 / "provenance.json").read_text())["episodes_failed_included"] == 1


def test_stale_first_frame_is_detected_and_refused(tmp_path):
    rng = np.random.default_rng(4)
    a, b = _episode(rng, lateral=False), _episode(rng, lateral=False)
    b.obs["table_cam"][0] = a.obs["table_cam"][-1]  # the previous episode's last image shows up as the first one
    _write(tmp_path / "raw.hdf5", [a, b])
    imgs = [{"name": f"demo_{i}", "attempt": i + 1, "images": {"table_cam": e.obs["table_cam"]}} for i, e in enumerate([a, b])]
    assert stale_first_frames(imgs, ["table_cam"])["stale"] == ["demo_1"]
    with pytest.raises(StaleFrameError):
        convert(_profile(tmp_path, tmp_path / "raw.hdf5"), SPLIT)
    # an episode that follows a discarded attempt cannot be checked and is reported as such, not as clean
    imgs[1]["attempt"] = 3
    r = stale_first_frames(imgs, ["table_cam"])
    assert r["stale"] == [] and r["unverifiable"] == ["demo_1"]


def test_data_from_an_older_rule_version_is_refused_even_if_no_step_differs(tmp_path):
    rng = np.random.default_rng(5)
    path = tmp_path / "raw.hdf5"
    with DemoWriter(path, source="isaaclab_scripted", task="t", fps=50, env_args={"teacher": "vertical_lift"}) as w:  # no recorded rule = version 1
        for i in range(2):
            ep = _episode(rng, lateral=False)
            ep.attrs["attempt"] = i + 1
            w.add_episode(ep)
    with pytest.raises(RelabelError, match="different vertical-lift rule"):
        convert(_profile(tmp_path, path), SPLIT)
    rule = {"version": 2, "lift_z": 0.30, **rule_params(None)}
    path2 = tmp_path / "raw2.hdf5"
    with DemoWriter(path2, source="isaaclab_scripted", task="t", fps=50, env_args={"teacher": "vertical_lift", "vertical_lift_rule": rule}) as w:
        for i in range(2):
            ep = _episode(rng, lateral=False)
            ep.attrs["attempt"] = i + 1
            w.add_episode(ep)
    convert(dict(_profile(tmp_path, path2), root=str(tmp_path / "ds2")), SPLIT)
