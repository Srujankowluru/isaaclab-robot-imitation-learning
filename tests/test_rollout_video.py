"""Rollout video recording and the swapped-camera ablation (offline; no simulator)."""

import numpy as np
import pytest

from policy.rollout_analysis import ABLATIONS, ablate_image, swap_camera_frames
from simulation.rollout_video import SCALE, VIDEO_FPS, EpisodeRecorder, should_record, write_video

cv2 = pytest.importorskip("cv2")


def frames(seed=0):
    rng = np.random.default_rng(seed)
    return {"table_cam": rng.integers(0, 255, (128, 128, 3), dtype=np.uint8), "wrist_cam": rng.integers(0, 255, (128, 128, 3), dtype=np.uint8)}


def test_representative_selection_writes_first_episode_of_each_category():
    seen, written = set(), []
    for ep, cat in enumerate(["success", "no_grasp_attempt", "success", "missed_grasp", "no_grasp_attempt", "dropped"]):
        if should_record(ep, cat, seen, None, True):
            written.append((ep, cat))
        seen.add(cat)
    assert written == [(0, "success"), (1, "no_grasp_attempt"), (3, "missed_grasp"), (5, "dropped")]


def test_explicit_episodes_and_off_by_default():
    assert should_record(4, "success", {"success"}, {4}, False)
    assert not should_record(4, "success", set(), None, False)
    assert not should_record(4, "success", set(), set(), False)


def test_recorder_composes_both_cameras_without_touching_inputs():
    f = frames()
    before = {k: v.copy() for k, v in f.items()}
    rec = EpisodeRecorder(["table_cam", "wrist_cam"])
    rec.add(f, 0, 1.0, 0.123)
    rec.add(f, 1, -1.0, 0.004)
    assert len(rec) == 2
    h, w = rec.frames[0].shape[:2]
    assert (w, h) == (256, 128 + 22)
    # the camera views are carried over unchanged; only the caption bar is added
    np.testing.assert_array_equal(rec.frames[0][:128, :128], f["table_cam"])
    np.testing.assert_array_equal(rec.frames[0][:128, 128:], f["wrist_cam"])
    for k in f:
        np.testing.assert_array_equal(f[k], before[k])
    rec.reset()
    assert len(rec) == 0


def test_video_file_is_written_and_readable(tmp_path):
    rec = EpisodeRecorder(["table_cam"])
    for t in range(12):
        rec.add({"table_cam": np.full((128, 128, 3), 10 * t, np.uint8)}, t, 1.0, 0.1)
    out = rec.write(tmp_path / "sub" / "ep00_success.mp4", "header")
    assert out.exists() and out.stat().st_size > 0
    cap = cv2.VideoCapture(str(out))
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 12
    assert cap.get(cv2.CAP_PROP_FRAME_WIDTH) == 128 * SCALE
    assert round(cap.get(cv2.CAP_PROP_FPS)) == VIDEO_FPS
    with pytest.raises(ValueError):
        write_video(tmp_path / "empty.mp4", [])


def test_swap_cameras_ablation():
    f = frames()
    out = swap_camera_frames({**f, "eef_pos": np.zeros(3)}, ["table_cam", "wrist_cam"])
    np.testing.assert_array_equal(out["table_cam"], f["wrist_cam"])
    np.testing.assert_array_equal(out["wrist_cam"], f["table_cam"])
    np.testing.assert_array_equal(out["eef_pos"], np.zeros(3))
    assert "swap_cameras" in ABLATIONS
    with pytest.raises(ValueError):
        swap_camera_frames(f, ["table_cam"])  # single-camera policies cannot be swapped
    with pytest.raises(ValueError):
        ablate_image(f["table_cam"], "swap_cameras")


def test_empty_recorder_is_truthy():
    assert bool(EpisodeRecorder(["table_cam"]))
