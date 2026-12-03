import json

import h5py
import numpy as np
import pytest

from dataset.demo_io import DemoWriter, Episode, read_episodes, read_file_attrs
from dataset.process_dataset import ACTION, ENV_STATE, STATE, convert, load_episodes, make_split
from dataset.validate_dataset import validate
from tests.conftest import IMAGE_SIZE, tiny_profile


def test_synthetic_raw_file_is_flagged(raw_hdf5):
    attrs = read_file_attrs(raw_hdf5)
    assert attrs["source"] == "synthetic" and bool(attrs["synthetic"])
    eps = list(read_episodes(raw_hdf5))
    assert len(eps) == 4
    ep = eps[0]
    assert ep.actions.shape[1] == 8
    assert ep.obs["joint_pos"].shape == (len(ep), 9)
    assert ep.obs["table_cam"].shape == (len(ep), IMAGE_SIZE, IMAGE_SIZE, 3)
    assert ep.obs["table_cam"].dtype == np.uint8


def test_writer_rejects_bad_input(tmp_path):
    with pytest.raises(ValueError):
        DemoWriter(tmp_path / "x.hdf5", source="made_up", task="t", fps=10)
    w = DemoWriter(tmp_path / "y.hdf5", source="synthetic", task="t", fps=10)
    with pytest.raises(ValueError):
        w.add_episode(Episode(actions=np.zeros((5, 2)), obs={"a": np.zeros((4, 1))}))
    w.close()


def test_lerobot_conversion_dims(image_dataset):
    info = json.load(open(f"{image_dataset['root']}/meta/info.json"))
    f = info["features"]
    assert f[STATE]["shape"] == [25]  # 9 + 9 + 3 + 4
    assert f[ENV_STATE]["shape"] == [6]
    assert f[ACTION]["shape"] == [8]
    assert f["observation.images.table_cam"]["shape"] == [IMAGE_SIZE, IMAGE_SIZE, 3]
    assert info["total_episodes"] == 4 and info["fps"] == 50
    prov = json.load(open(f"{image_dataset['root']}/provenance.json"))
    assert prov["synthetic"] is True and prov["source"] == "synthetic"


def test_episode_loading(image_dataset, raw_hdf5):
    eps = load_episodes(image_dataset["root"])
    raw = list(read_episodes(raw_hdf5))
    assert len(eps) == len(raw)
    for e, r in zip(eps, raw, strict=True):
        assert len(e[ACTION]) == len(r)
        np.testing.assert_allclose(e[ACTION], r.actions, atol=1e-6)
        np.testing.assert_allclose(e[STATE][:, :9], r.obs["joint_pos"], atol=1e-6)
        np.testing.assert_array_equal(e["observation.images.table_cam"], r.obs["table_cam"])


def test_validation_passes(image_dataset):
    rep = validate(image_dataset["root"], fps=50, min_length=20, expected={STATE: 25, ACTION: 8, ENV_STATE: 6})
    assert rep["passed"], rep["failed"]
    assert rep["summary"]["synthetic"] is True


def test_validation_detects_missing_values_and_dim_mismatch(tmp_path, raw_hdf5):
    bad = tmp_path / "bad.hdf5"
    with h5py.File(raw_hdf5) as src, h5py.File(bad, "w") as dst:
        src.copy("data", dst)
        dst["data/demo_1/obs/joint_vel"][5, 2] = np.nan
    prof = tiny_profile(tmp_path, bad, images=False)
    convert(prof, {"val_fraction": 0.25, "seed": 0})
    rep = validate(prof["root"], fps=50, min_length=20, expected={ACTION: 7})
    names = [c["check"] for c in rep["failed"]]
    assert not rep["passed"]
    assert any("no NaN/Inf" in n and n.startswith("ep1") for n in names)
    assert "action dim == 7" in names


def test_split_disjoint_and_complete():
    s = make_split(10, 0.2, seed=3)
    assert len(s["val"]) == 2 and len(s["train"]) == 8
    assert not set(s["train"]) & set(s["val"])
    assert set(s["train"]) | set(s["val"]) == set(range(10))
    assert make_split(10, 0.2, seed=3) == s
    with pytest.raises(ValueError):
        make_split(1, 0.2, 0)
