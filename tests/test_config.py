from pathlib import Path

import pytest

from dataset.process_dataset import get_profile, load_train_config
from simulation.environment_config import load_sim_config, observation_dims

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_simulation_config_loads():
    cfg = load_sim_config()
    assert cfg["task"]["id"] == "IsaacContrib-Lift-Cube-Franka-IK-Abs"
    assert cfg["task"]["action_dim"] == 8
    assert cfg["task"]["fps"] == 50
    assert cfg["versions"]["isaaclab"].startswith("3.")


def test_observation_dims():
    dims = observation_dims(load_sim_config())
    assert dims["joint_pos"] == (9,) and dims["joint_vel"] == (9,)
    assert dims["eef_pos"] == (3,) and dims["eef_quat"] == (4,)
    assert dims["table_cam"] == (128, 128, 3)


def test_missing_section_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("task: {id: x}\n")
    with pytest.raises(KeyError):
        load_sim_config(p)


def test_training_config_profiles():
    cfg = load_train_config()
    assert cfg["profile"] in cfg["profiles"]
    for name in cfg["profiles"]:
        prof = get_profile(cfg, name)
        assert Path(prof["root"]).is_absolute()
        assert prof["state_keys"], name
        assert int(prof["fps"]) > 0
    with pytest.raises(KeyError):
        get_profile(cfg, "does_not_exist")


def test_policy_config_consistent():
    p = load_train_config()["policy"]
    assert p["n_action_steps"] <= p["chunk_size"]
    assert p["dim_model"] % p["n_heads"] == 0


def test_sim_profile_keys_match_recorded_observations():
    sim = load_sim_config()
    prof = get_profile(load_train_config(), "sim_lift_scripted")
    recorded = set(observation_dims(sim))
    for k in prof["state_keys"] + prof["env_state_keys"] + prof["image_keys"]:
        assert k in recorded, k
    assert prof["fps"] == sim["task"]["fps"]


def test_wrist_camera_dims_and_spawn_regions():
    from simulation.environment_config import camera_names, spawn_region

    cfg = load_sim_config()
    assert camera_names(cfg) == ["table_cam"] and "wrist_cam" not in observation_dims(cfg)
    cfg["wrist_camera"]["enabled"] = True
    assert camera_names(cfg) == ["table_cam", "wrist_cam"]
    assert observation_dims(cfg)["wrist_cam"] == (128, 128, 3)
    train, far = spawn_region(cfg, "train"), spawn_region(cfg, "heldout_far")
    assert far["y"][0] >= train["y"][1]  # held-out far region lies outside the training region
    assert spawn_region(cfg, "heldout_interp") == train
    with pytest.raises(KeyError):
        spawn_region(cfg, "nowhere")
    assert 0.055 + cfg["collection"]["success_lift_height"] < cfg["lift_z"]  # fixed lift height clears the success height
