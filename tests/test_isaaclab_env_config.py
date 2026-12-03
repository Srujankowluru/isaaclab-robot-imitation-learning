"""Runs only where Isaac Lab 3.0 is importable (kit-less is enough). Does not start Isaac Sim."""

import pytest

pytest.importorskip("isaaclab_tasks")

from simulation.environment_config import load_sim_config, make_env_cfg  # noqa: E402


def test_lift_env_cfg_with_camera():
    import gymnasium as gym

    cfg = load_sim_config()
    assert gym.spec(cfg["task"]["id"]) is not None
    env_cfg = make_env_cfg(cfg)
    assert env_cfg.scene.num_envs == 1
    assert round(1.0 / (env_cfg.sim.dt * env_cfg.decimation)) == cfg["task"]["fps"]
    cam = getattr(env_cfg.scene, cfg["camera"]["name"])
    assert (cam.height, cam.width) == (cfg["camera"]["height"], cfg["camera"]["width"])
    assert env_cfg.actions.arm_action.controller.command_type == "pose"
    assert env_cfg.actions.arm_action.controller.use_relative_mode is False
    assert env_cfg.observations.policy.enable_corruption is False
    # Without a re-render after reset the first camera image of a later episode is the previous episode's last one.
    assert env_cfg.num_rerenders_on_reset >= 1


def test_wrist_camera_spawn_region_and_scene_variation():
    cfg = load_sim_config()
    cfg["wrist_camera"] = dict(cfg["wrist_camera"], enabled=True)
    env_cfg = make_env_cfg(cfg, spawn="heldout_far", light_intensity=1200.0, table_cam_shift=(0.0, 0.05, 0.0))
    wrist = getattr(env_cfg.scene, cfg["wrist_camera"]["name"])
    assert (wrist.height, wrist.width) == (128, 128)
    assert "panda_hand" in wrist.prim_path
    pose = env_cfg.events.reset_object_position.params["pose_range"]
    assert tuple(pose["y"]) == (0.15, 0.25) and tuple(pose["x"]) == (-0.1, 0.1)
    assert env_cfg.scene.light.spawn.intensity == 1200.0
    table = getattr(env_cfg.scene, cfg["camera"]["name"])
    assert tuple(table.offset.pos) == pytest.approx((1.0, 0.05, 0.4))
    # defaults leave the stock scene alone
    stock = make_env_cfg(load_sim_config())
    assert tuple(stock.events.reset_object_position.params["pose_range"]["y"]) == (-0.25, 0.25)
    assert not hasattr(stock.scene, "wrist_cam")
