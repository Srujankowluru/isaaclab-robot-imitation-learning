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
