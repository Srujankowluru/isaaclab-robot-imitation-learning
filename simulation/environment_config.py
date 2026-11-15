"""Isaac Lab environment configuration for the Franka cube-lift task with a fixed camera.

The pure-Python helpers (`load_sim_config`, `observation_dims`) work without Isaac Sim.
`make_env_cfg` imports Isaac Lab lazily and must run in a Python environment where Isaac Lab
3.0 is installed (see INSTALLATION.md).

We reuse the stock `IsaacContrib-Lift-Cube-Franka-IK-Abs` task unchanged (robot, table, cube,
physics, IK action) and only add one RGB camera sensor, configured like the table camera of the
official visuomotor stacking task.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIM_CONFIG = REPO_ROOT / "configs" / "simulation.yaml"


def load_sim_config(path: str | Path = DEFAULT_SIM_CONFIG) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for section in ("task", "camera", "recorded_observations", "collection"):
        if section not in cfg:
            raise KeyError(f"{path}: missing section '{section}'")
    return cfg


def observation_dims(cfg: dict) -> dict[str, tuple[int, ...]]:
    """Per-step shapes of everything the collector records (camera last, HWC uint8)."""
    dims = {k: (int(v),) for k, v in cfg["recorded_observations"].items()}
    cam = cfg["camera"]
    dims[cam["name"]] = (int(cam["height"]), int(cam["width"]), 3)
    return dims


def make_env_cfg(cfg: dict):
    """Build the Isaac Lab env config. Requires Isaac Lab (imports are deliberately lazy)."""
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    import isaaclab_tasks  # noqa: F401  (registers the gym tasks)
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    task = cfg["task"]
    env_cfg = parse_env_cfg(task["id"], device=task["device"], num_envs=int(task["num_envs"]))
    env_cfg.seed = int(cfg["collection"].get("seed", 0))
    env_cfg.episode_length_s = float(task["episode_length_s"])
    # Demonstrations should not be corrupted with observation noise.
    env_cfg.observations.policy.enable_corruption = False

    cam = cfg["camera"]
    setattr(
        env_cfg.scene,
        cam["name"],
        CameraCfg(
            prim_path="{ENV_REGEX_NS}/" + cam["name"],
            update_period=0.0,
            height=int(cam["height"]),
            width=int(cam["width"]),
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=float(cam["focal_length"]),
                focus_distance=400.0,
                horizontal_aperture=float(cam["horizontal_aperture"]),
                clipping_range=tuple(cam["clipping_range"]),
            ),
            offset=CameraCfg.OffsetCfg(pos=tuple(cam["pos"]), rot=tuple(cam["rot_xyzw"]), convention=cam["convention"]),
        ),
    )
    return env_cfg


def _t(x):
    """Isaac Lab 3.0 exposes sensor/asset buffers as Warp arrays with a `.torch` view."""
    return x.torch if hasattr(x, "torch") else x


def read_step_observation(env, cfg: dict) -> dict:
    """Read the recorded quantities for env 0 directly from the scene, as numpy arrays."""
    scene = env.unwrapped.scene
    origin = _t(scene.env_origins)[0]
    robot = scene["robot"]
    ee = scene["ee_frame"]
    obj = scene["object"]
    cam = scene[cfg["camera"]["name"]]
    rgb = _t(cam.data.output["rgb"])[0, ..., :3]
    target_b = env.unwrapped.command_manager.get_command("object_pose")[0, :3]
    # The command is expressed in the robot base frame; the base sits at the env origin, unrotated.
    root = _t(robot.data.root_pos_w)[0] - origin
    joint_pos = _t(robot.data.joint_pos)[0]
    out = {
        "joint_pos": joint_pos,
        "finger_pos": joint_pos[-2:],
        "joint_vel": _t(robot.data.joint_vel)[0],
        "eef_pos": _t(ee.data.target_pos_w)[0, 0] - origin,
        "eef_quat": _t(ee.data.target_quat_w)[0, 0],
        "object_pos": _t(obj.data.root_pos_w)[0] - origin,
        "target_pos": target_b + root,
        cfg["camera"]["name"]: rgb,
    }
    return {k: v.detach().cpu().numpy() for k, v in out.items()}
