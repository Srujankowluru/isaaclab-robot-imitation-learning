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


def camera_names(cfg: dict) -> list[str]:
    """Cameras that are active for this configuration, table camera first."""
    names = [cfg["camera"]["name"]]
    wrist = cfg.get("wrist_camera", {})
    if wrist.get("enabled"):
        names.append(wrist["name"])
    return names


def observation_dims(cfg: dict) -> dict[str, tuple[int, ...]]:
    """Per-step shapes of everything the collector records (cameras last, HWC uint8)."""
    dims: dict[str, tuple[int, ...]] = {k: (int(v),) for k, v in cfg["recorded_observations"].items()}
    cams = [cfg["camera"]]
    if cfg.get("wrist_camera", {}).get("enabled"):
        cams.append(cfg["wrist_camera"])
    for cam in cams:
        dims[cam["name"]] = (int(cam["height"]), int(cam["width"]), 3)
    return dims


def spawn_region(cfg: dict, name: str) -> dict[str, tuple[float, float]]:
    """x/y offset ranges for a named cube spawn region."""
    try:
        reg = cfg["spawn"][name]
    except KeyError as e:
        raise KeyError(f"unknown spawn region {name!r}; available: {sorted(cfg.get('spawn', {}))}") from e
    return {ax: (float(reg[ax][0]), float(reg[ax][1])) for ax in ("x", "y")}


def make_env_cfg(cfg: dict, spawn: str | None = None, light_intensity: float | None = None, table_cam_shift: tuple[float, float, float] | None = None):
    """Build the Isaac Lab env config. Requires Isaac Lab (imports are deliberately lazy).

    spawn: name of a region in cfg["spawn"] (cube reset range); None keeps the stock task's range.
    light_intensity / table_cam_shift: build-time scene variation for robustness evaluation.
    """
    import isaaclab.sim as sim_utils
    import isaaclab_tasks  # noqa: F401  (registers the gym tasks)
    from isaaclab.sensors import CameraCfg
    from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

    task = cfg["task"]
    env_cfg = parse_env_cfg(task["id"], device=task["device"], num_envs=int(task["num_envs"]))
    env_cfg.seed = int(cfg["collection"].get("seed", 0))
    env_cfg.episode_length_s = float(task["episode_length_s"])
    # Demonstrations should not be corrupted with observation noise.
    env_cfg.observations.policy.enable_corruption = False
    # Without a re-render after reset, the first camera image of every episode after the first is the
    # previous episode's last image (found in the Phase 2 stage-1 smoke test: scripts/check_camera_sync.py).
    env_cfg.num_rerenders_on_reset = 1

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
    wrist = cfg.get("wrist_camera", {})
    if wrist.get("enabled"):
        setattr(
            env_cfg.scene,
            wrist["name"],
            CameraCfg(
                prim_path=wrist["prim_path"],
                update_period=0.0,
                height=int(wrist["height"]),
                width=int(wrist["width"]),
                data_types=["rgb"],
                spawn=sim_utils.PinholeCameraCfg(
                    focal_length=float(wrist["focal_length"]),
                    focus_distance=400.0,
                    horizontal_aperture=float(wrist["horizontal_aperture"]),
                    clipping_range=tuple(wrist["clipping_range"]),
                ),
                offset=CameraCfg.OffsetCfg(pos=tuple(wrist["pos"]), rot=tuple(wrist["rot_xyzw"]), convention=wrist["convention"]),
            ),
        )
    if spawn is not None:
        reg = spawn_region(cfg, spawn)
        pose_range = dict(env_cfg.events.reset_object_position.params["pose_range"])
        pose_range.update({"x": reg["x"], "y": reg["y"]})
        env_cfg.events.reset_object_position.params["pose_range"] = pose_range
    if light_intensity is not None:
        env_cfg.scene.light.spawn.intensity = float(light_intensity)
    if table_cam_shift is not None:
        table = getattr(env_cfg.scene, cam["name"])
        table.offset.pos = tuple(float(p) + float(d) for p, d in zip(cam["pos"], table_cam_shift, strict=True))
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
    images = {name: _t(scene[name].data.output["rgb"])[0, ..., :3] for name in camera_names(cfg)}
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
        **images,
    }
    return {k: v.detach().cpu().numpy() for k, v in out.items()}
