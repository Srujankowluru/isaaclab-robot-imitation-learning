"""Launch the Franka lift environment in Isaac Sim: smoke test or closed-loop ACT rollout.

Requires Isaac Sim 6.2 + Isaac Lab 3.0 (see INSTALLATION.md). Examples:

    # Build the env, hold the initial pose for 100 steps, save one camera frame and the obs shapes
    python simulation/launch_simulation.py --mode smoke

    # Closed-loop evaluation of an ACT checkpoint trained on profile `sim_lift_scripted`
    python simulation/launch_simulation.py --mode rollout \
        --checkpoint outputs/checkpoints/act_sim_lift_scripted/best --episodes 20

Rollout writes outputs/metrics/rollout_results_<profile>.json (success = cube held >= 10 cm above
its spawn height for 10 consecutive steps, same criterion as demonstration collection).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

from simulation.environment_config import load_sim_config, make_env_cfg, observation_dims, read_step_observation  # noqa: E402

parser = argparse.ArgumentParser(description="Isaac Lab Franka lift: smoke test / ACT rollout.")
parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "simulation.yaml"))
parser.add_argument("--mode", choices=["smoke", "rollout"], default="smoke")
parser.add_argument("--steps", type=int, default=100, help="smoke-test steps")
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--episodes", type=int, default=None)
parser.add_argument("--screenshots", action="store_true", help="save a third-person frame sequence of episode 0")
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402


def smoke(env, cfg: dict) -> None:
    obs = read_step_observation(env, cfg)
    expected = observation_dims(cfg)
    report = {"action_space": str(env.action_space), "obs_shapes": {k: list(v.shape) for k, v in obs.items()}}
    mismatches = {k: (list(expected[k]), list(obs[k].shape)) for k in expected if tuple(obs[k].shape) != expected[k]}
    hold = np.concatenate([obs["eef_pos"], obs["eef_quat"], [1.0]]).astype(np.float32)
    for _ in range(args_cli.steps):
        with torch.no_grad():
            env.step(torch.as_tensor(hold, device=env.unwrapped.device).unsqueeze(0))
    obs = read_step_observation(env, cfg)
    out = REPO_ROOT / "outputs" / "figures" / "sim_smoke_camera.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(obs[cfg["camera"]["name"]]).save(out)
    report |= {"steps": args_cli.steps, "shape_mismatches": mismatches, "camera_frame": str(out), "passed": not mismatches}
    (REPO_ROOT / "outputs" / "metrics").mkdir(parents=True, exist_ok=True)
    (REPO_ROOT / "outputs" / "metrics" / "sim_smoke_test.json").write_text(json.dumps(report, indent=2))
    print("[smoke]", json.dumps(report))


def matrix_to_quat_xyzw(m):
    """Rotation matrix to quaternion (x, y, z, w)."""
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w, x, y, z = 0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    return (float(x), float(y), float(z), float(w))


def look_at_quat_xyzw(pos, target, up=(0.0, 0.0, 1.0)):
    """Orientation (xyzw, "world" camera convention: +x forward, +z up) that points from pos to target."""
    f = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    f /= np.linalg.norm(f)
    left = np.cross(np.asarray(up, dtype=float), f)
    left /= np.linalg.norm(left)
    return matrix_to_quat_xyzw(np.stack([f, left, np.cross(f, left)], axis=1))


def _add_showcase(env_cfg):
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg

    pos = (1.45, -1.25, 1.05)
    env_cfg.scene.showcase_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/ShowcaseCam",
        update_period=0.0,
        height=640,
        width=960,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(focal_length=20.0, focus_distance=400.0, horizontal_aperture=20.955, clipping_range=(0.05, 4.0)),
        offset=CameraCfg.OffsetCfg(pos=pos, rot=look_at_quat_xyzw(pos, (0.4, 0.0, 0.25)), convention="world"),
    )


def _save_showcase(env, path: Path):
    from PIL import Image

    cam = env.unwrapped.scene["showcase_cam"]
    frame = cam.data.output["rgb"]
    frame = (frame.torch if hasattr(frame, "torch") else frame)[0, ..., :3].detach().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(frame).save(path)


def rollout(env, cfg: dict) -> None:
    from policy.inference import ACTInference

    if not args_cli.checkpoint:
        raise SystemExit("--checkpoint is required for --mode rollout")
    policy = ACTInference(args_cli.checkpoint)
    n = args_cli.episodes or int(cfg["rollout"]["num_episodes"])
    col = cfg["collection"]
    results = []
    for i in range(n):
        env.reset()
        policy.reset()
        obs = read_step_observation(env, cfg)
        z0, held, outcome, steps = float(obs["object_pos"][2]), 0, "time_out", 0
        closest = float(np.linalg.norm(obs["eef_pos"] - obs["object_pos"]))
        min_grip, max_lift = 1.0, 0.0
        while True:
            act = policy.act(obs)
            min_grip = min(min_grip, float(act[-1]))
            with torch.no_grad():
                _, _, term, trunc, _ = env.step(torch.as_tensor(act, device=env.unwrapped.device).unsqueeze(0))
            steps += 1
            if bool(term[0]) or bool(trunc[0]):
                outcome = "time_out" if bool(trunc[0]) else "task_termination"
                break
            obs = read_step_observation(env, cfg)
            closest = min(closest, float(np.linalg.norm(obs["eef_pos"] - obs["object_pos"])))
            max_lift = max(max_lift, float(obs["object_pos"][2] - z0))
            held = held + 1 if obs["object_pos"][2] - z0 >= float(col["success_lift_height"]) else 0
            if args_cli.screenshots and i == 0 and steps % 15 == 0:
                _save_showcase(env, REPO_ROOT / "screenshots" / f"franka_lift_{steps:04d}.png")
            if held >= int(col["success_hold_steps"]):
                outcome = "success"
                if args_cli.screenshots and i == 0:
                    _save_showcase(env, REPO_ROOT / "screenshots" / "franka_lift_success.png")
                break
        results.append({
            "episode": i,
            "outcome": outcome,
            "steps": steps,
            "max_lift_m": max_lift,
            "closest_eef_to_cube_m": closest,
            "min_gripper_cmd": min_grip,
        })
        print(f"[rollout] episode {i}: {outcome} after {steps} steps, closest {closest:.3f} m, lift {max_lift:+.3f} m")
    profile = policy.meta.get("profile", "unknown")
    summary = {
        "profile": profile,
        "checkpoint": args_cli.checkpoint,
        "task": cfg["task"]["id"],
        "num_episodes": n,
        "success_rate": sum(r["outcome"] == "success" for r in results) / n,
        "success_criterion": f"cube >= {col['success_lift_height']} m above spawn for {col['success_hold_steps']} steps",
        "episodes": results,
    }
    name = f"rollout_screenshots_{profile}.json" if args_cli.screenshots else f"rollout_results_{profile}.json"
    out = REPO_ROOT / "outputs" / "metrics" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(f"[rollout] success rate {summary['success_rate']:.0%} over {n} episodes -> {out}")


def main():
    cfg = load_sim_config(args_cli.config)
    env_cfg = make_env_cfg(cfg)
    if args_cli.screenshots:
        _add_showcase(env_cfg)
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(cfg["task"]["id"], cfg=env_cfg)
        env.reset()
        (smoke if args_cli.mode == "smoke" else rollout)(env, cfg)
        env.close()


if __name__ == "__main__":
    main()
