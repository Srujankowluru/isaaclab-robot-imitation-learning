"""Launch the Franka lift environment in Isaac Sim: smoke test or closed-loop ACT rollout.

Requires Isaac Sim 6.2 + Isaac Lab 3.0 (see INSTALLATION.md). Examples:

    # Build the env, hold the initial pose for 100 steps, save one camera frame and the obs shapes
    python simulation/launch_simulation.py --mode smoke

    # Closed-loop evaluation of an ACT checkpoint trained on profile `sim_lift_scripted`
    python simulation/launch_simulation.py --mode rollout \
        --checkpoint outputs/checkpoints/act_sim_lift_scripted/best --episodes 20

Rollout writes outputs/metrics/rollout_results_<profile>.json (success = cube held >= 10 cm above
its spawn height for 10 consecutive steps, same criterion as demonstration collection).

Experiment checkpoints (trained with `scripts/run_experiments.py`) additionally accept:
    --spawn heldout_far          where the cube starts (configs/simulation.yaml `spawn:`)
    --execution ensemble         replan | open_loop | ensemble (policy/execution.py)
    --ablate black               none | black | other_scene: replace the camera images
    --light-intensity 1500       build-time lighting change (stock 3000)
    --table-cam-shift 0 0.05 0   build-time table-camera translation [m]
    --seed 1000                  seed for the cube positions (use one not used for collection)
and write outputs/metrics/experiments/<run>__<spawn>__<ablation>__<execution>[__<variation>].json with
failure categories and a Wilson interval. The rollout loop reads the cube position only to SCORE the
episode; a policy is handed just the observation keys it was trained on.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

from policy.rollout_analysis import EpisodeTrace, ablate_image, classify_failure, summarize, swap_camera_frames  # noqa: E402
from simulation.environment_config import (  # noqa: E402
    camera_names,
    load_sim_config,
    make_env_cfg,
    observation_dims,
    read_step_observation,
)

parser = argparse.ArgumentParser(description="Isaac Lab Franka lift: smoke test / ACT rollout.")
parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "simulation.yaml"))
parser.add_argument("--mode", choices=["smoke", "rollout"], default="smoke")
parser.add_argument("--steps", type=int, default=100, help="smoke-test steps")
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--episodes", type=int, default=None)
parser.add_argument("--screenshots", action="store_true", help="save a third-person frame sequence of episode 0")
parser.add_argument("--spawn", default=None)
parser.add_argument("--execution", choices=["replan", "open_loop", "ensemble"], default="replan")
parser.add_argument("--execute-every", type=int, default=None)
parser.add_argument("--ablate", choices=["none", "black", "other_scene", "swap_cameras"], default="none")
parser.add_argument("--light-intensity", type=float, default=None)
parser.add_argument("--table-cam-shift", type=float, nargs=3, default=None)
parser.add_argument("--wrist-camera", action="store_true")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--record-videos", action="store_true", help="write a side-by-side camera video of the first episode of every outcome category (optional; does not change the rollout)")
parser.add_argument("--record-episodes", type=int, nargs="*", default=None, help="also write videos of these episode numbers")
parser.add_argument("--save-traces", action="store_true", help="also save per-step hand/cube/finger/command traces of every episode to <result>.traces.npz (optional; read-only, does not change the rollout)")
parser.add_argument("--video-dir", default=None, help="default: outputs/videos/<run>__<condition>")
parser.add_argument("--out-suffix", default="", help="appended to the result file name (e.g. _recordtest), so a test never overwrites a result")
parser.add_argument("--overwrite", action="store_true", help="allow replacing an existing result file (refused by default)")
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
    report: dict = {"action_space": str(env.action_space), "obs_shapes": {k: list(v.shape) for k, v in obs.items()}}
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


def _variation_tag() -> str:
    parts = []
    if args_cli.light_intensity is not None:
        parts.append(f"light{args_cli.light_intensity:g}")
    if args_cli.table_cam_shift is not None:
        parts.append("camshift" + "_".join(f"{v:g}" for v in args_cli.table_cam_shift))
    return "-".join(parts)


def _result_path(profile: str, experiment: str | None) -> Path:
    if experiment:
        var = _variation_tag()
        name = f"experiments/{experiment}__{args_cli.spawn or 'stock'}__{args_cli.ablate}__{args_cli.execution}" + (f"__{var}" if var else "")
    else:
        name = f"rollout_screenshots_{profile}" if args_cli.screenshots else f"rollout_results_{profile}"
    return REPO_ROOT / "outputs" / "metrics" / f"{name}{args_cli.out_suffix}.json"


def rollout(env, cfg: dict) -> None:
    from policy.inference import ACTInference

    if not args_cli.checkpoint:
        raise SystemExit("--checkpoint is required for --mode rollout")
    policy = ACTInference(args_cli.checkpoint, execution=args_cli.execution, execute_every=args_cli.execute_every)
    missing = [k for k in policy.image_keys if k not in camera_names(cfg)]
    if missing:
        raise SystemExit(f"checkpoint needs cameras {missing}; add --wrist-camera (active cameras: {camera_names(cfg)})")
    n = args_cli.episodes or int(cfg["rollout"]["num_episodes"])
    out_path = _result_path(policy.meta.get("profile", "unknown"), policy.meta.get("experiment"))
    if out_path.exists() and not args_cli.overwrite:
        raise SystemExit(f"{out_path} exists; refusing to overwrite a result (use --out-suffix for a new name or --overwrite)")
    recorder = None
    if args_cli.record_videos or args_cli.record_episodes:
        from simulation.rollout_video import EpisodeRecorder

        # a policy without images (the privileged reference) is still filmed from the scene's cameras
        recorder = EpisodeRecorder(list(policy.image_keys) or camera_names(cfg))
        video_dir = Path(args_cli.video_dir) if args_cli.video_dir else REPO_ROOT / "outputs" / "videos" / out_path.stem
        recorded_categories: set[str] = set()
        videos = []
    traces = {} if args_cli.save_traces else None
    rollout_t0 = time.time()
    col = cfg["collection"]
    lift_target = float(col["success_lift_height"])
    results = []
    other_frames = None
    if args_cli.ablate == "other_scene":
        env.reset()  # a scene the policy will not be run on; its first frames are shown instead
        other_frames = {k: v for k, v in read_step_observation(env, cfg).items() if k in policy.image_keys}
    for i in range(n):
        env.reset()
        policy.reset()
        obs = read_step_observation(env, cfg)
        first_frames = {k: obs[k] for k in policy.image_keys}
        z0, held, outcome, steps = float(obs["object_pos"][2]), 0, "time_out", 0
        closest = float(np.linalg.norm(obs["eef_pos"] - obs["object_pos"]))
        min_grip, max_lift, closed_near, close_cmd_steps = 1.0, 0.0, False, 0
        if recorder is not None:
            recorder.reset()
        trace_rows = []
        while True:
            seen = dict(obs)
            if args_cli.ablate == "swap_cameras":
                seen = swap_camera_frames(seen, list(policy.image_keys))
            else:
                for cam in policy.image_keys:
                    seen[cam] = ablate_image(obs[cam], args_cli.ablate, None if other_frames is None else other_frames[cam])
            act = policy.act(seen)
            min_grip = min(min_grip, float(act[-1]))
            close_cmd_steps += int(float(act[-1]) < 0)
            if traces is not None:  # what the policy was acting on and what it commanded (cube position is for analysis only)
                trace_rows.append(np.concatenate([obs["eef_pos"], obs["finger_pos"], obs["object_pos"], act]).astype(np.float32))
            if recorder is not None:
                recorder.add(seen if policy.image_keys else obs, steps, float(act[-1]), float(np.linalg.norm(obs["eef_pos"] - obs["object_pos"])))
            closed_near = closed_near or (float(act[-1]) < 0 and float(np.linalg.norm(obs["eef_pos"] - obs["object_pos"])) < 0.04)
            with torch.no_grad():
                _, _, term, trunc, _ = env.step(torch.as_tensor(act, device=env.unwrapped.device).unsqueeze(0))
            steps += 1
            if bool(term[0]) or bool(trunc[0]):
                outcome = "time_out" if bool(trunc[0]) else "task_termination"
                break
            obs = read_step_observation(env, cfg)
            closest = min(closest, float(np.linalg.norm(obs["eef_pos"] - obs["object_pos"])))
            max_lift = max(max_lift, float(obs["object_pos"][2] - z0))
            held = held + 1 if obs["object_pos"][2] - z0 >= lift_target else 0
            if args_cli.screenshots and i == 0 and steps % 15 == 0:
                _save_showcase(env, REPO_ROOT / "screenshots" / f"franka_lift_{steps:04d}.png")
            if held >= int(col["success_hold_steps"]):
                outcome = "success"
                if args_cli.screenshots and i == 0:
                    _save_showcase(env, REPO_ROOT / "screenshots" / "franka_lift_success.png")
                break
        final_lift = float(obs["object_pos"][2] - z0)
        category = classify_failure(EpisodeTrace(outcome == "success", closest, closed_near, max_lift, final_lift, lift_target))
        other_frames = first_frames if args_cli.ablate == "other_scene" else None
        results.append(
            {
                "episode": i,
                "outcome": outcome,
                "category": category,
                "steps": steps,
                "max_lift_m": max_lift,
                "final_lift_m": final_lift,
                "closest_eef_to_cube_m": closest,
                "closed_near_cube": closed_near,
                "min_gripper_cmd": min_grip,
                "close_cmd_steps": close_cmd_steps,
                "close_cmd_fraction": close_cmd_steps / max(steps, 1),
            }
        )
        if traces is not None:
            traces[f"ep{i:02d}"] = np.stack(trace_rows)
        if recorder is not None:
            from simulation.rollout_video import should_record

            explicit = set(args_cli.record_episodes or [])
            if should_record(i, category, recorded_categories, explicit, bool(args_cli.record_videos)):
                vpath = video_dir / f"episode{i:02d}_{category}.mp4"
                recorder.write(vpath, f"{out_path.stem}  ep{i}  {category}")
                videos.append({"episode": i, "category": category, "path": str(vpath.relative_to(REPO_ROOT))})
            recorded_categories.add(category)
        print(f"[rollout] episode {i}: {outcome} ({category}) after {steps} steps, closest {closest:.3f} m, lift {max_lift:+.3f} m")
    profile = policy.meta.get("profile", "unknown")
    experiment = policy.meta.get("experiment")
    summary = {
        "profile": profile,
        "experiment": experiment,
        "checkpoint": args_cli.checkpoint,
        "task": cfg["task"]["id"],
        "num_episodes": n,
        "success_rate": sum(r["outcome"] == "success" for r in results) / n,
        "success_criterion": f"cube >= {col['success_lift_height']} m above spawn for {col['success_hold_steps']} steps",
        "observation_mode": policy.meta.get("observation_mode") or policy.meta["provenance"].get("observation_mode"),
        "privileged_inputs": policy.meta.get("privileged_inputs", policy.meta["provenance"].get("privileged_inputs", [])),
        "action_repr": policy.action_repr,
        "train_seed": policy.meta.get("seed"),
        "rollout": {
            "spawn": args_cli.spawn or "stock",
            "execution": args_cli.execution,
            "execute_every": args_cli.execute_every,
            "ablate": args_cli.ablate,
            "light_intensity": args_cli.light_intensity,
            "table_cam_shift": args_cli.table_cam_shift,
            "env_seed": cfg["collection"]["seed"],
            "cameras": camera_names(cfg),
        },
        "summary": summarize([r["category"] for r in results]),
        "rollout_wall_time_s": round(time.time() - rollout_t0, 1),
        "videos": videos if recorder is not None else [],
        "episodes": results,
    }
    out = out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    if traces is not None:
        trace_path = out.with_suffix(".traces.npz")
        np.savez_compressed(trace_path, **traces)
        summary["traces"] = {"file": str(trace_path.relative_to(REPO_ROOT)), "columns": "eef_pos(3) finger_pos(2) object_pos(3) action(8)", "rows": "one per control step; row t is the observation the policy acted on and the command it issued"}
    out.write_text(json.dumps(summary, indent=2))
    lo, hi = summary["summary"]["wilson95"]
    print(f"[rollout] success {summary['summary']['successes']}/{n} ({summary['success_rate']:.0%}, 95% Wilson {lo:.0%}-{hi:.0%}) -> {out}")


def main():
    cfg = load_sim_config(args_cli.config)
    if args_cli.wrist_camera:
        cfg["wrist_camera"]["enabled"] = True
    if args_cli.seed is not None:
        cfg["collection"]["seed"] = args_cli.seed
    env_cfg = make_env_cfg(
        cfg,
        spawn=args_cli.spawn,
        light_intensity=args_cli.light_intensity,
        table_cam_shift=tuple(args_cli.table_cam_shift) if args_cli.table_cam_shift else None,
    )
    if args_cli.screenshots:
        _add_showcase(env_cfg)
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(cfg["task"]["id"], cfg=env_cfg)
        env.reset()
        (smoke if args_cli.mode == "smoke" else rollout)(env, cfg)
        env.close()


if __name__ == "__main__":
    main()
