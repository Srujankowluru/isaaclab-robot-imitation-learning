"""Collect scripted Franka cube-lift demonstrations in Isaac Lab (requires Isaac Sim 6.2 + Isaac Lab 3.0).

A task-space state machine (REST -> ABOVE -> APPROACH -> GRASP -> LIFT, adapted from Isaac Lab's
`scripts/environments/state_machine/lift_cube_sm.py`) drives the IK-Abs action interface. Every
control step records the action, joint positions/velocities, end-effector pose, cube/target
positions and the fixed-camera RGB frame. Episodes end on success (cube held >= N cm above its
spawn height for K steps), timeout or the task's own terminations.

Output: Isaac Lab-style HDF5 (see dataset/demo_io.py), source=isaaclab_scripted.
For human teleoperation use Isaac Lab's own `scripts/tools/record_demos.py`; its HDF5 output is
converted by the same `dataset/process_dataset.py`.

The demonstrator reads the cube position from the simulator (it is a scripted teacher, not a policy
that must see). What a LEARNED policy may use is decided later, per dataset profile.

Usage (inside the Isaac Lab environment):
    python simulation/collect_demonstrations.py --num_episodes 50
    # data for the visual-policy experiments: two cameras, cube spawned in the training region
    python simulation/collect_demonstrations.py --num_episodes 100 --wrist-camera --spawn train \
        --output data/raw/sim_lift_visual_demos.hdf5
    # teacher that already performs the visual profiles' vertical lift (no relabelling needed; see docs/phase2_stage_reports.md)
    python simulation/collect_demonstrations.py --num_episodes 5 --wrist-camera --spawn train --teacher vertical_lift \
        --output data/raw/smoke_vertical_lift/sim_lift_vertical_5ep.hdf5
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

from simulation.environment_config import camera_names, load_sim_config, make_env_cfg, read_step_observation  # noqa: E402

parser = argparse.ArgumentParser(description="Collect scripted lift demonstrations.")
parser.add_argument("--config", default="configs/simulation.yaml")
parser.add_argument("--num_episodes", type=int, default=None)
parser.add_argument("--output", default=None)
parser.add_argument("--spawn", default=None, help="cube spawn region from configs/simulation.yaml (spawn:)")
parser.add_argument("--wrist-camera", action="store_true", help="also record the hand camera")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument(
    "--teacher",
    choices=["target_lift", "vertical_lift"],
    default="target_lift",
    help="target_lift: lift towards the task's random goal (original teacher). vertical_lift: close, then rise straight up to "
    "lift_z, i.e. the visual profiles' label (dataset/lift_rule.py); its recorded actions need no relabelling",
)
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dataset.demo_io import DemoWriter, Episode  # noqa: E402
from dataset.lift_rule import RULE_VERSION, apply_vertical_lift_rule, rule_params  # noqa: E402

GRIPPER_OPEN, GRIPPER_CLOSE = 1.0, -1.0
DOWN_QUAT_XYZW = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
# No dwell before descending or closing. During those waits the scene does not change, so a reactive
# policy sees one observation labelled with two different commands and learns to stay put. The grasp
# keeps a short pause so the fingers can physically close; finger joint position makes that phase
# observable. Every command uses the same gripper-down orientation.
STATES = [("above", 0.0), ("approach", 0.0), ("grasp", 0.3), ("lift", 1.0)]


class ScriptedLiftPolicy:
    def __init__(self, dt: float, position_threshold: float):
        self.dt, self.thr = dt, position_threshold
        self.reset()

    def reset(self):
        self.state, self.wait = 0, 0.0

    def __call__(self, obs: dict) -> np.ndarray:
        name, wait_needed = STATES[self.state]
        ee, cube, target = obs["eef_pos"], obs["object_pos"], obs["target_pos"]
        quat, grip = DOWN_QUAT_XYZW, GRIPPER_OPEN
        above = cube + np.array([0, 0, 0.1], np.float32)
        if name == "above":
            pos, reached = above, np.linalg.norm(ee - above) < self.thr
        elif name == "approach":
            pos, reached = cube, np.linalg.norm(ee - cube) < self.thr
        elif name == "grasp":
            pos, grip, reached = cube, GRIPPER_CLOSE, True
        else:
            pos, grip, reached = target, GRIPPER_CLOSE, False
        if reached:
            self.wait += self.dt
            if self.wait >= wait_needed and self.state < len(STATES) - 1:
                self.state, self.wait = self.state + 1, 0.0
        return np.concatenate([pos, quat, [grip]]).astype(np.float32)


class VerticalLiftPolicy:
    """Teacher whose every command is the visual profiles' label (dataset/lift_rule.py), so nothing needs relabelling.

    Above the cube, then the cube position with the gripper open; the shared rule then closes the gripper when the hand is
    within `lift_rule.close_distance` (1 cm) of the cube and, once the fingers are gripping a cube-width opening, commands
    "stay at the current xy, rise to lift_z" (a TCP height in the environment frame). Fingers that closed on nothing reopen.
    The command is a function of the hand pose, the finger opening and the cube position; it does not depend on any
    random lift target. Select with `--teacher vertical_lift`; the default teacher is unchanged.
    """

    def __init__(self, position_threshold: float, lift_z: float, rule: dict):
        self.thr, self.lift_z, self.rule = position_threshold, float(lift_z), rule
        self.reset()

    def reset(self):
        self.approaching = False

    def __call__(self, obs: dict) -> np.ndarray:
        ee, cube = obs["eef_pos"], obs["object_pos"]
        above = cube + np.array([0, 0, 0.1], np.float32)
        if not self.approaching and np.linalg.norm(ee - above) < self.thr:
            self.approaching = True
        pos = cube if self.approaching else above
        base = np.concatenate([pos, DOWN_QUAT_XYZW, [GRIPPER_OPEN]]).astype(np.float32)[None]
        fingers = np.asarray(obs["finger_pos"], np.float32)[None]
        return apply_vertical_lift_rule(base, ee[None], cube[None], fingers, self.lift_z, **self.rule)[0]


def collect(cfg: dict, num_episodes: int, output: str, spawn: str | None = None, teacher: str = "target_lift") -> None:
    col = cfg["collection"]
    env_cfg = make_env_cfg(cfg, spawn=spawn)
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(cfg["task"]["id"], cfg=env_cfg)
        dt = env.unwrapped.step_dt
        if teacher == "vertical_lift":
            policy = VerticalLiftPolicy(float(col["position_threshold"]), float(cfg["lift_z"]), rule_params(cfg.get("lift_rule")))
        else:
            policy = ScriptedLiftPolicy(dt, float(col["position_threshold"]))
        device = env.unwrapped.device
        writer = DemoWriter(
            output,
            source="isaaclab_scripted",
            task=cfg["task"]["id"],
            fps=round(1.0 / dt),
            env_args={
                "sim_config": cfg,
                "camera": cfg["camera"]["name"],
                "cameras": camera_names(cfg),
                "spawn": spawn,
                "teacher": teacher,
                "vertical_lift_rule": {"version": RULE_VERSION, "lift_z": float(cfg["lift_z"]), **rule_params(cfg.get("lift_rule"))} if teacher == "vertical_lift" else None,
                "num_rerenders_on_reset": int(env_cfg.num_rerenders_on_reset),
            },
        )
        saved = attempts = 0
        while saved < num_episodes and attempts < int(col["max_attempts"]) and env.unwrapped.sim.is_running():
            attempts += 1
            env.reset()
            policy.reset()
            if attempts == 1:
                try:
                    scene = env.unwrapped.scene
                    arr = lambda x: (x.torch if hasattr(x, "torch") else x)[0].detach().cpu().numpy().round(6).tolist()  # noqa: E731
                    frame_info = {
                        "env_origin_w": arr(scene.env_origins),
                        "robot_root_pos_w": arr(scene["robot"].data.root_pos_w),
                        "robot_root_quat_w": arr(scene["robot"].data.root_quat_w),
                    }
                except Exception as e:  # documentation only; never let it stop a collection
                    frame_info = {"error": repr(e)}
                frame_info["note"] = "eef_pos / object_pos / actions are in the env frame (world position minus env origin); lift_z is a TCP height in that frame"
                writer.set_attr("frame_info", frame_info)
            rows: dict[str, list] = {}
            actions: list = []
            obs = read_step_observation(env, cfg)
            z0, held, termination = float(obs["object_pos"][2]), 0, "time_out"
            while True:
                act = policy(obs)
                for k, v in obs.items():
                    rows.setdefault(k, []).append(v)
                actions.append(act)
                # no_grad, not inference_mode: inference tensors break the env reset inplace updates
                with torch.no_grad():
                    _, _, terminated, truncated, _ = env.step(torch.as_tensor(act, device=device).unsqueeze(0))
                if bool(terminated[0]) or bool(truncated[0]):
                    termination = "time_out" if bool(truncated[0]) else "task_termination"
                    break
                obs = read_step_observation(env, cfg)
                held = held + 1 if obs["object_pos"][2] - z0 >= float(col["success_lift_height"]) else 0
                if held >= int(col["success_hold_steps"]):
                    termination = "success"
                    break
            ep = Episode(
                actions=np.stack(actions),
                obs={k: np.stack(v) for k, v in rows.items()},
                success=termination == "success",
                termination=termination,
                attrs={"attempt": attempts},
            )
            print(f"[collect] attempt {attempts}: {len(ep)} steps, {termination}")
            if ep.success or col.get("save_failed", False):
                writer.add_episode(ep)
                saved += ep.success
        writer.close()
        print(f"[collect] saved {writer.num_episodes} episodes ({saved} successful) from {attempts} attempts -> {output}")
        env.close()


if __name__ == "__main__":
    cfg = load_sim_config(args_cli.config)
    if args_cli.wrist_camera:
        cfg["wrist_camera"]["enabled"] = True
    if args_cli.seed is not None:
        cfg["collection"]["seed"] = args_cli.seed
    collect(
        cfg,
        args_cli.num_episodes or int(cfg["collection"]["num_episodes"]),
        args_cli.output or cfg["collection"]["output_hdf5"],
        spawn=args_cli.spawn,
        teacher=args_cli.teacher,
    )
