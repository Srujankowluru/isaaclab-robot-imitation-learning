"""Collect scripted Franka cube-lift demonstrations in Isaac Lab (requires Isaac Sim 6.2 + Isaac Lab 3.0).

A task-space state machine (REST -> ABOVE -> APPROACH -> GRASP -> LIFT, adapted from Isaac Lab's
`scripts/environments/state_machine/lift_cube_sm.py`) drives the IK-Abs action interface. Every
control step records the action, joint positions/velocities, end-effector pose, cube/target
positions and the fixed-camera RGB frame. Episodes end on success (cube held >= N cm above its
spawn height for K steps), timeout or the task's own terminations.

Output: Isaac Lab-style HDF5 (see dataset/demo_io.py), source=isaaclab_scripted.
For human teleoperation use Isaac Lab's own `scripts/tools/record_demos.py`; its HDF5 output is
converted by the same `dataset/process_dataset.py`.

Usage (inside the Isaac Lab environment):
    python simulation/collect_demonstrations.py --num_episodes 50
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

from simulation.environment_config import load_sim_config, make_env_cfg, read_step_observation  # noqa: E402

parser = argparse.ArgumentParser(description="Collect scripted lift demonstrations.")
parser.add_argument("--config", default="configs/simulation.yaml")
parser.add_argument("--num_episodes", type=int, default=None)
parser.add_argument("--output", default=None)
add_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from dataset.demo_io import DemoWriter, Episode  # noqa: E402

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


def collect(cfg: dict, num_episodes: int, output: str) -> None:
    col = cfg["collection"]
    env_cfg = make_env_cfg(cfg)
    with launch_simulation(env_cfg, args_cli):
        env = gym.make(cfg["task"]["id"], cfg=env_cfg)
        dt = env.unwrapped.step_dt
        policy = ScriptedLiftPolicy(dt, float(col["position_threshold"]))
        device = env.unwrapped.device
        writer = DemoWriter(
            output,
            source="isaaclab_scripted",
            task=cfg["task"]["id"],
            fps=round(1.0 / dt),
            env_args={"sim_config": cfg, "camera": cfg["camera"]["name"]},
        )
        saved = attempts = 0
        while saved < num_episodes and attempts < int(col["max_attempts"]) and env.unwrapped.sim.is_running():
            attempts += 1
            env.reset()
            policy.reset()
            rows, actions = {}, []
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
    collect(
        cfg,
        args_cli.num_episodes or int(cfg["collection"]["num_episodes"]),
        args_cli.output or cfg["collection"]["output_hdf5"],
    )
