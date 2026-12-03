"""Drive the visual-policy experiments of configs/experiments.yaml.

    python scripts/run_experiments.py plan                       # what would run, and what is already done
    python scripts/run_experiments.py data                       # HDF5 -> LeRobot for the lift_* profiles
    python scripts/run_experiments.py train [--only vis_both] [--seeds 0 1] [--fast]
    python scripts/run_experiments.py rollouts [--only vis_both] # prints the simulator commands
    python scripts/run_experiments.py summarize

`train` and `data` run here. `rollouts` only PRINTS the commands: they need Isaac Sim, which is a separate
Python environment (INSTALLATION.md). Nothing is invented: `summarize` reports NOT RUN for anything
without a rollout file.
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.process_dataset import convert, get_profile, load_train_config  # noqa: E402
from policy.experiments import condition_tag, load_experiments, rollout_jobs, training_jobs, validate  # noqa: E402

CKPT = REPO_ROOT / "outputs" / "checkpoints"
METRICS = REPO_ROOT / "outputs" / "metrics" / "experiments"


def _selected(jobs: list[dict], only: list[str] | None, seeds: list[int] | None) -> list[dict]:
    return [j for j in jobs if (not only or j["base_run"] in only) and (seeds is None or j["seed"] in seeds)]


def rollout_command(job: dict, cfg: dict, python: str = "python") -> str:
    ckpt = CKPT / f"act_{job['run']}" / "best"
    cmd = [python, "simulation/launch_simulation.py", "--mode", "rollout", "--checkpoint", str(ckpt.relative_to(REPO_ROOT)),
           "--episodes", str(cfg["defaults"]["rollout_episodes"]), "--seed", str(cfg["defaults"]["env_seed"] + job["seed"]),
           "--spawn", job.get("spawn", "stock"), "--execution", job["execution"], "--wrist-camera"]
    if job.get("ablate", "none") != "none":
        cmd += ["--ablate", job["ablate"]]
    if job.get("light_intensity") is not None:
        cmd += ["--light-intensity", f"{job['light_intensity']:g}"]
    if job.get("table_cam_shift") is not None:
        cmd += ["--table-cam-shift", *[f"{v:g}" for v in job["table_cam_shift"]]]
    return " ".join(shlex.quote(c) for c in cmd)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("action", choices=["plan", "data", "train", "rollouts", "summarize"])
    p.add_argument("--config", default=None)
    p.add_argument("--only", nargs="*", default=None, help="base run names")
    p.add_argument("--seeds", nargs="*", type=int, default=None)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--python", default="python", help="interpreter for the printed simulator commands (Isaac Lab env)")
    a = p.parse_args()

    cfg = load_experiments(a.config) if a.config else load_experiments()
    problems = validate(cfg)
    if problems:
        raise SystemExit("invalid experiment config:\n" + "\n".join(problems))
    tcfg = load_train_config()
    tj = _selected(training_jobs(cfg), a.only, a.seeds)

    if a.action == "plan":
        for j in tj:
            done = (CKPT / f"act_{j['run']}" / "best").exists()
            print(f"train   {j['run']:<22} {'done' if done else 'todo'}  profile={j['profile']} repr={j['action_repr']} chunk={j['policy']['chunk_size']}")
        for j in _selected(rollout_jobs(cfg), a.only, a.seeds):
            done = (METRICS / f"{j['run']}__{condition_tag(j)}.json").exists()
            print(f"rollout {j['run']:<22} {'done' if done else 'todo'}  {condition_tag(j)}")
    elif a.action == "data":
        for name in sorted({j["profile"] for j in tj}):
            prof = get_profile(tcfg, name)
            if not Path(prof["raw_hdf5"]).exists():
                print(f"[data] {name}: raw file {prof['raw_hdf5']} missing; collect it first (see docs/visual_policy_experiments.md)")
                continue
            if Path(prof["root"]).exists() and not a.overwrite:
                print(f"[data] {name}: exists (use --overwrite)")
                continue
            convert(prof, tcfg["split"], overwrite=a.overwrite)
    elif a.action == "train":
        from policy.train import train

        for j in tj:
            exp = {k: j[k] for k in ("action_repr", "augment", "policy")} | {"name": j["run"], "seed": j["seed"]}
            train(tcfg, j["profile"], j["steps"], fast=a.fast, experiment=exp)
    elif a.action == "rollouts":
        for j in _selected(rollout_jobs(cfg), a.only, a.seeds):
            print(rollout_command(j, cfg, a.python))
    else:
        from policy.summarize_experiments import main as summarize_main

        sys.argv = [sys.argv[0]]
        summarize_main()


if __name__ == "__main__":
    main()
