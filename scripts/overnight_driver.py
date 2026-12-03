"""Run the visual-policy experiments one job after another, unattended (Franka Phase 2, stages 4-5).

    python scripts/overnight_driver.py --tiers 1 --seeds 0            # what to run, in priority order
    python scripts/overnight_driver.py --tiers 1 2 --seeds 0 1 2 --deadline 07:00

Uses only the jobs of configs/experiments.yaml; it changes no setting. A job is skipped when its output exists
(best checkpoint for training, result json for a rollout), so the driver can be restarted. Jobs run strictly one
at a time (one GPU, 8 GB): `train` in the .venv, rollouts in the Isaac Lab environment. Every job writes its own log
to outputs/logs/overnight/. `touch outputs/logs/overnight/STOP` makes it stop before the next job.

Tiers (a tier is a list of base runs of the experiment config):
  1  the headline comparison: priv_state, vis_table, vis_both, vis_wrist
  2  action representation and chunk length: vis_both_abs, vis_both_c1, vis_both_c10, vis_both_c50
  3  augmentation: vis_both_light, vis_both_cam, vis_both_clutter, vis_both_aug
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from policy.experiments import condition_tag, load_experiments, rollout_jobs, training_jobs  # noqa: E402
from scripts.run_experiments import rollout_command  # noqa: E402

TIERS = {
    1: ["vis_both", "priv_state", "vis_table", "vis_wrist"],
    2: ["vis_both_abs", "vis_both_c1", "vis_both_c10", "vis_both_c50"],
    3: ["vis_both_light", "vis_both_cam", "vis_both_clutter", "vis_both_aug"],
}
LOGS = REPO / "outputs" / "logs" / "overnight"
CKPT = REPO / "outputs" / "checkpoints"
RESULTS = REPO / "outputs" / "metrics" / "experiments"
ISAAC_PY = "env_isaaclab/bin/python"


def is_core(job: dict) -> bool:
    return (job.get("ablate", "none") == "none" and job["execution"] == "replan" and job.get("light_intensity") is None
            and job.get("table_cam_shift") is None)


def log(msg: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}"
    print(line, flush=True)
    with open(LOGS / "driver.log", "a") as f:
        f.write(line + "\n")


class GpuSampler(threading.Thread):
    """Peak whole-GPU memory (nvidia-smi, MiB) while a job runs. Includes the desktop's own ~15 MiB."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self._stop_evt = 0, threading.Event()

    def run(self):
        while not self._stop_evt.is_set():
            try:
                out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True, timeout=10)
                self.peak = max(self.peak, int(out.strip().splitlines()[0]))
            except Exception:  # noqa: BLE001 - sampling must never break a job
                pass
            self._stop_evt.wait(2.0)

    def stop(self) -> int:
        self._stop_evt.set()
        self.join(timeout=5)
        return self.peak


def run(cmd: list[str], logfile: Path, env: dict, job: str) -> int:
    sampler = GpuSampler()
    sampler.start()
    t0 = time.time()
    with open(logfile, "w") as f:
        f.write("$ " + " ".join(cmd) + "\n")
        f.flush()
        rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT, env=env)
    rec = {"job": job, "rc": rc, "wall_s": round(time.time() - t0, 1), "peak_gpu_mib": sampler.stop(), "log": str(logfile.relative_to(REPO))}
    with open(LOGS / "resources.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rc


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tiers", nargs="+", type=int, default=[1])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--deadline", default=None, help="HH:MM (local); no new job starts after it")
    p.add_argument("--conditions", choices=["core", "all"], default="core", help="core: heldout_interp + heldout_far, replan, no ablation or scene change")
    p.add_argument("--no-video", action="store_true")
    p.add_argument("--keep-going", action="store_true", help="continue after a failed job (default: stop so the failure can be investigated)")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    cfg = load_experiments()

    deadline = None
    if a.deadline:
        h, m = map(int, a.deadline.split(":"))
        now = dt.datetime.now()
        deadline = now.replace(hour=h, minute=m, second=0, microsecond=0)
        if deadline <= now:
            deadline += dt.timedelta(days=1)

    train_env = os.environ | {"PYTHONPATH": "", "HF_DATASETS_CACHE": str(REPO / ".cache/huggingface/datasets")}
    tjobs = {j["run"]: j for j in training_jobs(cfg)}
    rjobs = rollout_jobs(cfg)

    # priority order: tier, then seed, then base run (so seed 0 of every base run exists before seed 1 starts)
    plan = []
    for tier in a.tiers:
        for seed in a.seeds:
            for base in TIERS[tier]:
                plan.append(f"{base}_s{seed}")

    log(f"plan: {len(plan)} runs, deadline {deadline}")
    stats = {"trained": 0, "rollouts": 0, "failed": 0, "skipped": 0}
    for run_name in plan:
        job = tjobs[run_name]
        steps_needed = []
        if not (CKPT / f"act_{run_name}" / "last").exists():
            steps_needed.append(("train", run_name))
        for rj in [r for r in rjobs if r["run"] == run_name and (a.conditions == "all" or is_core(r))]:
            if not (RESULTS / f"{run_name}__{condition_tag(rj)}.json").exists():
                steps_needed.append(("rollout", rj))
        if not steps_needed:
            stats["skipped"] += 1
            continue
        for kind, item in steps_needed:
            if (LOGS / "STOP").exists():
                log("STOP file found, exiting")
                return
            if deadline and dt.datetime.now() > deadline:
                log("deadline reached, no new jobs")
                return
            t0 = time.time()
            if kind == "train":
                cmd = [str(REPO / ".venv/bin/python"), "policy/train.py", "--experiment", job["base_run"], "--seed", str(job["seed"])]
                tag, env = f"train_{run_name}", train_env
            else:
                cmd = shlex.split(rollout_command(item, cfg, ISAAC_PY)) + ([] if a.no_video else ["--record-videos"])
                tag, env = f"rollout_{run_name}__{condition_tag(item)}", os.environ.copy()
            if a.dry_run:
                log(f"DRY {tag}: {' '.join(cmd)}")
                continue
            log(f"start {tag}")
            rc = run(cmd, LOGS / f"{tag}.log", env, tag)
            dur = time.time() - t0
            if rc != 0:
                stats["failed"] += 1
                log(f"FAILED {tag} rc={rc} after {dur:.0f}s (see {LOGS / (tag + '.log')})")
                if not a.keep_going:
                    log("stopping so the failure can be investigated (use --keep-going to continue)")
                    return
                if kind == "train":
                    break  # no checkpoint -> its rollouts would fail too
            else:
                stats["trained" if kind == "train" else "rollouts"] += 1
                log(f"done  {tag} in {dur:.0f}s")
    log(f"finished: {stats}")


if __name__ == "__main__":
    main()
