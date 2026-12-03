"""Closed-loop trace reruns and image ablations (Franka investigation, tasks 1-2). Sequential, skips finished jobs.

    python scripts/run_trace_and_ablation.py traces                 # normal images, held-out interp, all 12 checkpoints, per-step traces
    python scripts/run_trace_and_ablation.py ablations              # vis_both seeds 0 and 1: black / other_scene / swap_cameras

`traces` writes `<run>__heldout_interp__none__replan_traces.json` (+ .traces.npz) next to, never over, the headline files; the
outcomes must equal the headline ones (rollouts are deterministic given the seed), which `check` verifies. `ablations` writes the
ordinary experiment file names (`..__black__replan.json` etc.), evaluation condition identical to the baseline (spawn
heldout_interp, replan, env seed 1000 + train seed). Each job's log, wall time and peak GPU memory go to
outputs/logs/overnight/resources.jsonl. Stops at the first failure.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from policy.experiments import load_experiments  # noqa: E402
from scripts.overnight_driver import GpuSampler  # noqa: E402

EXP = REPO / "outputs" / "metrics" / "experiments"
LOGS = REPO / "outputs" / "logs" / "overnight"
SEED0 = int(load_experiments()["defaults"]["env_seed"])
COMMON = ["env_isaaclab/bin/python", "simulation/launch_simulation.py", "--mode", "rollout", "--episodes", "20", "--spawn", "heldout_interp",
          "--execution", "replan", "--wrist-camera"]


def jobs(kind: str) -> list[dict]:
    out = []
    if kind == "traces":
        for base in ["vis_both", "priv_state", "vis_table", "vis_wrist"]:
            for s in (0, 1, 2):
                run = f"{base}_s{s}"
                out.append({"name": f"{run}__heldout_interp__none__replan_traces", "run": run, "seed": s, "ablate": "none",
                            "result": EXP / f"{run}__heldout_interp__none__replan_traces.json",
                            "extra": ["--save-traces", "--out-suffix", "_traces"]})
    else:
        for ablate in ("black", "other_scene", "swap_cameras"):
            for s in (0, 1):
                run = f"vis_both_s{s}"
                out.append({"name": f"{run}__heldout_interp__{ablate}__replan", "run": run, "seed": s, "ablate": ablate,
                            "result": EXP / f"{run}__heldout_interp__{ablate}__replan.json",
                            "extra": ["--ablate", ablate, "--save-traces", "--record-videos"]})
    return out


def check_traces() -> int:
    """Outcome, category and flags must be identical; step counts within 3 and distances/lifts within 5 mm (a rerun under contention differed by up to 4.5 mm in the lift height, and 3 mm in the closest distance; an idle rerun was bit-identical; outcomes and categories were identical, successes took 1-2 steps more or fewer)."""
    bad = 0
    exact = ["outcome", "category", "closed_near_cube", "min_gripper_cmd"]
    approx = ["max_lift_m", "final_lift_m", "closest_eef_to_cube_m"]
    for j in jobs("traces"):
        base = EXP / f"{j['run']}__heldout_interp__none__replan.json"
        if not (j["result"].exists() and base.exists()):
            print(f"missing: {j['name']}")
            continue
        a, b = json.loads(base.read_text())["episodes"], json.loads(j["result"].read_text())["episodes"]
        diff = sum(x[k] != y[k] for x, y in zip(a, b) for k in exact)
        diff += sum(abs(x["steps"] - y["steps"]) > 3 for x, y in zip(a, b))  # a success is declared 1-2 steps earlier/later under timing noise
        diff += sum(abs(x[k] - y[k]) > 5e-3 for x, y in zip(a, b) for k in approx)
        maxd = max(abs(x[k] - y[k]) for x, y in zip(a, b) for k in approx)
        bad += diff
        print(f"{j['run']}: {len(a)} episodes, {diff} fields outside tolerance vs the headline rollout (max float difference {maxd * 1000:.2f} mm)")
    return bad


def other_sim_running() -> list[str]:
    """Isaac Sim processes that are not ours (another project sharing this GPU). Two at once crashed one rollout (rc 139)."""
    import os

    me = os.getpid()
    out = []
    for line in subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True).stdout.splitlines()[1:]:
        pid, _, args = line.strip().partition(" ")
        if "env_isaaclab/bin/python" in args and pid.isdigit() and int(pid) != me and "run_trace_and_ablation" not in args:
            out.append(args[:140])
    return out


def wait_for_gpu() -> None:
    waited = False
    while other_sim_running():
        if not waited:
            print(f"{time.strftime('%H:%M:%S')} waiting: another Isaac Sim job is running: {other_sim_running()[0]}", flush=True)
            waited = True
        time.sleep(30)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["traces", "ablations", "check"])
    a = ap.parse_args()
    if a.kind == "check":
        sys.exit(1 if check_traces() else 0)
    LOGS.mkdir(parents=True, exist_ok=True)
    for j in jobs(a.kind):
        if j["result"].exists():
            print(f"skip {j['name']} (exists)")
            continue
        wait_for_gpu()
        ckpt = f"outputs/checkpoints/act_{j['run']}/best"
        cmd = COMMON + ["--checkpoint", ckpt, "--seed", str(SEED0 + j["seed"])] + j["extra"]
        print(f"{time.strftime('%H:%M:%S')} start {j['name']}", flush=True)
        sampler = GpuSampler()
        sampler.start()
        t0 = time.time()
        logf = LOGS / f"rollout_{j['name']}.log"
        with open(logf, "w") as f:
            f.write("$ " + " ".join(shlex.quote(c) for c in cmd) + "\n")
            f.flush()
            rc = subprocess.call(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
        rec = {"job": f"rollout_{j['name']}", "rc": rc, "wall_s": round(time.time() - t0, 1), "peak_gpu_mib": sampler.stop(), "log": str(logf.relative_to(REPO))}
        with open(LOGS / "resources.jsonl", "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{time.strftime('%H:%M:%S')} {'done' if rc == 0 else 'FAILED'} {j['name']} rc={rc} {rec['wall_s']}s", flush=True)
        if rc != 0:
            sys.exit(rc)


if __name__ == "__main__":
    main()
