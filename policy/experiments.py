"""Expand configs/experiments.yaml into concrete training and rollout jobs.

    python policy/experiments.py            # list every job and what it needs
"""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.privileged import audit_profile  # noqa: E402
from dataset.process_dataset import get_profile, load_train_config  # noqa: E402
from policy.action_repr import check_representation  # noqa: E402
from policy.augment import AugmentConfig  # noqa: E402
from policy.execution import MODES  # noqa: E402
from policy.rollout_analysis import ABLATIONS  # noqa: E402

DEFAULT_EXPERIMENTS = REPO_ROOT / "configs" / "experiments.yaml"
RUN_KEYS = {"group", "profile", "action_repr", "augment", "policy", "steps", "base"}


def load_experiments(path: str | Path = DEFAULT_EXPERIMENTS) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def run_spec(exp_cfg: dict, name: str) -> dict:
    """The `experiment` dict `policy.train.train` takes, for the base name of a run (no seed suffix)."""
    runs = exp_cfg["runs"]
    if name not in runs:
        raise KeyError(f"unknown run {name!r}; available: {sorted(runs)}")
    raw, d = runs[name], exp_cfg["defaults"]
    unknown = set(raw) - RUN_KEYS
    if unknown:
        raise ValueError(f"run {name!r}: unknown keys {sorted(unknown)}")
    aug = raw.get("augment", d.get("augment", {}))
    if isinstance(aug, str):
        aug = exp_cfg["augmentation_presets"][aug]
    return {
        "name": name,
        "group": raw["group"],
        "profile": raw["profile"],
        "action_repr": raw.get("action_repr", d["action_repr"]),
        "augment": dict(aug or {}),
        "policy": {**d["policy"], **raw.get("policy", {})},
        "steps": int(raw.get("steps", d["steps"])),
    }


def seeded_name(name: str, seed: int) -> str:
    return f"{name}_s{seed}"


def training_jobs(exp_cfg: dict) -> list[dict]:
    jobs = []
    for name in exp_cfg["runs"]:
        spec = run_spec(exp_cfg, name)
        for seed in exp_cfg["defaults"]["seeds"]:
            jobs.append({**spec, "run": seeded_name(name, seed), "seed": int(seed), "base_run": name})
    return jobs


def rollout_conditions(exp_cfg: dict, name: str) -> list[dict]:
    r = exp_cfg["rollouts"]
    conds = list(r["core"])
    for key, block in r.items():
        if key != "core" and name in block["runs"]:
            conds += block["conditions"]
    return conds


def rollout_jobs(exp_cfg: dict) -> list[dict]:
    jobs = []
    for job in training_jobs(exp_cfg):
        for c in rollout_conditions(exp_cfg, job["base_run"]):
            jobs.append({"run": job["run"], "base_run": job["base_run"], "seed": job["seed"], **c})
    return jobs


def condition_tag(c: dict) -> str:
    """Matches the file name written by simulation/launch_simulation.py."""
    var = []
    if c.get("light_intensity") is not None:
        var.append(f"light{c['light_intensity']:g}")
    if c.get("table_cam_shift") is not None:
        var.append("camshift" + "_".join(f"{v:g}" for v in c["table_cam_shift"]))
    tag = f"{c.get('spawn', 'stock')}__{c.get('ablate', 'none')}__{c['execution']}"
    return tag + (f"__{'-'.join(var)}" if var else "")


def validate(exp_cfg: dict, train_cfg: dict | None = None) -> list[str]:
    """Static consistency checks. Returns a list of problems (empty = fine)."""
    problems: list[str] = []
    train_cfg = train_cfg or load_train_config()
    presets = exp_cfg.get("augmentation_presets", {})
    for name in exp_cfg["runs"]:
        try:
            spec = run_spec(exp_cfg, name)
            check_representation(spec["action_repr"])
            AugmentConfig.from_dict(spec["augment"])
            prof = get_profile(train_cfg, spec["profile"])
            audit_profile(prof)
            if spec["policy"]["chunk_size"] < int(spec["policy"].get("n_action_steps", 1)):
                problems.append(f"{name}: n_action_steps exceeds chunk_size")
            if name.startswith("vis_") and prof.get("observation_mode") != "visual":
                problems.append(f"{name}: a vis_* run must use a visual profile (got {prof['name']})")
            if name.startswith("priv_") and prof.get("observation_mode") != "privileged":
                problems.append(f"{name}: a priv_* run must use a privileged profile")
        except Exception as e:  # noqa: BLE001 - report every bad run, not just the first
            problems.append(f"{name}: {e}")
    for key, block in exp_cfg["rollouts"].items():
        conds = block if key == "core" else block["conditions"]
        for c in conds:
            if c["execution"] not in MODES:
                problems.append(f"rollouts.{key}: bad execution {c['execution']}")
            if c.get("ablate", "none") not in ABLATIONS:
                problems.append(f"rollouts.{key}: bad ablate {c.get('ablate')}")
        if key != "core":
            problems += [f"rollouts.{key}: unknown run {r}" for r in block["runs"] if r not in exp_cfg["runs"]]
    for name in exp_cfg["runs"]:
        a = exp_cfg["runs"][name].get("augment")
        if isinstance(a, str) and a not in presets:
            problems.append(f"{name}: unknown augmentation preset {a}")
    return problems


def main():
    cfg = load_experiments()
    problems = validate(cfg)
    if problems:
        raise SystemExit("\n".join(problems))
    tj, rj = training_jobs(cfg), rollout_jobs(cfg)
    print(f"{len(cfg['runs'])} runs x {len(cfg['defaults']['seeds'])} seeds = {len(tj)} trainings, {len(rj)} rollouts")
    for name in cfg["runs"]:
        s = run_spec(cfg, name)
        print(f"  {s['group']:<22} {name:<18} profile={s['profile']:<16} repr={s['action_repr']:<12} chunk={s['policy']['chunk_size']:<3} aug={'yes' if s['augment'] else 'no'}")


if __name__ == "__main__":
    main()
