"""Train an ACT policy on a converted LeRobot dataset.

    python policy/train.py --profile nvidia_stack_human
    python policy/train.py --profile synthetic_lift --steps 500
    python policy/train.py --profile nvidia_stack_human --fast      # CI smoke run (200 steps)
    python policy/train.py --experiment vis_both --seed 0           # a run of configs/experiments.yaml

Train/val episodes come from <dataset>/split.json. Validation loss is the L1 action-chunk error
in eval mode (no VAE posterior, latent = 0), i.e. exactly how the policy is used at inference.
Outputs:
    outputs/checkpoints/act_<profile>/{best,last,step_<n>}/   policy + processors + optimizer
    outputs/metrics/training_log_<profile>.csv
    outputs/figures/training_loss[_<profile>].png
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from dataset.process_dataset import ACTION, STATE, get_profile, load_dataset_info, load_train_config  # noqa: E402
from dataset.visualize_dataset import source_label  # noqa: E402
from policy.act_model import build_policy, count_parameters, resolve_device, save_checkpoint  # noqa: E402
from policy.action_repr import apply_stats, check_representation, eef_pos_slice, encode_batch, relative_action_stats  # noqa: E402
from policy.augment import AugmentConfig, augment_batch  # noqa: E402


def make_datasets(prof: dict, split: dict, chunk_size: int):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    delta = {"action": [i / float(prof["fps"]) for i in range(chunk_size)]}
    train = LeRobotDataset(prof["repo_id"], root=prof["root"], episodes=split["train"], delta_timestamps=delta)
    val = LeRobotDataset(prof["repo_id"], root=prof["root"], episodes=split["val"], delta_timestamps=delta)
    return train, val


def train_split_relative_stats(train_ds, eef_slice: slice, chunk_size: int) -> dict:
    """Action statistics in the eef-relative representation, from the training episodes only."""
    table = train_ds.hf_dataset.with_format(None)
    state = np.asarray(table[STATE], dtype=np.float32)
    return relative_action_stats(
        np.asarray(table[ACTION], dtype=np.float32), state[:, eef_slice], np.asarray(table["episode_index"]), chunk_size
    )


@torch.no_grad()
def evaluate_loss(policy, pre, loader, max_batches: int | None = None, encode=None) -> float:
    """Mean (over valid, non-padded action steps) L1 error in normalised action space, eval mode."""
    policy.eval()
    total, n = 0.0, 0
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = pre(encode(batch) if encode else batch)
        _, info = policy.forward(batch)
        bs = batch["action"].shape[0]
        total += info["l1_loss"] * bs
        n += bs
    policy.train()
    return total / max(n, 1)


def plot_losses(log: list[dict], provenance: dict, out: Path, title: str) -> None:
    steps = [r["step"] for r in log if r["train_loss"] is not None]
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        steps, [r["train_loss"] for r in log if r["train_loss"] is not None], lw=0.8, alpha=0.6, label="train total (L1 + kl_weight*KL)"
    )
    ax.plot(steps, [r["train_l1"] for r in log if r["train_loss"] is not None], lw=0.8, label="train L1")
    vs = [(r["step"], r["val_l1"]) for r in log if r["val_l1"] is not None]
    if vs:
        ax.plot(*zip(*vs, strict=True), "o-", color="black", label="val L1 (eval mode)")
    te = [(r["step"], r["train_eval_l1"]) for r in log if r.get("train_eval_l1") is not None]
    if te:
        ax.plot(*zip(*te, strict=True), "s--", color="tab:green", label="train L1 (eval mode, 10 batches)")
    ax.set_yscale("log")
    ax.set(xlabel="optimizer step", ylabel="loss (normalised action units)", title=f"{title}\n{source_label(provenance)}")
    ax.title.set_color("red" if provenance["synthetic"] else "black")
    ax.title.set_fontsize(9)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def write_log(path: Path, log: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)


def read_log(path: Path) -> list[dict]:
    def num(v, cast):
        return None if v in ("", None) else cast(v)

    rows = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(
                {"step": int(r["step"])}
                | {k: num(r[k], float) for k in r if k not in ("step",)}
            )
    return rows


def latest_checkpoint(ckpt_root: Path) -> Path | None:
    """The checkpoint directory (step_<n> or last) with the highest recorded step."""
    best, best_step = None, -1
    for d in ckpt_root.glob("*"):
        meta = d / "metadata.json"
        if d.name in ("best",) or not meta.exists():
            continue
        st = int(json.loads(meta.read_text()).get("step", -1))
        if st > best_step:
            best, best_step = d, st
    return best


def restore_training(ckpt_dir: Path, policy, optim, device: str) -> tuple[int, float, Path]:
    """Load weights and optimiser state from a checkpoint written by save_checkpoint."""
    from policy.act_model import PRETRAINED_DIR

    saved = type(policy).from_pretrained(ckpt_dir / PRETRAINED_DIR)
    policy.load_state_dict(saved.state_dict())
    state = torch.load(ckpt_dir / "training_state.pt", map_location=device, weights_only=False)
    optim.load_state_dict(state["optimizer"])
    meta = json.loads((ckpt_dir / "metadata.json").read_text())
    best = meta.get("best_val_l1")
    return int(state["step"]), math.inf if best is None else float(best), ckpt_dir


FAST_STEPS = 200  # --fast: smoke-train length (CI and quick checks)
FAST_EVAL_EVERY = 50
FAST_TAG = "_fast"  # --fast outputs go to *_fast names so committed results are never overwritten


def fast_settings(tcfg: dict, profile_name: str) -> tuple[dict, str]:
    """Shorten a training config for --fast and return (new train cfg, output name)."""
    out = dict(tcfg)
    out["steps"] = min(int(tcfg["steps"]), FAST_STEPS)
    out["eval_every"] = min(int(tcfg["eval_every"]), FAST_EVAL_EVERY)
    out["save_every"] = FAST_STEPS
    return out, f"{profile_name}{FAST_TAG}"


def train(
    cfg: dict,
    profile: str | None = None,
    steps: int | None = None,
    device: str | None = None,
    fast: bool = False,
    experiment: dict | None = None,
    resume: bool = False,
) -> dict:
    """`experiment` (optional) may set: name, action_repr, augment (dict), policy (dict of ACT overrides), seed.

    Everything an experiment varies is written to the checkpoint metadata, so a rollout can be traced
    back to exactly what was trained.
    """
    exp = dict(experiment or {})
    prof = get_profile(cfg, profile)
    tcfg, pcfg = dict(cfg["train"]), dict(cfg["policy"])
    pcfg.update(exp.get("policy", {}))
    if "seed" in exp:
        tcfg["seed"] = int(exp["seed"])
    if steps is not None:
        tcfg["steps"] = steps
    base_name = exp.get("name") or prof["name"]
    tcfg, out_name = fast_settings(tcfg, base_name) if fast else (tcfg, base_name)
    action_repr = check_representation(exp.get("action_repr", "absolute"))
    aug = AugmentConfig.from_dict(exp.get("augment"))
    device = resolve_device(device or tcfg["device"])
    torch.manual_seed(int(tcfg["seed"]))
    np.random.seed(int(tcfg["seed"]))

    provenance, split = load_dataset_info(prof["root"])
    train_ds, val_ds = make_datasets(prof, split, int(pcfg["chunk_size"]))
    features = json.loads((Path(prof["root"]) / "meta" / "info.json").read_text())["features"]
    # Normalisation statistics come from LeRobot's per-dataset stats (computed over all episodes);
    # the eef-relative representation needs its own action statistics, fitted on the training episodes.
    stats = train_ds.meta.stats
    eef_slice, encode = None, None
    if action_repr != "absolute":
        eef_slice = eef_pos_slice(features[STATE]["names"])
        stats = apply_stats(stats, train_split_relative_stats(train_ds, eef_slice, int(pcfg["chunk_size"])))

        def encode(b, _r=action_repr, _s=eef_slice):
            return encode_batch(b, _r, _s)

    policy, pre, post = build_policy(pcfg, features, stats, device)
    optim = torch.optim.AdamW(policy.get_optim_params(), lr=float(pcfg["optimizer_lr"]), weight_decay=float(pcfg["optimizer_weight_decay"]))
    loader_kw = dict(batch_size=int(tcfg["batch_size"]), num_workers=int(tcfg["num_workers"]), pin_memory=device == "cuda")
    train_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > tcfg["batch_size"], **loader_kw)
    val_loader = torch.utils.data.DataLoader(val_ds, shuffle=False, **loader_kw)
    train_eval_loader = torch.utils.data.DataLoader(train_ds, shuffle=True, **loader_kw)

    run = f"act_{out_name}"
    ckpt_root = REPO_ROOT / tcfg["output_dir"] / run
    metrics_dir = REPO_ROOT / tcfg["metrics_dir"]
    metrics_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "run": run,
        "profile": prof["name"],
        "dataset_root": prof["root"],
        "provenance": provenance,
        "split": split,
        "policy_cfg": pcfg,
        "fps": prof["fps"],
        "task": prof["task"],
        "device": device,
        "num_parameters": count_parameters(policy),
        "experiment": exp.get("name"),
        "action_repr": action_repr,
        "eef_slice": [eef_slice.start, eef_slice.stop] if eef_slice else None,
        "augment": exp.get("augment") or {},
        "seed": int(tcfg["seed"]),
        "observation_mode": provenance.get("observation_mode"),
        "privileged_inputs": provenance.get("privileged_inputs", []),
    }
    print(
        f"[train] {run}: {len(train_ds)} train frames ({len(split['train'])} eps), {len(val_ds)} val frames "
        f"({len(split['val'])} eps), {meta['num_parameters'] / 1e6:.2f}M params, device={device}, source={provenance['source']}"
    )

    log, best_val, step, t0 = [], math.inf, 0, time.time()
    resumed_from = None
    if resume:
        latest = latest_checkpoint(ckpt_root)
        if latest is None:
            raise FileNotFoundError(f"--resume: no checkpoint under {ckpt_root}")
        step, best_val, resumed_from = restore_training(latest, policy, optim, device)
        log_path = metrics_dir / f"training_log_{out_name}.csv"
        if log_path.exists():
            log = [r for r in read_log(log_path) if r["step"] <= step]
        print(f"[train] resumed {run} from {_rel(latest)} at step {step} (best val so far {best_val:.4f})")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    policy.train()
    while step < int(tcfg["steps"]):
        for batch in train_loader:
            batch = augment_batch(batch, aug)
            batch = pre(encode(batch) if encode else batch)
            loss, info = policy.forward(batch)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), float(tcfg["grad_clip_norm"]))
            optim.step()
            step += 1
            row = {
                "step": step,
                "train_loss": loss.item(),
                "train_l1": info["l1_loss"],
                "train_kld": info.get("kld_loss"),
                "train_eval_l1": None,
                "val_l1": None,
                "elapsed_s": round(time.time() - t0, 1),
            }
            if step % int(tcfg["eval_every"]) == 0 or step == int(tcfg["steps"]):
                # train L1 above uses the VAE posterior (sees the target actions); eval-mode L1 is comparable to val
                row["train_eval_l1"] = evaluate_loss(policy, pre, train_eval_loader, max_batches=10, encode=encode)
                row["val_l1"] = evaluate_loss(policy, pre, val_loader, encode=encode)
                print(
                    f"[train] step {step:6d}  train_loss {row['train_loss']:.4f}  train_l1 {row['train_l1']:.4f}  train_eval_l1 {row['train_eval_l1']:.4f}  val_l1 {row['val_l1']:.4f}  ({row['elapsed_s']}s)"
                )
                if row["val_l1"] < best_val:
                    best_val = row["val_l1"]
                    save_checkpoint(ckpt_root / "best", policy, pre, post, optim, step, meta | {"val_l1": best_val})
            log.append(row)
            if step % int(tcfg["save_every"]) == 0:
                save_checkpoint(ckpt_root / f"step_{step:06d}", policy, pre, post, optim, step, meta | {"best_val_l1": best_val})
                write_log(metrics_dir / f"training_log_{out_name}.csv", log)
            if step >= int(tcfg["steps"]):
                break

    save_checkpoint(ckpt_root / "last", policy, pre, post, optim, step, meta | {"val_l1": log[-1]["val_l1"], "best_val_l1": best_val})
    log_path = metrics_dir / f"training_log_{out_name}.csv"
    write_log(log_path, log)
    suffix = "" if out_name == cfg["profile"] else f"_{out_name}"
    fig = REPO_ROOT / tcfg["figures_dir"] / f"training_loss{suffix}.png"
    plot_losses(log, provenance, fig, f"ACT training - {out_name} ({step} steps)")
    summary = {
        "run": run,
        "steps": step,
        "final_train_loss": log[-1]["train_loss"],
        "final_train_l1": log[-1]["train_l1"],
        "final_train_eval_l1": log[-1]["train_eval_l1"],
        "final_val_l1": log[-1]["val_l1"],
        "best_val_l1": best_val,
        "train_time_s": round(time.time() - t0, 1),
        "checkpoint_dir": _rel(ckpt_root),
        "log": _rel(log_path),
        "figure": _rel(fig),
        "device": device,
        "num_parameters": meta["num_parameters"],
        "source": provenance["source"],
        "synthetic": provenance["synthetic"],
        "resumed_from": _rel(resumed_from) if resumed_from else None,
        "peak_vram_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1) if device == "cuda" else None,
        "peak_vram_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1) if device == "cuda" else None,
        "batch_size": int(tcfg["batch_size"]),
        "seed": int(tcfg["seed"]),
    }
    (metrics_dir / f"training_summary_{out_name}.json").write_text(json.dumps(summary, indent=2))
    print(f"[train] done: {json.dumps(summary)}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(REPO_ROOT / "configs" / "training.yaml"))
    p.add_argument("--profile", default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--experiment", default=None, help="run name from configs/experiments.yaml (sets profile, action repr, augmentation, chunk)")
    p.add_argument("--experiments-config", default=None)
    p.add_argument("--seed", type=int, default=None, help="training seed (experiments only; names the run <name>_s<seed>)")
    p.add_argument(
        "--fast",
        action="store_true",
        help=f"smoke-train: at most {FAST_STEPS} steps, writes *{FAST_TAG} outputs (never overwrites committed results)",
    )
    p.add_argument("--resume", action="store_true", help="continue the run from its latest checkpoint (weights, optimiser, step) up to --steps")
    a = p.parse_args()
    cfg = load_train_config(a.config)
    if a.experiment:
        from policy.experiments import load_experiments, run_spec, seeded_name

        spec = run_spec(load_experiments(a.experiments_config) if a.experiments_config else load_experiments(), a.experiment)
        seed = a.seed if a.seed is not None else 0
        exp = {k: spec[k] for k in ("action_repr", "augment", "policy")} | {"name": seeded_name(a.experiment, seed), "seed": seed}
        train(cfg, spec["profile"], a.steps or spec["steps"], a.device, fast=a.fast, experiment=exp, resume=a.resume)
    else:
        train(cfg, a.profile, a.steps, a.device, fast=a.fast, resume=a.resume)


if __name__ == "__main__":
    main()
