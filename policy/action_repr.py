"""Action representations for the IK-Abs lift policy.

The environment takes absolute commands [x, y, z, qx, qy, qz, qw, gripper]. Two ways to train on them:

  absolute      the network predicts the command itself. To reach a cube it must map pixels to a point
                in the robot frame, and it must do so for every step of the chunk.
  eef_relative  the network predicts (command position - current end-effector position) for the three
                position dimensions; orientation and gripper stay absolute. The offset is added back at
                inference using the measured end-effector position at the moment the chunk is predicted.

The conversion happens on the batch, before LeRobot's normaliser, so the normaliser is fitted to the
representation that is actually learned (`relative_action_stats`). Nothing here reads any cube
coordinate: the reference is the robot's own proprioception.

All chunk steps are expressed relative to the end-effector position at the observation time t, not
relative to the position at step t+h. Predicting where the hand should be h steps from now as an offset
from where it is now is the usual choice for chunked policies, and it keeps one reference per chunk.
"""

from __future__ import annotations

import numpy as np
import torch

REPRESENTATIONS = ("absolute", "eef_relative")
POS_SLICE = slice(0, 3)


def eef_pos_slice(state_names: list[str]) -> slice:
    """Location of eef_pos_0..2 in the concatenated observation.state vector."""
    try:
        i = state_names.index("eef_pos_0")
    except ValueError as e:
        raise ValueError("eef_relative actions need eef_pos in the state keys") from e
    if state_names[i : i + 3] != ["eef_pos_0", "eef_pos_1", "eef_pos_2"]:
        raise ValueError(f"eef_pos components are not contiguous in state names {state_names}")
    return slice(i, i + 3)


def check_representation(name: str) -> str:
    if name not in REPRESENTATIONS:
        raise ValueError(f"unknown action representation {name!r}; use one of {REPRESENTATIONS}")
    return name


def encode_batch(batch: dict, repr_name: str, eef_slice: slice, state_key: str = "observation.state") -> dict:
    """Return a shallow copy of `batch` whose `action` (B, K, A) is in the chosen representation."""
    if check_representation(repr_name) == "absolute":
        return batch
    out = dict(batch)
    action = batch["action"].clone()
    eef = batch[state_key][..., eef_slice]
    if eef.dim() == 3:  # (B, n_obs_steps, 3): reference is the latest observation
        eef = eef[:, -1]
    action[..., POS_SLICE] -= eef[:, None, :]
    out["action"] = action
    return out


def decode_chunk(chunk: np.ndarray, repr_name: str, eef_pos: np.ndarray) -> np.ndarray:
    """Chunk (K, A) or (B, K, A) in raw policy units -> absolute commands, given eef_pos (3,) or (B, 3)."""
    if check_representation(repr_name) == "absolute":
        return chunk
    out = np.array(chunk, dtype=np.float32, copy=True)
    ref = np.asarray(eef_pos, dtype=np.float32)
    if out.ndim == 2:
        out[:, POS_SLICE] += ref
    else:
        out[:, :, POS_SLICE] += ref[:, None, :]
    return out


def relative_action_stats(actions: np.ndarray, eef: np.ndarray, episode_index: np.ndarray, chunk_size: int) -> dict[str, np.ndarray]:
    """Mean/std/min/max of the chunked eef-relative action over all non-padded chunk steps.

    actions (N, A) and eef (N, 3) are frame-ordered; `episode_index` (N,) marks episode boundaries.
    A chunk starting at frame t covers frames t .. t+chunk_size-1 of the same episode.
    """
    rows = []
    for e in np.unique(episode_index):
        idx = np.flatnonzero(episode_index == e)
        a, p = actions[idx].astype(np.float64), eef[idx].astype(np.float64)
        for h in range(chunk_size):
            n = len(idx) - h
            if n <= 0:
                break
            rel = a[h:].copy()
            rel[:, POS_SLICE] -= p[:n]
            rows.append(rel)
    allrel = np.concatenate(rows, axis=0)
    std = allrel.std(axis=0)
    return {
        "mean": allrel.mean(axis=0).astype(np.float32),
        "std": np.where(std < 1e-6, 1.0, std).astype(np.float32),  # constant dims (orientation) stay finite
        "min": allrel.min(axis=0).astype(np.float32),
        "max": allrel.max(axis=0).astype(np.float32),
    }


def apply_stats(stats: dict, action_stats: dict[str, np.ndarray]) -> dict:
    """Copy of dataset stats with the action entry replaced (LeRobot expects arrays of the same type)."""
    out = dict(stats)
    template = stats["action"]
    new = dict(template)
    for k, v in action_stats.items():
        new[k] = torch.as_tensor(v) if torch.is_tensor(template.get(k)) else np.asarray(v)
    out["action"] = new
    return out
