"""How a predicted action chunk is turned into per-step commands.

The policy predicts `chunk_size` absolute commands each time it is queried. Three ways to use them:

  replan      query every control step and execute only the first command (n_action_steps = 1)
  open_loop   query every `execute_every` steps and play the chunk back in between
  ensemble    query every step and average, for the current step, the commands that all earlier
              chunks predicted for it, with ACT's exponential weights w_i = exp(-m * i) where i = 0
              is the oldest prediction (Zhao et al. 2023, temporal ensembling)

Chunks are stored in ABSOLUTE command space (after decoding the eef-relative representation with the
end-effector position measured when that chunk was predicted), so ensembling mixes commands that mean
the same thing.
"""

from __future__ import annotations

import numpy as np

MODES = ("replan", "open_loop", "ensemble")


class ChunkExecutor:
    def __init__(self, mode: str = "replan", execute_every: int = 1, ensemble_coeff: float = 0.01):
        if mode not in MODES:
            raise ValueError(f"unknown execution mode {mode!r}; use one of {MODES}")
        if execute_every < 1:
            raise ValueError("execute_every must be >= 1")
        self.mode, self.execute_every, self.coeff = mode, int(execute_every), float(ensemble_coeff)
        self.reset()

    def reset(self) -> None:
        self._t = 0
        self._chunks: list[tuple[int, np.ndarray]] = []  # (start step, (K, A) absolute commands)

    def needs_chunk(self) -> bool:
        """Whether the policy should be queried at the current step."""
        if self.mode == "open_loop":
            return not self._chunks or self._t - self._chunks[-1][0] >= self.execute_every
        return True

    def push(self, chunk: np.ndarray) -> None:
        chunk = np.asarray(chunk, dtype=np.float32)
        if self.mode == "ensemble":
            self._chunks = [(s, c) for s, c in self._chunks if s + len(c) > self._t]  # drop expired
        else:
            self._chunks = []
        self._chunks.append((self._t, chunk))

    def step(self) -> np.ndarray:
        """Command for the current control step; advances time."""
        if not self._chunks:
            raise RuntimeError("no chunk has been pushed")
        if self.mode == "ensemble":
            preds = [c[self._t - s] for s, c in self._chunks if 0 <= self._t - s < len(c)]
            w = np.exp(-self.coeff * np.arange(len(preds)))  # oldest first
            out = (np.stack(preds) * (w / w.sum())[:, None]).sum(axis=0)
        else:
            s, c = self._chunks[-1]
            out = c[min(self._t - s, len(c) - 1)]
        self._t += 1
        return np.asarray(out, dtype=np.float32)
