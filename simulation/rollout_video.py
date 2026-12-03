"""Optional video recording of closed-loop rollouts (numpy + OpenCV only, no simulator import).

Recording only READS what the rollout loop already has: the camera frames the policy was shown and a few numbers for the
caption. It never steps the simulator, never touches the policy, the observations or the actions, so a rollout with
recording on is step-for-step the same as one with recording off (tests/test_rollout_video.py, and a simulator comparison
in docs/phase2_stage_reports.md).

Which episodes are written (the buffer is kept for every episode, since the category is only known at the end):
  * `representative`: the first episode of every distinct outcome category (success, no_grasp_attempt, missed_grasp,
    dropped, ...), so every failure pattern that appears gets at least one video;
  * `episodes`: explicit episode numbers.
Videos play at 25 fps for a 50 Hz control rate (2x slow motion), 3x upscaled, camera views side by side with a caption
(step, gripper command, hand-to-cube distance). The cube distance is for the caption only; the policy never sees it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

SCALE = 3
VIDEO_FPS = 25
BAR_HEIGHT = 22


def should_record(episode: int, category: str, seen_categories: set[str], episodes: set[int] | None, representative: bool) -> bool:
    """Write this finished episode? Updates `seen_categories` only through the caller (kept pure for tests)."""
    if episodes and episode in episodes:
        return True
    return bool(representative and category not in seen_categories)


class EpisodeRecorder:
    """Collects one composed frame per control step of the current episode."""

    def __init__(self, camera_names: list[str]):
        self.camera_names = list(camera_names)
        self.frames: list[np.ndarray] = []

    def reset(self) -> None:
        self.frames = []

    def add(self, images: dict, step: int, gripper_cmd: float, dist_to_cube: float) -> None:
        row = np.concatenate([np.asarray(images[k], dtype=np.uint8) for k in self.camera_names], axis=1)
        self.frames.append(_caption(row.copy(), f"t={step:3d}  grip {'CLOSE' if gripper_cmd < 0 else 'open '}  hand-cube {dist_to_cube * 100:5.1f} cm"))

    def __len__(self) -> int:
        return len(self.frames)

    def __bool__(self) -> bool:  # an empty recorder is still a recorder (`if recorder:` once skipped recording entirely)
        return True

    def write(self, path: str | Path, header: str = "") -> Path:
        return write_video(path, self.frames, header)


def _caption(row: np.ndarray, text: str) -> np.ndarray:
    import cv2

    bar = np.zeros((BAR_HEIGHT, row.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, text, (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return np.concatenate([row, bar], axis=0)


def write_video(path: str | Path, frames: list[np.ndarray], header: str = "") -> Path:
    import cv2

    if not frames:
        raise ValueError("no frames to write")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w * SCALE, h * SCALE))
    if not writer.isOpened():
        raise RuntimeError(f"cannot open a video writer for {path}")
    try:
        for f in frames:
            big = cv2.resize(f, (w * SCALE, h * SCALE), interpolation=cv2.INTER_NEAREST)
            if header:
                cv2.putText(big, header, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
            writer.write(cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return path
