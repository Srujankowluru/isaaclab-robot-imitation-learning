"""Closed-loop rollout helpers that need no simulator: failure categories, image ablations, intervals.

Success rates from a handful of episodes are noisy. 10/10 is compatible with a true rate anywhere from
about 72% to 100% (Wilson 95%), 9/10 with 60% to 98%. `wilson_interval` and `newcombe_difference` give
those intervals, and `summarize` is what every results table in this repository should print.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------------------------------
# failure categories

FAILURE_CATEGORIES = (
    "success",
    "never_approached",  # hand never got near the cube
    "no_grasp_attempt",  # hand reached the cube but the gripper was never commanded shut near it
    "missed_grasp",  # gripper closed near the cube but the cube never left the table
    "dropped",  # cube was lifted clearly, then released or lost
    "insufficient_lift",  # cube rose some distance but not to the success height or not for long enough
    "other",
)


@dataclass
class EpisodeTrace:
    """Per-episode quantities every rollout records (all distances in metres)."""

    success: bool
    closest_eef_to_cube: float
    closed_near_cube: bool  # gripper command < 0 while the hand was within `near_m` of the cube
    max_lift: float
    final_lift: float
    lift_target: float = 0.10


def classify_failure(t: EpisodeTrace, near_m: float = 0.04, touched_lift_m: float = 0.01) -> str:
    if t.success:
        return "success"
    if t.closest_eef_to_cube > near_m:
        return "never_approached"
    if not t.closed_near_cube:
        return "no_grasp_attempt"
    if t.max_lift < touched_lift_m:
        return "missed_grasp"
    if t.max_lift >= 0.5 * t.lift_target and t.final_lift < 0.5 * t.max_lift:
        return "dropped"
    if t.max_lift > 0:
        return "insufficient_lift"
    return "other"


# ---------------------------------------------------------------------------------------------------
# intervals


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def newcombe_difference(k1: int, n1: int, k2: int, n2: int, z: float = 1.96) -> tuple[float, float, float]:
    """(p1 - p2, lower, upper): Newcombe's hybrid-score interval for a difference of two proportions."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1, z)
    l2, u2 = wilson_interval(k2, n2, z)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def summarize(outcomes: list[str]) -> dict:
    n = len(outcomes)
    k = sum(o == "success" for o in outcomes)
    lo, hi = wilson_interval(k, n)
    cats = {c: sum(o == c for o in outcomes) for c in FAILURE_CATEGORIES if any(o == c for o in outcomes)}
    return {"n": n, "successes": k, "rate": k / n if n else float("nan"), "wilson95": [lo, hi], "categories": cats}


# ---------------------------------------------------------------------------------------------------
# image ablations: does the policy actually use the pixels?

ABLATIONS = ("none", "black", "other_scene", "swap_cameras")


def ablate_image(img: np.ndarray, mode: str, other: np.ndarray | None = None) -> np.ndarray:
    """Replace a camera frame (H, W, 3 uint8). `other_scene` shows a frame from a different episode.

    A policy that really localises the cube from the image fails under both; one that ignores the
    image (e.g. because the state already tells it where to go) does not.
    """
    if mode == "none":
        return img
    if mode == "black":
        return np.zeros_like(img)
    if mode == "other_scene":
        if other is None:
            raise ValueError("other_scene ablation needs a frame from another episode")
        return other
    if mode == "swap_cameras":
        raise ValueError("swap_cameras acts on a pair of frames; use swap_camera_frames")
    raise ValueError(f"unknown ablation {mode!r}; use one of {ABLATIONS}")


def swap_camera_frames(frames: dict, image_keys: list[str]) -> dict:
    """`swap_cameras` ablation: each camera feature receives the other camera's frame (needs exactly two cameras).

    The table image is shown where the policy expects the wrist image and vice versa. A policy that reads the right
    camera for the right purpose is disturbed by this; one that ignores both images is not. Both frames are 128x128
    RGB so shapes match. Everything else in the observation is untouched.
    """
    if len(image_keys) != 2:
        raise ValueError(f"swap_cameras needs a policy with exactly two cameras, got {list(image_keys)}")
    a, b = image_keys
    out = dict(frames)
    out[a], out[b] = frames[b], frames[a]
    return out
