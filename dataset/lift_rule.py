"""The visual profiles' pick-and-vertical-lift rule, in one place (numpy only, so the simulator collector imports it too).

The demonstrated behaviour has to be a function of what the policy can observe, plus the cube position as the EXPERT'S
knowledge (never a policy input). The command at each step:

  hold   hand within `close_distance` of the cube and the fingers still open  -> command the cube position, gripper closed
  lift   the cube is gripped: finger opening in the band (grasp_min, shut_below)
         [a cube-width opening, not fully shut on nothing] and the cube within
         `carry_distance` of the hand                                          -> command "stay at the current xy, rise to
                                                                                  fixed_z", gripper closed
  other  the command is left as it was (above / approach, gripper open). Fingers that closed on nothing or a cube that
         slipped out therefore reopen and the hand returns to the cube.

`fixed_z` is the TCP height in the environment frame (origin = the robot base on the table plane; the recorded `eef_pos`,
`object_pos` and the IK-Abs command share it, checked in scripts/audit_converted_dataset.py).

`dataset/process_dataset.py` applies the rule to recorded actions (a relabelling, refused unless the recorded actions already
obey it) and `simulation/collect_demonstrations.py --teacher vertical_lift` applies it while collecting, so the recorded
actions ARE the labels and the relabelling changes zero steps.

Version 2 (2026-12-01). Version 1 closed at 2.5 cm, which puts the hand at the cube's top face: the cube was pushed 2-3.5 cm and
4 of 9 attempts failed (outputs/metrics/phase2_stage2_semantics_vertical_close0.025_v2.json).
"""

from __future__ import annotations

import numpy as np

RULE_VERSION = 2
CLOSE_DISTANCE = 0.010  # [m] hand (TCP) to cube centre at which the fingers are told to close
CARRY_DISTANCE = 0.025  # [m] the cube counts as in the hand while it is within this distance of the TCP
SHUT_FINGER_MEAN = 0.03  # [m] mean finger opening below which the fingers have closed
GRASP_MIN_FINGER_MEAN = 0.020  # [m] below this the fingers closed on nothing (a 4.1 cm cube stops them at 0.024)

PROFILE_KEYS = {
    "vertical_lift_close_distance": "close_distance",
    "vertical_lift_carry_distance": "carry_distance",
    "vertical_lift_shut_below": "shut_below",
    "vertical_lift_grasp_min": "grasp_min",
}


def rule_params(source: dict | None = None) -> dict:
    """Rule thresholds from a profile (keys in PROFILE_KEYS) or a plain dict of the short names; defaults otherwise."""
    p = {"close_distance": CLOSE_DISTANCE, "carry_distance": CARRY_DISTANCE, "shut_below": SHUT_FINGER_MEAN, "grasp_min": GRASP_MIN_FINGER_MEAN}
    for k, v in (source or {}).items():
        short = PROFILE_KEYS.get(k, k)
        if short in p and v is not None:
            p[short] = float(v)
    return p


def apply_vertical_lift_rule(
    actions: np.ndarray,
    eef_pos: np.ndarray,
    obj_pos: np.ndarray,
    finger_pos: np.ndarray,
    fixed_z: float,
    close_distance: float = CLOSE_DISTANCE,
    carry_distance: float = CARRY_DISTANCE,
    shut_below: float = SHUT_FINGER_MEAN,
    grasp_min: float = GRASP_MIN_FINGER_MEAN,
) -> np.ndarray:
    """actions (T, 8) pos(3) quat(4) gripper(1); eef_pos / obj_pos (T, 3); finger_pos (T, 2). Returns a new array."""
    out = np.array(actions, dtype=np.float32, copy=True)
    dist = np.linalg.norm(eef_pos - obj_pos, axis=1)
    opening = finger_pos.mean(axis=1)
    hold = (dist < close_distance) & (opening >= shut_below)
    gripped = (opening < shut_below) & (opening > grasp_min) & (dist < carry_distance)
    out[hold, :3] = obj_pos[hold]
    out[hold, -1] = -1.0
    out[gripped, :2] = eef_pos[gripped, :2]
    out[gripped, 2] = float(fixed_z)
    out[gripped, -1] = -1.0
    return out
