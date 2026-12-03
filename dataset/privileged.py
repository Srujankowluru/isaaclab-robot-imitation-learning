"""Which inputs are simulator ground truth, and a guard that keeps them out of visual policies.

The first Franka lift policies in this repository (`sim_lift_state`, `sim_lift_vision`) were given the
cube position read from the simulator, and predicted the hand's xy command as an offset from it. The
camera on `sim_lift_vision` never had to locate the cube. Those runs are therefore NOT evidence that
a policy can localise an object from pixels.

A profile is *privileged* when any of these hold:
  * `env_state_keys` contains a ground-truth scene quantity (cube or target position);
  * `action_xy_relative_to` names such a quantity (the label is a function of the true cube position,
    and the same value has to be added back at inference);
  * `observation_mode: privileged` is declared explicitly.
A profile is *visual* when it declares `observation_mode: visual`. `audit_profile` then refuses any of
the above, so a visual profile cannot silently regain the coordinates.
"""

from __future__ import annotations

PRIVILEGED_ENV_KEYS = frozenset({"object_pos", "target_pos", "cube_positions", "cube_pos", "object_quat", "cube_orientations"})
PRIVILEGED_ACTION_REFERENCES = frozenset({"object_pos", "cube_pos", "cube_positions"})


class PrivilegedInputError(ValueError):
    pass


def privileged_inputs(prof: dict) -> list[str]:
    """Names of simulator ground-truth quantities the policy sees as input or needs at inference."""
    found = [k for k in prof.get("env_state_keys", []) if k in PRIVILEGED_ENV_KEYS]
    rel = prof.get("action_xy_relative_to")
    if rel in PRIVILEGED_ACTION_REFERENCES:
        found.append(f"action_xy_relative_to:{rel}")
    return found


def observation_mode(prof: dict) -> str:
    """'visual', 'privileged' or 'proprioceptive' (no images, no ground truth)."""
    declared = prof.get("observation_mode")
    if declared not in (None, "visual", "privileged", "proprioceptive"):
        raise ValueError(f"profile {prof.get('name')!r}: observation_mode must be visual, privileged or proprioceptive")
    if privileged_inputs(prof):
        return "privileged"
    return "visual" if prof.get("image_keys") else "proprioceptive"


def audit_profile(prof: dict) -> dict:
    """Raise if a profile declared visual still carries ground truth. Return a summary dict for provenance."""
    found = privileged_inputs(prof)
    declared = prof.get("observation_mode")
    name = prof.get("name", "?")
    if declared == "visual":
        if found:
            raise PrivilegedInputError(f"profile {name!r} is declared visual but uses ground truth: {found}")
        if not prof.get("image_keys"):
            raise PrivilegedInputError(f"profile {name!r} is declared visual but has no image_keys")
    if declared == "privileged" and not found:
        raise PrivilegedInputError(f"profile {name!r} is declared privileged but uses no ground-truth input")
    return {"observation_mode": observation_mode(prof), "privileged_inputs": found}

