"""Arm kinematics and capsule geometry shared by the backends and the validator.

Forward kinematics, numeric IK and link capsules come from ``chem_demo.nova2_model`` (checked there
against the controller to 0.3 mm / 0.07 deg). The gripper is two extra capsules along tool Z with
the dimensions of ``chem_demo.handoff_plan.HandoffConfig`` (right_gripper_* / right_finger_*, both
arms use the same tool in ``run_beaker_lift``): body 0..65 mm r40, fingers 105..160 mm r20, flange
-> fingertip 180 mm. The handoff planner itself is not used.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Sequence

import numpy as np

from . import frames as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOOL_SEGMENTS = ((0.0, 65.0, 40.0, "gripper"), (105.0, 160.0, 20.0, "fingers"))


def fk(joints: Sequence[float]) -> tuple[list[float], list[float]]:
    from chem_demo.nova2_model import fk_pose
    p = fk_pose(list(joints))
    return p["xyz"], p["rpy"]


def ik(xyz: Sequence[float], rpy: Sequence[float], seed: Sequence[float]) -> list[float]:
    from chem_demo.nova2_model import ik_numeric
    return ik_numeric(list(xyz), list(rpy), list(seed))


def capsules_base(joints: Sequence[float], payload: dict | None = None) -> list[tuple[np.ndarray, np.ndarray, float, str]]:
    """Link, gripper and optional payload capsules in the arm's own base frame."""
    from chem_demo.nova2_model import capsules, flange_matrix, link_points
    caps = capsules(list(joints))
    flange = link_points(list(joints))["flange"]
    z = flange_matrix(list(joints))[:, 2]
    segments = list(TOOL_SEGMENTS)
    if payload:
        segments.append((float(payload["start_mm"]), float(payload["end_mm"]), float(payload["radius_mm"]), "payload"))
    caps += [(flange + z * s, flange + z * e, r, name) for s, e, r, name in segments]
    return caps


def capsules_world(T_world_base: np.ndarray, joints: Sequence[float], payload: dict | None = None):
    R, t = T_world_base[:3, :3], T_world_base[:3, 3]
    return [(R @ a + t, R @ b + t, r, n) for a, b, r, n in capsules_base(joints, payload)]


def parse_payload(payload) -> dict | None:
    """payload = {"start_mm", "end_mm", "radius_mm"}: a held object along tool Z from the flange."""
    if payload in (None, {}, False):
        return None
    try:
        out = {k: float(payload[k]) for k in ("start_mm", "end_mm", "radius_mm")}
    except (KeyError, TypeError, ValueError):
        raise ValueError("payload needs numeric start_mm, end_mm, radius_mm (distance along tool Z from the flange)") from None
    if not (0 <= out["start_mm"] < out["end_mm"] <= 600 and 0 < out["radius_mm"] <= 150):
        raise ValueError("payload: 0 <= start_mm < end_mm <= 600 and 0 < radius_mm <= 150")
    return out
