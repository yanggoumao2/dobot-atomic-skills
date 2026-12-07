"""Server-side validation of every motion before anything moves. Conservative: refuse rather than guess.

A refusal is a structured dict the agent can read:

    {"ok": False, "refused": True, "reason": <code>, "detail": <text>, "waypoint_index": i,
     "pose_world": {"xyz", "rpy"} | None, "hint": <text>}

Reason codes: stop_file, bad_input, unknown_arm, arm_not_ready, too_fast, jump_too_large,
too_many_waypoints, outside_workspace, ik_unreachable, ik_jump, joint_limit, wrist_singularity,
below_table_clearance, collision_scene, collision_other_arm, bad_gripper_value.

Checks run on samples along the path (straight Cartesian legs: every ``sample_step_mm`` /
``sample_step_deg`` with constant-axis rotation, IK seeded from the previous sample; joint moves: every
``joint_sample_deg``). Each sample is tested for joint limits, elbow fold, wrist singularity, TCP
workspace box, and capsule collisions (arm links + gripper + optional payload) against the table, far
partition, registered obstacles and the OTHER arm held at its current joints.
"""
from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import frames as F
from . import kin
from .backends import Backend, IKError
from .calib import Calibration
from .limits import Limits
from .scene import Collision, Scene

ARMS = ("left", "right")


class Refused(Exception):
    def __init__(self, reason: str, detail: str, index: int | None = None, pose_world: dict | None = None, hint: str = ""):
        super().__init__(f"{reason}: {detail}")
        self.reason, self.detail, self.index, self.pose_world, self.hint = reason, detail, index, pose_world, hint

    def to_dict(self) -> dict:
        return {"ok": False, "refused": True, "reason": self.reason, "detail": self.detail,
                "waypoint_index": self.index, "pose_world": self.pose_world, "hint": self.hint}


_HINTS = {
    "outside_workspace": "TCP (flange) must stay inside the workspace box of its own arm; see get_info()['limits'].",
    "ik_unreachable": "No IK solution from the current joint branch; try another orientation or approach from a nearer waypoint.",
    "ik_jump": "IK changed branch between samples (joint step too big); split the move or choose a different wrist orientation.",
    "joint_limit": "A joint would leave its allowed range; change the wrist roll or the approach direction.",
    "wrist_singularity": "J5 is too close to 0/180 deg; tilt the tool slightly or roll the wrist.",
    "below_table_clearance": "Part of the arm or gripper would be under the clearance above the table (remember the fingertips are 180 mm below the flange).",
    "collision_scene": "A link or the gripper would touch a registered obstacle; raise the path or register allow_links for objects you mean to touch.",
    "collision_other_arm": "The other arm is in the way; move it clear first (it is held at its current pose).",
    "jump_too_large": "Split the move into shorter legs (move_waypoints) so each is checked.",
    "too_fast": "Lower the speed (percent of controller speed).",
    "stop_file": "A STOP file exists in the server run root; the operator must remove it.",
}


def _pose_dict(xyz, rpy) -> dict:
    return {"xyz": [round(float(v), 3) for v in xyz], "rpy": [round(float(v), 3) for v in rpy]}


def _vec(value: Any, n: int, label: str) -> list[float]:
    try:
        out = [float(v) for v in value]
    except (TypeError, ValueError):
        raise Refused("bad_input", f"{label} must be a list of {n} numbers") from None
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise Refused("bad_input", f"{label} must be {n} finite numbers, got {value!r}")
    return out


@dataclass
class Plan:
    arm: str
    kind: str                       # "cartesian" | "joints"
    legs: list[dict] = field(default_factory=list)
    speed: int = 0
    blend: int = 0
    samples: int = 0
    length_mm: float = 0.0
    max_joint_step_deg: float = 0.0
    min_table_gap_mm: float | None = None


class Validator:
    def __init__(self, backend: Backend, calib: Calibration, scene: Scene, limits: Limits, run_root: Path):
        self.backend, self.calib, self.scene, self.limits, self.run_root = backend, calib, scene, limits, Path(run_root)
        self.held: dict[str, dict] = {}      # last declared payload per arm, until that gripper opens

    def payload_for(self, arm: str, payload: Any) -> dict | None:
        """None = not given: use the remembered payload; {} / False = explicitly none; dict = declared now."""
        if payload is None:
            return self.held.get(arm)
        return kin.parse_payload(payload) if payload else None

    # ------------------------------------------------------------------ cheap global checks
    def stop_file_present(self) -> bool:
        return (self.run_root / self.limits.stop_file).exists()

    def check_ready(self, arm: str, *, motion: bool = True) -> None:
        if arm not in ARMS:
            raise Refused("unknown_arm", f"arm must be 'left' or 'right', got {arm!r}")
        if motion and self.stop_file_present():
            raise Refused("stop_file", f"{self.run_root / self.limits.stop_file} exists", hint=_HINTS["stop_file"])
        if motion:
            st = self.backend.read_state(arm)
            if st.get("error"):
                raise Refused("arm_not_ready", f"{arm}: {st['error']}", hint="Clear the alarm at the pendant.")
            mode = st.get("mode")
            if not (mode == 5 or (mode == 4 and not st.get("session_open", True))):
                raise Refused("arm_not_ready", f"{arm} arm is in RobotMode {mode}; a move needs mode 5 (enabled, idle), or 4 (disabled) before the first enable",
                              hint="Wait for the running move to finish or clear the controller state at the pendant.")
            other = "left" if arm == "right" else "right"
            omode = self.backend.read_state(other).get("mode")
            if omode not in (4, 5):
                raise Refused("arm_not_ready", f"the {other} arm is in RobotMode {omode}; the other arm must be idle (mode 4 or 5) for the collision check to hold",
                              hint="Wait until the other arm is stationary.")

    def check_speed(self, speed: Any, blend: Any = 0) -> tuple[int, int]:
        L = self.limits
        if speed is None:
            speed = L.default_speed_percent
        try:
            speed = float(speed)
        except (TypeError, ValueError):
            raise Refused("bad_input", f"speed must be a number (percent), got {speed!r}") from None
        if not math.isfinite(speed) or speed < 1:
            raise Refused("bad_input", "speed must be >= 1 (percent of controller speed)")
        if speed > L.max_speed_percent:
            raise Refused("too_fast", f"speed {speed:g}% exceeds the server cap {L.max_speed_percent}%", hint=_HINTS["too_fast"])
        try:
            blend = int(blend or 0)
        except (TypeError, ValueError):
            raise Refused("bad_input", "blend must be an integer percent") from None
        if blend < 0:
            raise Refused("bad_input", "blend must be >= 0")
        if blend > L.max_blend_percent:
            raise Refused("blend_not_allowed", f"blend {blend}% refused: continuous-path blending rounds corners and only straight legs are "
                          f"collision checked (max_blend_percent = {L.max_blend_percent}); pass blend=0",
                          hint="Use waypoints without blend; each leg is checked exactly.")
        return int(round(speed)), blend

    def _check_box(self, arm: str, tcp_base: np.ndarray, index: int | None, where: dict) -> None:
        L = self.limits
        x, y, z = tcp_base[:3, 3]
        if not (L.box_x[0] <= x <= L.box_x[1] and L.box_y[0] <= y <= L.box_y[1] and L.box_z[0] <= z <= L.box_z[1]) \
                or math.hypot(x, y) > L.max_radius_mm:
            raise Refused("outside_workspace", f"TCP {arm}-base ({x:.0f}, {y:.0f}, {z:.0f}) outside box x{L.box_x} y{L.box_y} z{L.box_z}, radius <= {L.max_radius_mm:g}",
                          index, where, _HINTS["outside_workspace"])

    # ------------------------------------------------------------------ one sample
    def _check_sample(self, arm: str, joints: Sequence[float], tcp_base: np.ndarray, payload, other_caps, *,
                      index: int | None, check_wrist: bool = True, stats: dict | None = None) -> None:
        L = self.limits
        T_wb = self.calib.T_world_base(arm)
        p_world, r_world = F.matrix_to_pose(T_wb @ tcp_base)
        where = _pose_dict(p_world, r_world)
        for i, (lo, hi) in enumerate(L.joint_limits):
            j = joints[i]
            if not lo <= j <= hi:
                raise Refused("joint_limit", f"J{i + 1} = {j:.1f} deg outside [{lo:g}, {hi:g}]", index, where, _HINTS["joint_limit"])
        if abs(math.remainder(joints[2], 360.0)) > L.max_elbow_deg:
            raise Refused("joint_limit", f"|J3| = {abs(joints[2]):.1f} deg > {L.max_elbow_deg:g} (elbow folded)", index, where, _HINTS["joint_limit"])
        if check_wrist and abs(math.remainder(joints[4], 180.0)) < L.j5_margin_deg:
            raise Refused("wrist_singularity", f"J5 = {joints[4]:.1f} deg within {L.j5_margin_deg:g} deg of 0/180", index, where, _HINTS["wrist_singularity"])
        self._check_box(arm, tcp_base, index, where)
        caps = kin.capsules_world(T_wb, joints, payload)
        hit = self.scene.check(caps)
        if hit is None and other_caps is not None:
            hit = self.scene.check_arms(caps, other_caps)
        if hit is not None:
            reason = ("below_table_clearance" if hit.obstacle == "table" else
                      "collision_other_arm" if hit.obstacle.startswith("other_arm") else "collision_scene")
            raise Refused(reason, hit.text(), index, where, _HINTS[reason])
        if stats is not None:
            low = min(float(min(a[2], b[2])) - r for a, b, r, n in caps if n != "base") - L.table_z_world
            stats["min_table_gap"] = low if stats.get("min_table_gap") is None else min(stats["min_table_gap"], low)

    def _other_caps(self, arm: str):
        other = "left" if arm == "right" else "right"
        joints = self.backend.read_state(other)["joints"]       # read fresh on every call
        return kin.capsules_world(self.calib.T_world_base(other), joints, self.held.get(other))

    # ------------------------------------------------------------------ Cartesian waypoints
    def plan_waypoints(self, arm: str, waypoints: Any, speed: Any = None, blend: Any = 0, payload: Any = None,
                       start_joints: Any = None) -> Plan:
        """``start_joints`` (dry runs only): plan from these joints instead of the arm's current ones, e.g. to check the legs
        that follow a grasp before anything has moved. Motion calls never pass it."""
        L = self.limits
        self.check_ready(arm)
        speed_i, blend_i = self.check_speed(speed, blend)
        pay = self.payload_for(arm, payload)
        if not isinstance(waypoints, (list, tuple)) or not waypoints:
            raise Refused("bad_input", "waypoints must be a non-empty list of (xyz, rpy) pairs")
        if len(waypoints) > L.max_waypoints:
            raise Refused("too_many_waypoints", f"{len(waypoints)} > {L.max_waypoints}")
        T_wb = self.calib.T_world_base(arm)
        T_bw = F.invert(T_wb)
        targets = []
        for i, wp in enumerate(waypoints):
            try:
                xyz, rpy = wp
            except (TypeError, ValueError):
                raise Refused("bad_input", f"waypoint {i} must be (xyz, rpy)", i) from None
            xyz, rpy = _vec(xyz, 3, f"waypoint {i} xyz"), _vec(rpy, 3, f"waypoint {i} rpy")
            targets.append(T_bw @ F.pose_to_matrix(xyz, rpy))
        for i, tgt in enumerate(targets):          # cheap box test of every target before any IK
            self._check_box(arm, tgt, i, _pose_dict(*F.matrix_to_pose(T_wb @ tgt)))
        if start_joints is None:
            state = self.backend.read_state(arm)
            seed = [float(v) for v in state["joints"]]
            cur = F.pose_to_matrix(state["pose"][:3], state["pose"][3:])
        else:
            seed = _vec(start_joints, 6, "start_joints")
            sx, sr = self.backend.fk_base(arm, seed)
            cur = F.pose_to_matrix(sx, sr)
            self._check_sample(arm, seed, cur, pay, self._other_caps(arm), index=None, stats={})   # the start itself must be legal
        other = self._other_caps(arm)
        plan = Plan(arm, "cartesian", speed=speed_i, blend=blend_i)
        stats: dict = {}
        prev = cur
        for i, tgt in enumerate(targets):
            dist, ang = F.pose_delta(prev, tgt)
            wp_world = _pose_dict(*F.matrix_to_pose(T_wb @ tgt))
            if dist > L.max_jump_mm or ang > L.max_jump_deg:
                raise Refused("jump_too_large", f"leg {i}: {dist:.0f} mm / {ang:.0f} deg exceeds {L.max_jump_mm:g} mm / {L.max_jump_deg:g} deg",
                              i, wp_world, _HINTS["jump_too_large"])
            n = max(1, math.ceil(dist / L.sample_step_mm), math.ceil(ang / L.sample_step_deg))
            if abs(math.remainder(seed[4], 180.0)) < L.wrist_fine_j5_deg:
                n *= 3                          # near the wrist singularity: finer sampling
            joints = seed
            for k in range(1, n + 1):
                T = F.interpolate_pose(prev, tgt, k / n)
                xyz, rpy = F.matrix_to_pose(T)
                try:
                    j = self.backend.ik_base(arm, xyz, rpy, joints)
                except IKError as error:
                    raise Refused("ik_unreachable", f"leg {i} sample {k}/{n}: {error}", i, _pose_dict(*F.matrix_to_pose(T_wb @ T)), _HINTS["ik_unreachable"]) from None
                steps = [abs(math.remainder(j[m] - joints[m], 360.0)) for m in range(6)]
                step = max(steps)
                if max(steps[:3]) > L.max_ik_step_joint_deg or max(steps[3:]) > L.max_ik_step_wrist_deg:
                    raise Refused("ik_jump", f"leg {i} sample {k}/{n}: joint steps J1-3 {max(steps[:3]):.1f} deg (max {L.max_ik_step_joint_deg:g}), "
                                  f"J4-6 {max(steps[3:]):.1f} deg (max {L.max_ik_step_wrist_deg:g})", i,
                                  _pose_dict(*F.matrix_to_pose(T_wb @ T)), _HINTS["ik_jump"])
                plan.max_joint_step_deg = max(plan.max_joint_step_deg, step)
                self._check_sample(arm, j, T, pay, other, index=i, stats=stats)
                plan.samples += 1
                joints = j
            plan.legs.append({"xyz": [float(v) for v in tgt[:3, 3]], "rpy": F.rpy_from_rot(tgt[:3, :3]), "joints": [float(v) for v in joints],
                              "world": wp_world})
            plan.length_mm += dist
            seed, prev = joints, tgt
        plan.min_table_gap_mm = stats.get("min_table_gap")
        return plan

    # ------------------------------------------------------------------ joint move
    def plan_joints(self, arm: str, joints: Any, speed: Any = None, payload: Any = None, start_joints: Any = None) -> Plan:
        L = self.limits
        self.check_ready(arm)
        speed_i, _ = self.check_speed(speed, 0)
        pay = self.payload_for(arm, payload)
        target = _vec(joints, 6, "joints")
        start = _vec(start_joints, 6, "start_joints") if start_joints is not None else [float(v) for v in self.backend.read_state(arm)["joints"]]
        span = max(abs(a - b) for a, b in zip(start, target))
        if span > L.max_joint_move_deg:
            raise Refused("jump_too_large", f"largest joint travel {span:.0f} deg > {L.max_joint_move_deg:g}", None, None, _HINTS["jump_too_large"])
        other = self._other_caps(arm)
        n = max(1, math.ceil(span / L.joint_sample_deg))
        plan = Plan(arm, "joints", speed=speed_i)
        stats: dict = {}
        T_wb = self.calib.T_world_base(arm)
        for k in range(1, n + 1):
            t = k / n
            j = [a + (b - a) * t for a, b in zip(start, target)]
            xyz, rpy = kin.fk(j)
            self._check_sample(arm, j, F.pose_to_matrix(xyz, rpy), pay, other, index=None, check_wrist=(k == n), stats=stats)
            plan.samples += 1
        xyz, rpy = kin.fk(target)
        plan.legs.append({"xyz": xyz, "rpy": rpy, "joints": target, "world": _pose_dict(*F.pose_base_to_world(T_wb, xyz, rpy))})
        plan.max_joint_step_deg = span
        plan.min_table_gap_mm = stats.get("min_table_gap")
        return plan

    # ------------------------------------------------------------------ IK query for the agent
    def solve_ik(self, arm: str, xyz: Any, rpy: Any, seed: Any = None, payload: Any = None) -> dict:
        self.check_ready(arm, motion=False)
        pay = self.payload_for(arm, payload)
        xyz, rpy = _vec(xyz, 3, "xyz"), _vec(rpy, 3, "rpy")
        T_wb = self.calib.T_world_base(arm)
        T = F.invert(T_wb) @ F.pose_to_matrix(xyz, rpy)
        bx, br = F.matrix_to_pose(T)
        seed = _vec(seed, 6, "seed") if seed is not None else [float(v) for v in self.backend.read_state(arm)["joints"]]
        try:
            j = self.backend.ik_base(arm, bx, br, seed)
        except IKError as error:
            return {"ok": False, "reachable": False, "reason": "ik_unreachable", "detail": str(error)}
        out = {"ok": True, "reachable": True, "joints": j, "pose_base": _pose_dict(bx, br)}
        try:
            self._check_sample(arm, j, T, pay, self._other_caps(arm), index=None)
            out["safe"] = True
        except Refused as r:
            out["safe"] = False
            out["unsafe_reason"] = r.reason
            out["unsafe_detail"] = r.detail
        return out
