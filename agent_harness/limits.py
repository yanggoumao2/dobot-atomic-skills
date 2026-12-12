"""Conservative safety limits for the harness. Every number can be overridden by a JSON file
(``--limits file.json`` on the server); unknown keys are rejected so a typo cannot silently
leave a limit at its default."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class Limits:
    # Speed. "percent" is the controller's global SpeedFactor with SpeedL/AccL (Cartesian moves) or
    # SpeedJ/AccJ (joint moves) set to the same number, as chem_demo.run_beaker_lift does (it runs at 16).
    max_speed_percent: int = 30
    default_speed_percent: int = 10
    max_gripper_speed: int = 10          # Feetech speed argument 1..10 (task_skills GRIPPER_SPEED = 10)
    default_gripper_speed: int = 5
    max_blend_percent: int = 0           # CP blending rounds corners the straight-leg checks do not cover: refused until a corner envelope check exists
    # Size of one command.
    max_waypoints: int = 40
    max_jump_mm: float = 600.0           # straight-line length of a single leg
    max_jump_deg: float = 150.0          # rotation of a single leg
    max_joint_move_deg: float = 200.0    # largest single-joint travel of one move_joints call
    max_ik_step_joint_deg: float = 15.0  # IK branch-flip detector between samples for J1-J3 (run_cartesian_jog: 15)
    max_ik_step_wrist_deg: float = 5.0   # same for J4-J6: wrist swings near the singularity are the dangerous ones
    wrist_fine_j5_deg: float = 15.0      # |J5| (mod 180) below this: sample 3x finer
    sample_step_mm: float = 10.0         # straight legs are IK- and collision-checked every this many mm
    sample_step_deg: float = 5.0
    joint_sample_deg: float = 5.0        # joint moves are FK/collision-checked every this many degrees
    # Workspace box of the TCP (Tool0 flange) in EACH ARM'S OWN BASE frame, mm (both arms stand at
    # y ~ 0 of their own base and work toward -y; photo poses are (+-300, -160, 535)).
    box_x: tuple[float, float] = (-560.0, 560.0)
    box_y: tuple[float, float] = (-860.0, -100.0)
    box_z: tuple[float, float] = (80.0, 650.0)
    max_radius_mm: float = 650.0         # horizontal distance of the TCP from the arm's base axis
    # Clearances (mm).
    table_z_world: float = 60.18         # real controller Z of the white platform (240.18 cw - 180)
    table_clearance_mm: float = 15.0     # arm capsule surface above the table (as run_beaker_lift: 15)
    payload_table_clearance_mm: float = 3.0   # a held object's capsule above the table (a rod may stand in a tube near the bottom)
    scene_clearance_mm: float = 12.0     # to registered obstacles (run_beaker_lift PAN_CLEAR 12)
    min_obstacle_clearance_mm: float = 5.0   # floor for an obstacle's own clearance_mm (a MEASURED obstacle may ask for less than 12)
    arm_clearance_mm: float = 30.0       # between the two arms (run_beaker_lift: 30)
    # Joints (deg). J5 near 0/180 is the wrist singularity.
    j5_margin_deg: float = 5.0           # run_cartesian_jog WRIST_MARGIN_DEG
    max_elbow_deg: float = 130.0         # |J3|, handoff_plan default
    joint_limits: tuple[tuple[float, float], ...] = ((-355, 355), (-170, 170), (-150, 150), (-355, 355), (-355, 355), (-355, 355))
    # Arrival
    arrival_tol_mm: float = 3.0
    stop_file: str = "STOP"              # any file with this name in the server run root blocks all motion
    allow_gripper_when_stopped: bool = False

    @classmethod
    def from_json(cls, path: str | Path | None) -> "Limits":
        out = cls()
        if path is None:
            return out
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown limit keys {unknown}")
        for k, v in data.items():
            setattr(out, k, tuple(map(tuple, v)) if k == "joint_limits" else (tuple(v) if isinstance(v, list) else v))
        return out

    def to_json(self) -> dict:
        return json.loads(json.dumps(asdict(self)))
