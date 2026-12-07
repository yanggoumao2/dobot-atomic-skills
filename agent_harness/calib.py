"""Calibration loading (server side). Reuses the demo's loaders; nothing here is re-calibrated.

* Top camera: ``vision_pick.cup_locate.load_camera`` over the session ``DEFAULT_SESSION``
  (calibration-data/cal-20261103-153131-49df4d: intrinsics for 1280x720 + per-arm extrinsics
  T_base_camera in the "cw" Z convention), with the bump correction of
  ``chem_demo.camera_drift.load_corrected_camera`` (chem_demo/camera_correction.json).
  The right-arm extrinsics become ``T_world_top`` (Tz(-180) applied, see frames.py).
* Left arm in the right base: ``T_right_left = T_base_cam(right) @ inv(T_base_cam(left))`` exactly as
  ``chem_demo.locate.main`` computes it, then converted from cw to real Z.
* Wrist hand-eye: ``calibration-data/chem-demo/wrist-calibration/<arm>_wrist.json`` (T_flange_camera,
  K), the file ``chem_demo.wrist_runtime.load_calibration`` reads. It is ABSENT in the checkout this
  was written in (only rejected/stationary captures exist), so wrist ``T_world_cam`` is reported as
  None until the file exists on the workstation; fake mode uses the simulator's mount instead.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import frames as F

ROOT = Path(__file__).resolve().parents[1]
WRIST_DIR = ROOT / "calibration-data" / "chem-demo" / "wrist-calibration"
TOP_SIZE = (1280, 720)


@dataclass
class Calibration:
    top_K: np.ndarray
    top_dist: np.ndarray
    T_world_top: np.ndarray            # real Z
    T_world_left: np.ndarray           # right <- left, real Z
    wrist: dict[str, dict | None] = field(default_factory=dict)   # arm -> {"T_flange_tip_cam", "K"} | None
    notes: list[str] = field(default_factory=list)
    source: str = ""

    def T_world_base(self, arm: str) -> np.ndarray:
        if arm == "right":
            return np.eye(4)
        if arm == "left":
            return self.T_world_left
        raise ValueError(f"unknown arm {arm!r}")

    def wrist_T_world_cam(self, arm: str, flange_pose_base: list[float]) -> np.ndarray | None:
        """T_world_camera for a wrist D405 with the flange at ``flange_pose_base`` (own base, controller pose).

        The hand-eye puts its origin at the closed fingertips, ``FINGERTIP_FROM_FLANGE_MM`` along tool Z
        from the flange, hence the Tz(+180) between flange and hand-eye. For a tool pointing down this
        equals the cw convention minus 180 mm Z."""
        he = self.wrist.get(arm)
        if not he:
            return None
        P = F.pose_to_matrix(flange_pose_base[:3], flange_pose_base[3:])
        return self.T_world_base(arm) @ P @ F.translate_z(F.FINGERTIP_FROM_FLANGE_MM) @ he["T_flange_tip_cam"]

    @classmethod
    def load(cls, session: Path | None = None) -> "Calibration":
        import sys
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from chem_demo.camera_drift import load_corrected_camera
        from vision_pick.cup_locate import DEFAULT_SESSION
        session = Path(session) if session else DEFAULT_SESSION
        right, left = load_corrected_camera(session, "right"), load_corrected_camera(session, "left")
        T_rl_cw = right.T_base_camera @ np.linalg.inv(left.T_base_camera)
        wrist: dict[str, dict | None] = {}
        notes = [f"top camera + left/right transform from {session}"]
        for arm in ("left", "right"):
            path = WRIST_DIR / f"{arm}_wrist.json"
            if path.exists():
                rec = json.loads(path.read_text(encoding="utf-8"))
                wrist[arm] = {"T_flange_tip_cam": np.array(rec["T_flange_camera"], float), "K": np.array(rec["K"], float)}
                notes.append(f"{arm} wrist hand-eye from {path}")
            else:
                wrist[arm] = None
                notes.append(f"{arm} wrist hand-eye file missing ({path}): wrist T_world_cam unavailable")
        return cls(right.K.copy(), np.asarray(right.D, float).reshape(-1), F.translate_z(-F.FINGERTIP_FROM_FLANGE_MM) @ right.T_base_camera,
                   F.cw_to_real_transform(T_rl_cw), wrist, notes, str(session))

    @classmethod
    def synthetic(cls) -> "Calibration":
        """Documented approximate numbers (no files): left base at (16, -1062, -3) mm, yaw -178.6 deg;
        a top camera 1 m above the platform looking straight down. For tests and fake mode without data."""
        T_lr = F.pose_to_matrix([16.0, -1062.0, -3.0], [0.0, 0.0, -178.6])
        R = np.diag([1.0, -1.0, -1.0])             # looking down; image x = world x
        T_top = np.eye(4)
        T_top[:3, :3] = R
        T_top[:3, 3] = [-150.0, -420.0, 1000.0]
        K = np.array([[900.0, 0, 640.0], [0, 900.0, 360.0], [0, 0, 1.0]])
        sim = F.pose_to_matrix([4.0, 95.0, -230.0], [0, 0, 0])
        he = {"T_flange_tip_cam": sim, "K": np.array([[652.5, 0, 640.0], [0, 652.5, 360.0], [0, 0, 1.0]])}
        return cls(K, np.zeros(5), T_top, T_lr, {"left": he, "right": he}, ["synthetic calibration (no files)"], "synthetic")

    def describe(self) -> dict:
        return {"source": self.source, "notes": self.notes,
                "T_world_left": self.T_world_left.tolist(),
                "T_world_left_xyz_rpy": [F.matrix_to_pose(self.T_world_left)[0], F.matrix_to_pose(self.T_world_left)[1]],
                "top_K": self.top_K.tolist(), "top_dist": self.top_dist.tolist(),
                "wrist_handeye_available": {a: bool(v) for a, v in self.wrist.items()}}
