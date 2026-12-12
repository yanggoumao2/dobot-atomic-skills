"""Static and agent-registered scene geometry for collision checks (world = right-base frame, real Z).

Static furniture comes from numbers the demo already uses:
  * table plane: Limits.table_z_world (chem_demo.gripper_geometry.table_z_real("right"));
  * balances: radius 110 mm (chem_demo.run_pour.PAN_RADIUS_MM), pan surface 340 cw -> 160 real Z,
    positions from the 2026-12-01 top-camera locate report (precheck-20261201/.../locate.json);
  * tube rack: radius 90, 110 mm tall + 60 for tubes/dropper (run_pour.RACK_*, run_beaker_lift.Scene);
  * far partition: left-base X = -260 in run_beaker_lift.FAR_WALL_X_LEFT, i.e. world X ~ +276
    (x_world = 16 - x_left); used as the half-space x_world <= 276.
Vessels (beakers, bottle) are NOT in the default scene: the agent grasps them. Register what it
must avoid with ``set_obstacles``; objects it will touch can name the links allowed to touch them
(``allow_links``, e.g. ["fingers", "gripper"]). A MEASURED obstacle may carry its own ``clearance_mm``
(not below Limits.min_obstacle_clearance_mm); the defaults keep Limits.scene_clearance_mm.
A held payload inside the footprint of an obstacle that allows the payload (a rod standing in its tube
in the rack) is not checked against the table there: it rests on that container's floor.

All balance/rack positions are ESTIMATES of one bench layout; refresh them from perception.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Sequence

import numpy as np

from .limits import Limits

PAN_RADIUS_MM = 110.0
PAN_TOP_Z = 340.0 - 180.0
RACK_RADIUS_MM, RACK_HEIGHT_MM, RACK_ABOVE_MM = 90.0, 110.0, 60.0
FAR_WALL_X_WORLD = 276.0


@dataclass
class Cylinder:
    name: str
    x: float
    y: float
    radius: float
    z_bottom: float
    z_top: float
    allow_links: tuple[str, ...] = ()
    source: str = "agent"
    clearance_mm: float | None = None      # None = Limits.scene_clearance_mm

    @staticmethod
    def parse(d: dict[str, Any]) -> "Cylinder":
        try:
            clearance = d.get("clearance_mm")
            c = Cylinder(str(d["name"]), float(d["x"]), float(d["y"]), float(d["radius"]), float(d["z_bottom"]),
                         float(d["z_top"]), tuple(str(s) for s in d.get("allow_links", ())), "agent",
                         None if clearance is None else float(clearance))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"obstacle needs name, x, y, radius, z_bottom, z_top (numbers): {error}") from None
        if not all(math.isfinite(v) for v in (c.x, c.y, c.radius, c.z_bottom, c.z_top)) or c.radius <= 0 or c.z_top <= c.z_bottom:
            raise ValueError(f"obstacle {c.name}: need finite numbers, radius > 0 and z_top > z_bottom")
        if c.clearance_mm is not None and not math.isfinite(c.clearance_mm):
            raise ValueError(f"obstacle {c.name}: clearance_mm must be a finite number")
        return c


@dataclass
class Collision:
    link: str
    obstacle: str
    detail: str
    point: list[float]

    def text(self) -> str:
        return f"{self.link} hits {self.obstacle} ({self.detail}) near {[round(v) for v in self.point]}"


def default_furniture() -> list[Cylinder]:
    return [Cylinder("right_balance", 55.0, -279.0, PAN_RADIUS_MM, -1e3, PAN_TOP_Z, source="locate 2026-12-01 (estimate)"),
            Cylinder("left_balance", 33.0, -668.0, PAN_RADIUS_MM, -1e3, PAN_TOP_Z, source="locate 2026-12-01 (estimate)"),
            Cylinder("rack", -327.0, -260.0, RACK_RADIUS_MM, -1e3, 60.18 + RACK_HEIGHT_MM + RACK_ABOVE_MM,
                     source="locate 2026-12-01 (estimate)")]


class Scene:
    def __init__(self, limits: Limits):
        self.limits = limits
        self.static = default_furniture()
        self.dynamic: list[Cylinder] = []

    def set_dynamic(self, items: Sequence[dict[str, Any]]) -> list[dict]:
        """Replace the agent's obstacles. An entry named like a static item (``rack``, ``left_balance``, ``right_balance``)
        REPLACES that item, e.g. a measured rack, or the rack with ``allow_links=["payload"]`` while pulling a rod out of it.
        Several entries may share a static name prefix (``rack``, ``rack_2``...). ``set_obstacles([])`` restores the defaults."""
        parsed = [Cylinder.parse(d) for d in items]
        floor = self.limits.min_obstacle_clearance_mm
        for c in parsed:
            if c.clearance_mm is not None and c.clearance_mm < floor:
                raise ValueError(f"obstacle {c.name}: clearance_mm {c.clearance_mm:g} is below the floor {floor:g} mm")
        names = [c.name for c in parsed]
        if len(set(names)) != len(names):
            raise ValueError("obstacle names must be unique")
        self.dynamic = parsed
        return self.describe()["obstacles"]

    def _active(self) -> list[Cylinder]:
        replaced = {c.name for c in self.dynamic}
        return [c for c in self.static if c.name not in replaced] + self.dynamic

    def describe(self) -> dict:
        return {"frame": "world = right-arm base, mm, real controller Z",
                "table_z": self.limits.table_z_world,
                "far_partition": f"x_world <= {FAR_WALL_X_WORLD}",
                "obstacles": [asdict(c) | {"allow_links": list(c.allow_links)} for c in self._active()],
                "replaced_static": sorted({c.name for c in self.dynamic} & {c.name for c in self.static})}

    # ------------------------------------------------------------------ checks
    @staticmethod
    def _samples(a: np.ndarray, b: np.ndarray, step: float = 8.0) -> np.ndarray:
        n = max(2, int(np.linalg.norm(b - a) / step) + 1)
        return a + (b - a) * np.linspace(0.0, 1.0, n)[:, None]

    def check(self, caps_world: Sequence[tuple[np.ndarray, np.ndarray, float, str]]) -> Collision | None:
        """Capsules (a, b, radius, name), world frame. The 'base' capsule is not checked (bolted down)."""
        L = self.limits
        for a, b, r, name in caps_world:
            if name == "base":
                continue
            P = self._samples(a, b)
            low = P[:, 2] - r
            need = L.payload_table_clearance_mm if name == "payload" else L.table_clearance_mm   # a held rod may stand in its tube
            short = low < L.table_z_world + need
            if name == "payload":
                # Inside the footprint of a container the payload is allowed into (a rod in its tube in the rack) the payload
                # rests on that container's floor; the container itself already stands between it and the table.
                for c in self._active():
                    if "payload" in c.allow_links:
                        short &= np.hypot(P[:, 0] - c.x, P[:, 1] - c.y) >= c.radius
            if np.any(short):
                i = int(np.argmin(np.where(short, low, np.inf)))
                return Collision(name, "table", f"{low[i] - L.table_z_world:.0f} mm above table, need >= {need:.0f}", P[i].tolist())
            far = P[:, 0] + r - (FAR_WALL_X_WORLD - L.scene_clearance_mm)
            if np.any(far > 0):
                i = int(np.argmax(far))
                return Collision(name, "far_partition", f"x {P[i, 0]:.0f} + r {r:.0f} beyond {FAR_WALL_X_WORLD - L.scene_clearance_mm:.0f}", P[i].tolist())
            for c in self._active():
                if name in c.allow_links:
                    continue
                m = L.scene_clearance_mm if c.clearance_mm is None else c.clearance_mm
                horiz = np.hypot(P[:, 0] - c.x, P[:, 1] - c.y)
                hit = (horiz < c.radius + r + m) & (P[:, 2] - r < c.z_top + m) & (P[:, 2] + r > c.z_bottom - m)
                if np.any(hit):
                    i = int(np.argmax(hit))
                    return Collision(name, c.name, f"horizontal {horiz[i]:.0f} < {c.radius + r + m:.0f}, capsule bottom z {P[i, 2] - r:.0f} "
                                                   f"< top {c.z_top:.0f} + clearance {m:.0f}", P[i].tolist())
        return None

    def check_arms(self, caps_a: Sequence[tuple], caps_b: Sequence[tuple]) -> Collision | None:
        """Capsules of the moving arm against the other arm's (both in world frame)."""
        margin = self.limits.arm_clearance_mm
        for a, b, r, name in caps_a:
            if name == "base":
                continue
            for c, d, r2, name2 in caps_b:
                if name2 == "base":
                    continue
                dist = segment_distance(a, b, c, d)
                if dist < r + r2 + margin:
                    return Collision(name, f"other_arm.{name2}", f"gap {dist - r - r2:.0f} mm < {margin:.0f}", ((a + b) / 2).tolist())
        return None


def segment_distance(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
    """Minimum distance between segments p1-q1 and p2-q2 (Ericson, Real-Time Collision Detection)."""
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a, e, f = float(d1 @ d1), float(d2 @ d2), float(d2 @ r)
    eps = 1e-9
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s, t = 0.0, min(1.0, max(0.0, f / e))
    else:
        c = float(d1 @ r)
        if e <= eps:
            s, t = min(1.0, max(0.0, -c / a)), 0.0
        else:
            b = float(d1 @ d2)
            denom = a * e - b * b
            s = min(1.0, max(0.0, (b * f - c * e) / denom)) if denom > eps else 0.0
            t = (b * s + f) / e
            if t < 0.0:
                t, s = 0.0, min(1.0, max(0.0, -c / a))
            elif t > 1.0:
                t, s = 1.0, min(1.0, max(0.0, (b - c) / a))
    return float(np.linalg.norm((p1 + d1 * s) - (p2 + d2 * t)))
