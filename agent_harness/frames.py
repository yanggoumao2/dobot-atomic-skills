"""Frame conventions and pose maths shared by the SDK client and the server (numpy only).

World frame
-----------
One world frame for the whole bench: the RIGHT arm's base frame, in the controller's own
convention. Lengths are mm, angles degrees. A pose is ``xyz`` (mm) plus ``rpy = [rx, ry, rz]``
(degrees) with ``R = Rz(rz) @ Ry(ry) @ Rx(rx)`` (the Dobot controller's convention; at |ry| = 90
only rx - rz is defined and the free degree is reported in rz with rx = 0).

Z is *real* controller Z: the Tool0 (flange) position, not the fingertip-origin ("cw") convention
used by the older top-camera and wrist hand-eye calibrations (cw = real + 180 mm in Z, see
chem_demo/gripper_geometry.py). The camera extrinsics returned by the server are already
converted, so a world point computed from them is a real controller coordinate.

The LEFT arm's own base frame is related to the world by ``T_world_left`` (right <- left, 4x4),
calibrated through the top camera: approx. translation (+16, -1062, -3) mm and yaw -178.6 deg.
``get_state`` reports TCP poses in both frames; every motion command takes WORLD poses for both
arms and converts internally.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

FINGERTIP_FROM_FLANGE_MM = 180.0  # same value as chem_demo.gripper_geometry (flange -> closed tips)


def rot_from_rpy(rpy: Sequence[float]) -> np.ndarray:
    rx, ry, rz = (math.radians(float(v)) for v in rpy)
    cr, sr, cp, sp, cy, sy = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def rpy_from_rot(R: np.ndarray) -> list[float]:
    R = np.asarray(R, float)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(R[2, 0]) < 1.0 - 1e-12:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = 0.0, math.atan2(-R[0, 1], R[1, 1])
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def pose_to_matrix(xyz: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rot_from_rpy(rpy)
    T[:3, 3] = [float(v) for v in xyz]
    return T


def matrix_to_pose(T: np.ndarray) -> tuple[list[float], list[float]]:
    return [float(v) for v in T[:3, 3]], rpy_from_rot(T[:3, :3])


def invert(T: np.ndarray) -> np.ndarray:
    R, t = T[:3, :3], T[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def translate_z(dz: float) -> np.ndarray:
    T = np.eye(4)
    T[2, 3] = dz
    return T


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, float)
    return pts @ T[:3, :3].T + T[:3, 3]


def rotation_angle_deg(R: np.ndarray) -> float:
    c = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0))
    return math.degrees(math.acos(c))


def rot_axis_angle(R: np.ndarray) -> tuple[np.ndarray, float]:
    """Axis (unit) and angle (rad, 0..pi) of a rotation matrix."""
    angle = math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) / 2.0)))
    if angle < 1e-9:
        return np.array([0.0, 0.0, 1.0]), 0.0
    if math.pi - angle < 1e-6:
        k = np.sqrt(np.maximum((np.diag(R) + 1.0) / 2.0, 0.0))
        i = int(np.argmax(k))
        axis = (R[:, i] + np.eye(3)[:, i]) / 2.0
        return axis / np.linalg.norm(axis), angle
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return w / (2.0 * math.sin(angle)), angle


def rot_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    k = np.asarray(axis, float)
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + math.sin(angle) * K + (1.0 - math.cos(angle)) * (K @ K)


def interpolate_pose(T0: np.ndarray, T1: np.ndarray, t: float) -> np.ndarray:
    """Straight line in position, constant-axis rotation (what a Cartesian MovL does)."""
    axis, angle = rot_axis_angle(T0[:3, :3].T @ T1[:3, :3])
    out = np.eye(4)
    out[:3, :3] = T0[:3, :3] @ rot_from_axis_angle(axis, angle * t)
    out[:3, 3] = T0[:3, 3] + (T1[:3, 3] - T0[:3, 3]) * t
    return out


def pose_delta(T0: np.ndarray, T1: np.ndarray) -> tuple[float, float]:
    """(translation mm, rotation deg) between two poses."""
    return float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])), rotation_angle_deg(T0[:3, :3].T @ T1[:3, :3])


# ----------------------------------------------------------------------------- left <-> world

def pose_base_to_world(T_world_base: np.ndarray, xyz: Sequence[float], rpy: Sequence[float]) -> tuple[list[float], list[float]]:
    return matrix_to_pose(T_world_base @ pose_to_matrix(xyz, rpy))


def pose_world_to_base(T_world_base: np.ndarray, xyz: Sequence[float], rpy: Sequence[float]) -> tuple[list[float], list[float]]:
    return matrix_to_pose(invert(T_world_base) @ pose_to_matrix(xyz, rpy))


def cw_to_real_transform(T_cw: np.ndarray) -> np.ndarray:
    """A transform between two frames that both use the fingertip ("cw") Z convention, expressed
    between the real controller frames: Tz(-L) @ T @ Tz(+L)."""
    return translate_z(-FINGERTIP_FROM_FLANGE_MM) @ T_cw @ translate_z(FINGERTIP_FROM_FLANGE_MM)


# ----------------------------------------------------------------------------- pinhole + depth

def undistort_normalized(pixels: np.ndarray, K: np.ndarray, dist: Sequence[float] | None, iterations: int = 12) -> np.ndarray:
    """Pixels (N,2) -> normalized image coordinates (N,2), removing OpenCV plumb-bob distortion
    (k1, k2, p1, p2, k3) by fixed-point iteration. ``dist`` empty / zeros = already undistorted."""
    pixels = np.asarray(pixels, float).reshape(-1, 2)
    x = (pixels[:, 0] - K[0, 2]) / K[0, 0]
    y = (pixels[:, 1] - K[1, 2]) / K[1, 1]
    d = np.zeros(5)
    if dist is not None and len(dist):
        d[:min(5, len(dist))] = np.asarray(dist, float).reshape(-1)[:5]
    if not np.any(d):
        return np.column_stack([x, y])
    k1, k2, p1, p2, k3 = d
    x0, y0 = x.copy(), y.copy()
    for _ in range(iterations):
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        dx = 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
        dy = p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
        x = (x0 - dx) / radial
        y = (y0 - dy) / radial
    return np.column_stack([x, y])


def backproject_depth(pixels: np.ndarray, depth_mm: np.ndarray, K: np.ndarray, dist: Sequence[float] | None) -> np.ndarray:
    """Camera-frame points (N,3), mm, for pixels (u, v) with z-depth ``depth_mm`` (N,)."""
    n = undistort_normalized(pixels, K, dist)
    z = np.asarray(depth_mm, float).reshape(-1)
    return np.column_stack([n[:, 0] * z, n[:, 1] * z, z])


def ray_plane_world(u: float, v: float, K: np.ndarray, dist: Sequence[float] | None, T_world_cam: np.ndarray, z_world: float) -> np.ndarray | None:
    """Intersection of the pixel's ray with the horizontal plane Z = z_world (None if parallel/behind)."""
    n = undistort_normalized(np.array([[u, v]]), K, dist)[0]
    d = T_world_cam[:3, :3] @ np.array([n[0], n[1], 1.0])
    c = T_world_cam[:3, 3]
    if abs(d[2]) < 1e-9:
        return None
    s = (z_world - c[2]) / d[2]
    return c + s * d if s > 0 else None
