"""Offline check of the top D405 depth against the known table plane (no hardware).

For each recorded top frame (1280x720 colour + depth .npy, already rotated like the live capture) it compares measured depth with
the depth the calibrated camera predicts for the table plane Z = 60.18, fits a scale (measured -> true) on table pixels, and
reports the table Z before/after the scale and the residual spread. Usage:
    python -m agent_harness.depth_check DEPTH.npy [DEPTH.npy ...]
"""
from __future__ import annotations

import json
import sys

import numpy as np

from agent_harness import frames as F
from agent_harness.calib import Calibration

TABLE_Z = 60.18


def expected_table_depth(calib: Calibration, w: int, h: int) -> np.ndarray:
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    n = F.undistort_normalized(np.column_stack([uu.ravel(), vv.ravel()]).astype(float), calib.top_K, calib.top_dist)
    T = calib.T_world_top
    d_world = np.column_stack([n, np.ones(len(n))]) @ T[:3, :3].T
    s = (TABLE_Z - T[2, 3]) / d_world[:, 2]
    return np.where(s > 0, s, 0.0).reshape(h, w)


def world_z(calib: Calibration, depth: np.ndarray) -> np.ndarray:
    h, w = depth.shape
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    n = F.undistort_normalized(np.column_stack([uu.ravel(), vv.ravel()]).astype(float), calib.top_K, calib.top_dist)
    pc = np.column_stack([n * depth.ravel()[:, None], depth.ravel()])
    pw = pc @ calib.T_world_top[:3, :3].T + calib.T_world_top[:3, 3]
    return pw[:, 2].reshape(h, w)


def fit_scale(calib: Calibration, depth: np.ndarray, model: str = "affine") -> dict:
    """Fit true/measured depth ratio on table pixels: "scale" = one number, "affine" = a + b*u + c*v (tilt/gradient)."""
    h, w = depth.shape
    exp = expected_table_depth(calib, w, h)
    valid = (depth > 100) & (exp > 100)
    ratio = np.where(valid, exp / np.where(depth > 0, depth, 1), np.nan)
    med = np.nanmedian(ratio)
    table = valid & (np.abs(ratio - med) < 0.03)
    uu, vv = np.meshgrid(np.arange(w) / w, np.arange(h) / h)
    coef = np.array([med, 0.0, 0.0])
    for tol in (0.02, 0.012, 0.008):
        if model == "affine":
            A = np.column_stack([np.ones(table.sum()), uu[table], vv[table]])
            coef, *_ = np.linalg.lstsq(A, ratio[table], rcond=None)
        else:
            coef = np.array([float(np.median(ratio[table])), 0.0, 0.0])
        pred = coef[0] + coef[1] * uu + coef[2] * vv
        table = valid & (np.abs(ratio - pred) < tol)
    corr = coef[0] + coef[1] * uu + coef[2] * vv
    z0 = world_z(calib, depth)
    z1 = world_z(calib, depth * corr)
    return {"model": model, "coef": [round(float(c), 5) for c in coef], "table_pixels": int(table.sum()),
            "table_z_raw_median": round(float(np.median(z0[table])), 1),
            "table_z_corrected_median": round(float(np.median(z1[table])), 1),
            "table_z_corrected_p5_p95": [round(float(np.percentile(z1[table], q)), 1) for q in (5, 95)],
            "correction_range": [round(float(corr[valid].min()), 4), round(float(corr[valid].max()), 4)]}


def main(argv: list[str]) -> int:
    calib = Calibration.load(None)
    for path in argv:
        depth = np.load(path).astype(np.float32)
        out = {"file": path, "shape": list(depth.shape)}
        for model in ("scale", "affine"):
            print(json.dumps({**out, **fit_scale(calib, depth, model)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
