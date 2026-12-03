"""Right arm picks the dropper (bulb wrapped in blue paper) out of its tube in the rack and lifts it,
tool straight down the whole time. No teaching.

Sequence from the photo pose (both arms there, disabled):
  1. coarse: top-camera frame -> blue blob near the rack -> bulb XY (right base, ~1 cm).
  2. hover: fingertips ``--hover`` mm above the table over that point.
  3. refine (closed loop): right-wrist colour + depth -> blue blob -> 3D points of the bulb ->
     bulb top Z and axis XY -> move over it; repeat, then the same ``--pre-clear`` mm above the bulb.
  4. grasp: jaws pre-closed to bulb + 2 x ``--jaw-margin``, straight down until the fingertips are
     ``--grip-depth`` mm below the bulb top, close to bulb - ``--squeeze``.
  5. lift ``--lift`` mm straight up (tool stays vertical), check with the wrist camera that the bulb
     came along, take wrist / top / front frames, disable with the dropper held (brakes hold it).
``--put-back`` lowers it back into its tube, opens, rises and returns to the photo pose.

Coordinates: controller poses (Tool0 = flange, right base). The top-camera calibration and the
right-wrist hand-eye use the fingertip convention (see gripper_geometry): with the tool straight
down, the flange Z read from the controller is the fingertip height in those frames, so a vision
point at Z is reached by commanding the flange to Z (table: 240.18).

    C:/software/anaconda3/envs/dobot-xtrainer/python.exe -X utf8 -m chem_demo.run_dropper --preflight
    ... --live --until look      (move over the bulb, look, back to the photo pose; no grasp)
    ... --live                   (grasp and lift; ends holding the dropper, arm disabled)
    ... --put-back               (put the held dropper back into its tube, photo pose)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from chem_demo.wrist_geometry import backproject, pose_matrix, transform
from chem_demo.wrist_runtime import ROOT, TABLE_Z, camera_serial, platform_height

DATA = ROOT / "calibration-data" / "chem-demo" / "dropper"
RIGHT_MODEL = (ROOT / "calibration-data" / "chem-demo" / "wrist-board" /
               "right-20261121_155150-recovery-20261121_161320_332390" / "checker_multiview_validation.json")
TABLE = TABLE_Z["right"]
PRIOR_BULB_MAX_MM = 25.0          # an earlier run's tube centre is used only this close to the bulb seen now
ASSUMED_BULB_TOP = 163.0          # above the table, until the wrist measures it (wrist depth 11-25 00:58)
BLUE_LO, BLUE_HI = (85, 45, 40), (125, 255, 255)   # OpenCV HSV; blue paper (pale in the top view)
BLUE_PALE_LO = (88, 20, 60)       # fallback near the expected bulb only (paper over the orange rack)
PALE_WINDOW_PX = 70
BULB_Z_GATE = 40.0                # a bulb candidate must be within this of the expected bulb-top height
DRIP_STEP_CODE = 2                # each drip squeezes 2 more codes (0.7 mm); no release in between, so
DRIP_MIN_CODE = 13                # no air is drawn back in at the tip (Kunyu 11-25 17:17)
PRIOR_TOL_MM = 6.0                # tube centre may shift this much between runs (seen: ~3 mm). The prior
                                  # stays the run-start value: chaining measurements let it drift 10 mm (17:03)
SUCK_CODE = 26                    # squeezed bulb stalls the jaws at ~14 (5.0 mm). 20 (7.2 mm) drew too little
                                  # water (Kunyu 11-25 17:09); 26 = 9.3 mm
TUBE_MOUTH_ABOVE_TABLE = 115.0    # 50 ml tube mouth, wrist depth 11-25 00:58
TIP_ABOVE_TABLE_IN_TUBE = 3.0     # dropper tip rests in the conical bottom: assume it nearly touches the table
TUBE_RIM_RADIUS = 14.3            # 50 ml tube mouth seen by the wrist (free fits 11-25: 14.0-15.0)
JAW_OPEN_MM = 91.6                # 255 = fully open; 180 held the 64 mm bottle -> linear, 0.359 mm/code
MM_PER_CODE = JAW_OPEN_MM / 255.0
GRIPPER_OPEN = 255
TOOL_DOWN_TOL_DEG = 0.6


def log_line(text: str) -> None:
    print(text, flush=True)


# ---------------------------------------------------------------------------------------- vision
def blue_mask(color: np.ndarray, min_area: int = 12, lo: Sequence[int] = BLUE_LO) -> np.ndarray:
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, tuple(lo), BLUE_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = np.zeros_like(mask)
    for i in range(1, count):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            keep[labels == i] = 255
    return keep


RACK_ORANGE_LO, RACK_ORANGE_HI = (3, 120, 120), (22, 255, 255)   # OpenCV HSV, the orange tube rack
RACK_MARGIN_PX = 60          # blue tops stand above the rack and lean out of its outline a little
ITEM_HEIGHT_RANGE = (100.0, 320.0)   # dropper bulb / rod connector top above the table (mm)


def rack_region(color: np.ndarray) -> np.ndarray | None:
    """Pixels of the orange tube rack (largest orange blob) grown by RACK_MARGIN_PX; None if not seen."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, RACK_ORANGE_LO, RACK_ORANGE_HI)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 3000:
        return None
    pts = np.column_stack(np.nonzero(labels == i)[::-1]).astype(np.int32)
    region = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(region, cv2.convexHull(pts), 255)
    return cv2.dilate(region, np.ones((2 * RACK_MARGIN_PX + 1, 2 * RACK_MARGIN_PX + 1), np.uint8))


def top_rack_items(color: np.ndarray, depth: np.ndarray | None, camera: Any) -> dict[str, Any]:
    """Dropper bulb and glass-rod connector from one top RGB-D frame, without any stored position:
    blue blobs over the orange rack, each lifted to 3D with the top depth; the higher one is the rod
    connector, the lower one the dropper bulb (12-02 21:1x: 170 / 154 mm). Positions are coarse (the
    top view is ~25 mm off); the right wrist refines them."""
    region = rack_region(color)
    if region is None:
        return {"ok": False, "reason": "顶部图里没找到橙色试管架"}
    mask = blue_mask(color, min_area=30)
    count, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
    K = np.asarray(camera.K, float)
    T = np.asarray(camera.T_base_camera, float)
    found = []
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        u, v = (int(round(c)) for c in cents[i])
        if area > 900 or not region[v, u]:
            continue
        item = {"pixel": [float(cents[i][0]), float(cents[i][1])], "area": area}
        if depth is not None:
            vs, us = np.nonzero(labels == i)
            d = depth[vs, us].astype(float)
            ok = d > 0
            if ok.sum() >= 5:
                pts_c = (np.linalg.inv(K) @ np.vstack([us[ok], vs[ok], np.ones(ok.sum())])) * d[ok]
                pts = (T @ np.vstack([pts_c, np.ones(ok.sum())]))[:3].T
                item["top_above_table"] = float(np.percentile(pts[:, 2], 95)) - TABLE
        h = item.get("top_above_table")
        if h is None or not ITEM_HEIGHT_RANGE[0] <= h <= ITEM_HEIGHT_RANGE[1]:
            item["rejected"] = "no depth" if h is None else f"height {h:.0f} mm"
            found.append(item)
            continue
        xy = camera.ray_to_plane(item["pixel"], TABLE + h)[:2]
        item["xy"] = [float(xy[0]), float(xy[1])]
        found.append(item)
    good = sorted((f for f in found if "xy" in f), key=lambda f: f["top_above_table"])
    if len(good) < 2:
        return {"ok": False, "reason": f"试管架上方只认出 {len(good)} 个蓝色顶（要滴管捏头和玻璃棒接头两个）",
                "items": found}
    dropper, rod = good[0], good[-1]
    if rod["top_above_table"] - dropper["top_above_table"] < 8.0:
        return {"ok": False, "reason": "两个蓝色顶一样高，分不出滴管和玻璃棒", "items": found}
    return {"ok": True, "dropper": dropper, "rod": rod, "items": found}


RACK_EXIT_MARGIN_MM = 20.0   # the carried tip leaves the rack zone by this much before it may descend
BEAKER_RIM_RADII = tuple(float(r) for r in range(32, 41))   # 250 ml beaker rim seen from above (mm)
# The wrist rim fit may move the drip / stirring point at most this much. 12-02 22:28 a clean fit (270 deg,
# residual 0.6 mm, 740 inliers) put the rim centre 31 mm from the segmentation centre and the old 15 mm cap
# threw it away: the rod stirred against the wall. Projected onto the wrist image the fit sits exactly on
# the beaker and the segmentation centre on its near rim. More than this is another object, not the beaker.
BEAKER_FIX_MAX_MM = 45.0
BEAKER_FIT_MIN_ARC = 180.0   # a rim fit is trusted only with this much of the circle seen,
BEAKER_FIT_MAX_RESID = 1.5   # this tight (mm),
BEAKER_FIT_MIN_INLIERS = 300  # and this many rim points


def depth_points(depth: np.ndarray, camera: Any, mask: np.ndarray | None = None) -> np.ndarray:
    """Top depth pixels (optionally only under ``mask``) as right-base 3D points (mm)."""
    K = np.asarray(camera.K, float)
    T = np.asarray(camera.T_base_camera, float)
    valid = depth > 0 if mask is None else (depth > 0) & (mask > 0)
    vs, us = np.nonzero(valid)
    d = depth[vs, us].astype(float)
    pts_c = (np.linalg.inv(K) @ np.vstack([us, vs, np.ones(len(us))])) * d
    return (T @ np.vstack([pts_c, np.ones(len(us))]))[:3].T


def rack_zone(color: np.ndarray, depth: np.ndarray, camera: Any) -> list[list[float]] | None:
    """Footprint of the tube rack in the right base (convex hull of the orange pixels lifted with the
    top depth): no carried tip may come down inside it (12-02 21:18: the rod was dragged across it)."""
    hsv = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)
    mask = cv2.morphologyEx(cv2.inRange(hsv, RACK_ORANGE_LO, RACK_ORANGE_HI), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = depth_points(depth, camera, (labels == i).astype(np.uint8))
    pts = pts[(pts[:, 2] > TABLE - 10) & (pts[:, 2] < TABLE + 150)]
    if len(pts) < 50:
        return None
    hull = cv2.convexHull(pts[:, :2].astype(np.float32)).reshape(-1, 2)
    return [[round(float(x), 1), round(float(y), 1)] for x, y in hull]


def zone_distance(zone: Sequence[Sequence[float]], xy: Sequence[float]) -> float:
    """Signed distance (mm) from ``xy`` to the zone outline: > 0 inside, < 0 outside."""
    contour = np.asarray(zone, np.float32).reshape(-1, 1, 2)
    return float(cv2.pointPolygonTest(contour, (float(xy[0]), float(xy[1])), True))


def exit_point(start: Sequence[float], end: Sequence[float], zone: Sequence[Sequence[float]],
               margin: float = RACK_EXIT_MARGIN_MM, step: float = 2.0) -> list[float]:
    """First point on start -> end (tip xy) that is ``margin`` outside the zone; ``end`` if none is."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
    for k in range(n + 1):
        q = a + (b - a) * k / n
        if zone_distance(zone, q) <= -margin:
            return [float(q[0]), float(q[1])]
    return [float(b[0]), float(b[1])]


def beaker_rim_from_top(depth: np.ndarray, camera: Any, xy: Sequence[float], radius: float) -> float | None:
    """Rim height above the table from the top depth in the ring around the beaker axis (the glass rim
    reads; 12-02 21:2x: 96-98 mm where the segmentation box gave 80-82 mm for a 95 mm beaker)."""
    pts = depth_points(depth, camera)
    rr = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
    sel = (rr >= radius - 10.0) & (rr <= radius + 4.0) & (pts[:, 2] > TABLE + 20.0)
    if sel.sum() < 200:
        return None
    return float(np.percentile(pts[sel, 2], 97)) - TABLE


def grab_top_rgbd() -> tuple[np.ndarray, np.ndarray]:
    from chem_demo.cameras import TOP_ROTATE_180, grab_realsense
    color, depth, _ = grab_realsense(camera_serial("top"), width=848, height=480, depth=True)
    color = cv2.resize(color, (1280, 720), interpolation=cv2.INTER_LINEAR)
    depth = cv2.resize(depth.astype(np.float32), (1280, 720), interpolation=cv2.INTER_NEAREST)
    if TOP_ROTATE_180:
        color, depth = cv2.rotate(color, cv2.ROTATE_180), cv2.rotate(depth, cv2.ROTATE_180)
    return color, depth


def detect_rack_items(out_dir: Path) -> dict[str, Any]:
    """Top RGB-D frame now (arms at the photo pose) -> top_rack_items; saves the frame and an overlay."""
    from chem_demo.camera_drift import load_corrected_camera
    from vision_pick.cup_locate import DEFAULT_SESSION
    out_dir.mkdir(parents=True, exist_ok=True)
    color, depth = grab_top_rgbd()
    camera = load_corrected_camera(DEFAULT_SESSION, "right")
    found = top_rack_items(color, depth, camera)
    found["rack_zone"] = rack_zone(color, depth, camera)
    if found["rack_zone"] is None:
        found.update(ok=False, reason="顶部深度里没量出试管架范围")
    np.save(out_dir / "top_depth.npy", depth)
    view = color.copy()
    for f in found.get("items", []):
        x, y = (int(round(c)) for c in f["pixel"])
        tag = ("rod" if found.get("rod") is f else "dropper" if found.get("dropper") is f
               else f.get("rejected", "?"))
        cv2.circle(view, (x, y), 16, (255, 0, 255) if "xy" in f else (128, 128, 128), 2)
        cv2.putText(view, tag, (x + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
    cv2.imwrite(str(out_dir / "top_rack.png"), color)
    cv2.imwrite(str(out_dir / "top_rack_items.jpg"), view)
    (out_dir / "rack_items.json").write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    return found


def wrist_bulb(frame: dict, K: np.ndarray, T_base_camera: np.ndarray, expected: Sequence[float],
               search_mm: float = 70.0) -> dict[str, Any]:
    """Bulb from one wrist RGB-D frame: blue blob with valid depth nearest to ``expected`` (x, y, top z).
    If nothing qualifies, retry once with a paler threshold inside a window around ``expected``: the
    translucent paper over the orange rack reads grey-blue, S~30 (11-25 16:35)."""
    out = _wrist_bulb(frame, K, T_base_camera, expected, search_mm, blue_mask(frame["color"], min_area=40))
    if out.get("ok") or frame.get("depth") is None:
        return out
    u, v = _project(K, T_base_camera, np.array([list(expected)], float))[0]
    h, w = frame["color"].shape[:2]
    window = np.zeros((h, w), np.uint8)
    cv2.circle(window, (int(round(u)), int(round(v))), PALE_WINDOW_PX, 255, -1)
    pale = blue_mask(frame["color"], min_area=40, lo=BLUE_PALE_LO) & window
    second = _wrist_bulb(frame, K, T_base_camera, expected, search_mm, pale)
    if second.get("ok"):
        second["pale_threshold"] = True
        return second
    return out


def _wrist_bulb(frame: dict, K: np.ndarray, T_base_camera: np.ndarray, expected: Sequence[float],
                search_mm: float, mask: np.ndarray) -> dict[str, Any]:
    color, depth = frame["color"], frame.get("depth")
    if depth is None:
        return {"ok": False, "reason": "没有深度图"}
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i in range(1, count):
        vs, us = np.nonzero(labels == i)
        d = depth[vs, us].astype(float)
        ok = d > 0
        if ok.sum() < 25:
            continue
        pts = transform(T_base_camera, backproject(K, np.column_stack([us[ok], vs[ok]]).astype(float), d[ok]))
        z_top = float(np.percentile(pts[:, 2], 95))
        if abs(z_top - expected[2]) > BULB_Z_GATE:
            # the finger pads' felt reads bluish and sits right under the camera (11-25 16:58)
            continue
        lo, hi = np.percentile(pts[:, :2], 5, axis=0), np.percentile(pts[:, :2], 95, axis=0)
        centre = (lo + hi) / 2.0
        dist = math.dist([*centre, z_top], expected)
        candidates.append({"label": i, "xy": [float(centre[0]), float(centre[1])], "top_z": z_top,
                           "bottom_z": float(np.percentile(pts[:, 2], 5)), "extent_xy": (hi - lo).tolist(),
                           "pixels": int(len(vs)), "depth_points": int(ok.sum()), "dist": dist,
                           "pixel": [float(us.mean()), float(vs.mean())]})
    if not candidates:
        return {"ok": False, "reason": "腕部画面里没有带深度的蓝色块", "mask": mask}
    best = min(candidates, key=lambda c: c["dist"])
    if best["dist"] <= search_mm:
        # The paper is pale at the top: blue pixels miss part of the bulb. Use every depth point
        # near the blob axis for the top, and the ring around it for the tube rims.
        h, w = depth.shape
        vs, us = np.mgrid[0:h:2, 0:w:2]
        us, vs = us.reshape(-1), vs.reshape(-1)
        d = depth[vs, us].astype(float)
        ok = d > 0
        pts = transform(T_base_camera, backproject(K, np.column_stack([us[ok], vs[ok]]).astype(float), d[ok]))
        r = np.hypot(pts[:, 0] - best["xy"][0], pts[:, 1] - best["xy"][1])
        low = pts[:, 2] < expected[2] + BULB_Z_GATE       # nothing from the gripper above the bulb
        core = pts[(r < 9.0) & low]
        ring = pts[(r >= 14.0) & (r < 32.0) & low]
        if len(core) >= 20:
            best["top_z_blue"] = best["top_z"]
            best["xy_blue"] = list(best["xy"])
            best["top_z"] = float(np.percentile(core[:, 2], 97))
            upper = core[core[:, 2] > best["top_z"] - 15.0]
            if len(upper) >= 10:
                best["xy"] = [float(upper[:, 0].mean()), float(upper[:, 1].mean())]
        if len(ring) >= 50:
            best["rim_z"] = float(np.percentile(ring[:, 2], 97))
            best["ring_points"] = int(len(ring))
    if best["dist"] > search_mm:
        return {"ok": False, "reason": f"最近的蓝色块离预期 {best['dist']:.0f} mm > {search_mm:.0f}", "mask": mask,
                "candidates": [{k: v for k, v in c.items() if k != 'label'} for c in candidates]}
    best["mask_label"] = best.pop("label")
    best["mask"] = (labels == best["mask_label"]).astype(np.uint8)
    return {"ok": True, **best}


def tube_rim(depth: np.ndarray, K: np.ndarray, T_base_camera: np.ndarray, bulb_xy: Sequence[float],
             rim_z: float, search_mm: float = 45.0, seed: int = 0,
             prior: Sequence[float] | None = None, prior_tol: float = PRIOR_TOL_MM,
             radii: Sequence[float] | None = None, what: str = "管口") -> dict[str, Any]:
    """Circle of the tube mouth around the dropper: depth points at the rim height near the bulb, RANSAC
    circle of the known radius (50 ml tube; free fits on 11-25 gave 14.0-15.0 mm). The radius is fixed
    because a leaning dropper hides part of the rim and a free fit on that arc shrinks (16:41: 12.0 mm).
    The dropper tip rests in the conical bottom, so the centre is where the bulb must go for the
    dropper to stand vertical."""
    h, w = depth.shape
    vs, us = np.mgrid[0:h, 0:w]
    us, vs, z = us.reshape(-1), vs.reshape(-1), depth.reshape(-1).astype(float)
    ok = z > 0
    pts = transform(T_base_camera, backproject(K, np.column_stack([us[ok], vs[ok]]).astype(float), z[ok]))
    sel = (np.abs(pts[:, 2] - rim_z) < 4.0) & (np.hypot(pts[:, 0] - bulb_xy[0], pts[:, 1] - bulb_xy[1]) < search_mm)
    xy = pts[sel, :2]
    if len(xy) < 60:
        return {"ok": False, "reason": f"管口高度附近深度点太少（{len(xy)}）"}
    rng = np.random.default_rng(seed)
    best, best_c, R = None, None, TUBE_RIM_RADIUS
    for radius in (radii or (TUBE_RIM_RADIUS,)):
        for _ in range(600):
            a, b = xy[rng.choice(len(xy), 2, replace=False)]
            d = math.dist(a, b)
            if not 4.0 < d < 2 * radius:
                continue
            mid, half = (a + b) / 2, math.sqrt(radius * radius - (d / 2) ** 2)
            n = np.array([-(b - a)[1], (b - a)[0]]) / d
            for c in (mid + half * n, mid - half * n):
                if prior is not None and math.dist(c, prior) > prior_tol:
                    continue   # the dropper's own tube does not move; neighbours/lying tubes also give circles
                inl = np.abs(np.hypot(xy[:, 0] - c[0], xy[:, 1] - c[1]) - radius) < 1.2
                if best is None or inl.sum() > best.sum():
                    best, best_c, R = inl, c, radius
    if best is None or best.sum() < max(60, 0.3 * len(xy)):
        return {"ok": False, "reason": f"{what}圆拟合内点不足（{0 if best is None else int(best.sum())}/{len(xy)}）"}
    c = np.array(best_c, float)
    for _ in range(10):   # fixed-radius least squares on the inliers
        q = xy[best] - c
        r = np.hypot(q[:, 0], q[:, 1])
        J = -q / r[:, None]
        c = c - np.linalg.lstsq(J, r - R, rcond=None)[0]
    q = xy[best] - c
    residual = float(np.abs(np.hypot(q[:, 0], q[:, 1]) - R).mean())
    ang = np.degrees(np.arctan2(q[:, 1], q[:, 0]))
    coverage = int(len(np.unique(np.floor((ang + 180) / 30))) * 30)   # degrees of rim seen, 30 deg bins
    if coverage < 120:
        return {"ok": False, "reason": f"{what}只看到 {coverage}° 圆弧，圆心不可靠"}
    if prior is not None and math.dist(c, prior) > prior_tol + 2.0:
        return {"ok": False, "reason": f"管口圆心离上次 {math.dist(c, prior):.1f} mm（>{prior_tol}）"}
    return {"ok": True, "centre": [float(c[0]), float(c[1])], "radius": R, "inliers": int(best.sum()),
            "points": int(len(xy)), "residual_mm": residual, "arc_deg": coverage}


def left_in_tube(frame: dict, K: np.ndarray, T_base_camera: np.ndarray, centre_xy: Sequence[float],
                 rim_z: float, bulb_top_z: float) -> dict[str, Any]:
    """After the lift, look back down at the tube: a dropper left behind shows its blue bulb near the
    tube centre at the old bulb height. The rim fit proves the tube was in view. Used because a
    straightened grasp hides the bulb completely between the pads (11-25 16:21), so the finger-gap
    sliver test reads "not held" even when it is held."""
    rim = tube_rim(frame["depth"], K, T_base_camera, centre_xy, rim_z, search_mm=30.0)
    seen = wrist_bulb(frame, K, T_base_camera, [*centre_xy, bulb_top_z], search_mm=35.0)
    out = {"tube_visible": bool(rim.get("ok")), "rim": {k: v for k, v in rim.items() if k != "ok"},
           "bulb_in_tube": bool(seen.get("ok"))}
    if seen.get("ok"):
        out["bulb_seen_xy"] = [round(v, 1) for v in seen["xy"]]
        out["bulb_seen_top_above_table"] = round(seen["top_z"] - TABLE, 1)
    return out


def jaw_axis_xy(rpy: Sequence[float], T_tool_camera: np.ndarray) -> np.ndarray:
    """Unit XY direction (base) along which the jaws close: the wrist image's u axis (the fingers come in
    from the left and right of the wrist frame)."""
    R = pose_matrix([0, 0, 0, *rpy])[:3, :3] @ T_tool_camera[:3, :3]
    a = R[:2, 0]
    return a / np.linalg.norm(a)


def jaw_rotation_deg(rpy: Sequence[float], T_tool_camera: np.ndarray, lean_xy: Sequence[float]) -> float:
    """Smallest rotation about vertical (deg, -90..90) that lines the jaw axis up with the lean."""
    a = jaw_axis_xy(rpy, T_tool_camera)
    delta = math.degrees(math.atan2(lean_xy[1], lean_xy[0]) - math.atan2(a[1], a[0]))
    return (delta + 90.0) % 180.0 - 90.0


def pad_offset_xy(rpy: Sequence[float]) -> np.ndarray:
    """Base XY of the pad midpoint relative to the tool axis (hand-eye: pads at Tool0 [+3, 0])."""
    from chem_demo.gripper_geometry import PAD_CENTRE_TOOL_X_MM
    R = pose_matrix([0, 0, 0, *rpy])[:3, :3]
    return (R @ np.array([PAD_CENTRE_TOOL_X_MM, 0.0, 0.0]))[:2]


def grab_top() -> np.ndarray:
    """Top D405 colour as 1280x720 (calibrated size). 1280x720 no longer streams on the shared USB hub
    (11-25: fails every time, 848x480 every time works); 848x480 has the same field of view, so
    scaling it up gives the calibrated geometry to well under the ~1 cm the coarse step needs."""
    from chem_demo.cameras import TOP_ROTATE_180, grab_realsense
    color, _, _ = grab_realsense(camera_serial("top"), width=848, height=480)
    color = cv2.resize(color, (1280, 720), interpolation=cv2.INTER_LINEAR)
    return cv2.rotate(color, cv2.ROTATE_180) if TOP_ROTATE_180 else color


def draw_wrist(color: np.ndarray, seen: dict, K: np.ndarray, T_base_camera: np.ndarray,
               tips_xyz: Sequence[float], path: Path) -> None:
    view = color.copy()
    if seen.get("ok"):
        view[seen["mask"] > 0] = (0.5 * view[seen["mask"] > 0] + [127, 0, 127]).astype(np.uint8)
        top = np.array([[*seen["xy"], seen["top_z"]]])
        px = _project(K, T_base_camera, top)[0]
        cv2.drawMarker(view, (int(px[0]), int(px[1])), (0, 0, 255), cv2.MARKER_CROSS, 26, 2)
    # where the fingertips' vertical line would pass at the bulb top
    if seen.get("ok"):
        under = _project(K, T_base_camera, np.array([[tips_xyz[0], tips_xyz[1], seen["top_z"]]]))[0]
        cv2.drawMarker(view, (int(under[0]), int(under[1])), (0, 255, 0), cv2.MARKER_TILTED_CROSS, 22, 2)
    cv2.putText(view, "red: bulb top  green: tool axis at that height", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2)
    cv2.imwrite(str(path), view)


def _project(K: np.ndarray, T_base_camera: np.ndarray, pts: np.ndarray) -> np.ndarray:
    cam = transform(np.linalg.inv(T_base_camera), pts)
    uv = (K @ cam.T).T
    return uv[:, :2] / uv[:, 2:3]


# ------------------------------------------------------------------------- axis grasp geometry
PAD_TOOL = np.array([3.0, 0.0, -16.0])     # pad midpoint in the controller tool frame (hand-eye)
CENTRE_REF = DATA / "centre_ref.json"       # bulb between touching jaws when Kunyu confirmed it centred


def dropper_axis(bulb_top: Sequence[float], tube_centre_xy: Sequence[float],
                 tip_above_table: float = TIP_ABOVE_TABLE_IN_TUBE) -> np.ndarray:
    """Unit vector pointing up the dropper: from its tip (tube-bottom centre) to the bulb top."""
    tip = np.array([tube_centre_xy[0], tube_centre_xy[1], TABLE + tip_above_table])
    u = np.asarray(bulb_top, float) - tip
    return u / np.linalg.norm(u)


def tilted_rpy(down_rpy: Sequence[float], axis_up: Sequence[float]) -> list[float]:
    """Tool orientation with tool Z pointing down the dropper (-axis), reached from the tool-down
    orientation by the smallest rotation (keeps the jaw heading)."""
    from task_skills.chemistry.geometry import euler_zyx_to_matrix, matrix_to_euler_zyx, rotation_about_axis_deg
    R = np.array(euler_zyx_to_matrix(list(down_rpy)), float)
    z_old, z_new = R[:, 2], -np.asarray(axis_up, float)
    k = np.cross(z_old, z_new)
    angle = math.degrees(math.atan2(np.linalg.norm(k), float(z_old @ z_new)))
    if angle < 1e-6:
        return [float(v) for v in down_rpy]
    R_new = np.array(rotation_about_axis_deg(list(k / np.linalg.norm(k)), angle), float) @ R
    return [float(v) for v in matrix_to_euler_zyx(R_new.tolist())]


def _tips_offset(rpy: Sequence[float]) -> np.ndarray:
    """cw fingertip point minus the controller (flange) position. The controller reports the FLANGE;
    the tips are FINGERTIP_FROM_FLANGE_MM along tool +Z, and cw numbers sit that much higher in Z
    (gripper_geometry). Tool down: the two cancel (flange Z = cw tip Z, what every vertical move uses);
    tilted 5 deg: the tips move ~16 mm sideways (23:50 run: the bulb ended outside the jaws)."""
    from chem_demo.gripper_geometry import FINGERTIP_FROM_FLANGE_MM as L
    R = pose_matrix([0, 0, 0, *rpy])[:3, :3]
    return R @ np.array([0.0, 0.0, L]) + np.array([0.0, 0.0, L])


def tcp_for_pad(pad_point: Sequence[float], rpy: Sequence[float]) -> list[float]:
    """Controller (flange) position that puts the pad midpoint at ``pad_point`` (cw)."""
    R = pose_matrix([0, 0, 0, *rpy])[:3, :3]
    return [float(v) for v in np.asarray(pad_point, float) - R @ PAD_TOOL - _tips_offset(rpy)]


def pad_point_of(tcp: Sequence[float], rpy: Sequence[float]) -> np.ndarray:
    R = pose_matrix([0, 0, 0, *rpy])[:3, :3]
    return np.asarray(tcp, float) + _tips_offset(rpy) + R @ PAD_TOOL


PAD_ACROSS = DATA / "pad_across_offset.json"   # measured shift of the real pad centre across the pad width


def across_dir_base(rpy: Sequence[float], T_tool_camera: np.ndarray) -> np.ndarray:
    """Base-frame unit vector across the pad width (perpendicular to the closing axis and the tool axis)."""
    Rtc = T_tool_camera[:3, :3]
    jaw = Rtc[:, 0] - (Rtc[:, 0] @ np.array([0, 0, 1.0])) * np.array([0, 0, 1.0])
    jaw /= np.linalg.norm(jaw)
    across_t = np.cross(np.array([0, 0, 1.0]), jaw)
    return pose_matrix([0, 0, 0, *rpy])[:3, :3] @ across_t


def rim_fit_weakness(rim: dict) -> str | None:
    """Why a wrist rim-circle fit is not good enough to move the drip / stirring point (None: it is)."""
    if float(rim.get("arc_deg", 0)) < BEAKER_FIT_MIN_ARC:
        return f"只看到 {rim.get('arc_deg')}° 杯沿（<{BEAKER_FIT_MIN_ARC:.0f}°）"
    if float(rim.get("residual_mm", 99)) > BEAKER_FIT_MAX_RESID:
        return f"残差 {float(rim.get('residual_mm', 99)):.1f} mm（>{BEAKER_FIT_MAX_RESID}）"
    if int(rim.get("inliers", 0)) < BEAKER_FIT_MIN_INLIERS:
        return f"杯沿点 {rim.get('inliers')} 个（<{BEAKER_FIT_MIN_INLIERS}）"
    return None


def stored_across_offset() -> float:
    if not PAD_ACROSS.exists():
        return 0.0
    return float(json.loads(PAD_ACROSS.read_text(encoding="utf-8"))["offset_mm"])


def front_blue(image: np.ndarray, roi: Sequence[int]) -> int:
    """Visible blue (bulb) pixels in the front C920 view inside roi = (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = roi
    hsv = cv2.cvtColor(image[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    return int(cv2.inRange(hsv, (85, 80, 60), (115, 255, 255)).astype(bool).sum())


def split_in_jaws(d_cam: Sequence[float], T_tool_camera: np.ndarray) -> tuple[float, float]:
    """Camera-frame displacement -> (along the closing axis, across the pad width), tool frame."""
    Rtc = T_tool_camera[:3, :3]
    jaw = Rtc[:, 0] - (Rtc[:, 0] @ np.array([0, 0, 1.0])) * np.array([0, 0, 1.0])
    jaw /= np.linalg.norm(jaw)
    across = np.cross(np.array([0, 0, 1.0]), jaw)
    d = Rtc @ np.asarray(d_cam, float)
    return float(d @ jaw), float(d @ across)


# ---------------------------------------------------------------------------------------- run
class DropperPick:
    def __init__(self, arm: Any, args: argparse.Namespace, out_dir: Path, *, stop_pressed=lambda: False):
        from task_skills.run_cartesian_jog import Jog, Limits
        self.arm, self.args, self.out_dir, self.stop_pressed = arm, args, out_dir, stop_pressed
        state = arm.read()
        self.start_pose = [float(v) for v in state["pose"]]
        self.home_override = None      # set when starting from the hover height inside run_full_flow
        xyz = self.start_pose[:3]
        limits = Limits(xyz, args.radius, TABLE + args.min_tip, xyz[2] + 5.0)
        self.jog = Jog(arm, limits, record_path=out_dir / "unused.csv", ask=lambda _p: "", out=log_line,
                       stop_pressed=stop_pressed)
        model = json.loads(RIGHT_MODEL.read_text(encoding="utf-8"))
        self.T_tool_camera = np.asarray(model["T_flange_reference_camera"], float)
        self.camera = None
        self.K = None
        self.log: dict[str, Any] = {"start": datetime.now().isoformat(timespec="seconds"),
                                    "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
                                    "start_pose": self.start_pose, "steps": []}
        self.frames = 0
        self.rack_zone = None
        if getattr(args, "rack_zone", None):
            self.rack_zone = json.loads(Path(args.rack_zone).read_text(encoding="utf-8")).get("rack_zone")
        last = None if getattr(args, "stir", False) else last_tube_centre()
        self.tube_prior = None if last is None else last["xy"]
        self.log["tube_prior"] = last

    # -- helpers
    def step(self, name: str, **fields: Any) -> None:
        self.log["steps"].append({"step": name, "t": round(time.time(), 2), **fields})

    def save(self) -> None:
        (self.out_dir / "dropper_run.json").write_text(json.dumps(self.log, ensure_ascii=False, indent=2, default=str),
                                                       encoding="utf-8")

    # Long transfers away from the tube run at --fast-speed (Kunyu 12-02: the titration and stirring were
    # too slow: 10 % for everything, 10-13 s per carry leg). Moves at the tube mouth / along the dropper
    # axis (descend to grasp, test lift, pull out, insert) keep --speed.
    FAST_LABELS = ("到捏头粗位置上方", "斜向下移到烧杯中心上方", "斜向上移回试管正上方", "竖直升到搬运高度",
                   "水平移出试管架", "斜向上移回试管架外", "水平移回试管正上方",
                   "竖直伸进烧杯", "竖直提出烧杯", "回到烧杯中心", "直线回拍照位", "工具转回原朝向",
                   "夹爪合拢方向对准倾斜方向", "放回：降到转正位置")

    def _speed_for(self, label: str) -> None:
        want = int(self.args.fast_speed if label.startswith(self.FAST_LABELS) else self.args.speed)
        if getattr(self, "_linear_speed", None) != want:
            self.arm.driver._configure_speed(self.arm.rig, want, linear=True)
            self._linear_speed = want

    def straight(self, target: Sequence[float], label: str) -> None:
        self._speed_for(label)
        target = [round(float(v), 3) for v in target]
        finals = self.jog.check_route([target])
        if self.stop_pressed():
            raise RuntimeError("操作员停止")
        self.jog.run_route([target], finals)
        state = self.arm.settle()
        self.step("move", label=label, target=target, measured=[round(v, 2) for v in state["pose"][:3]])
        log_line(f"{label}：到达 {[round(v, 1) for v in target]}")

    def travel(self, target: Sequence[float], label: str) -> None:
        self._speed_for(label)
        legs, finals, travel_z = self.jog._plan_travel([round(float(v), 3) for v in target], label, "-")
        if self.stop_pressed():
            raise RuntimeError("操作员停止")
        self.jog.run_route(legs, finals)
        state = self.arm.settle()
        self.step("travel", label=label, legs=legs, travel_z=travel_z,
                  measured=[round(v, 2) for v in state["pose"][:3]])
        log_line(f"{label}：到达 {[round(v, 1) for v in target]}（平移高度 {travel_z:.0f}）")

    def open_camera(self) -> None:
        from chem_demo.wrist_camera import LiveWristCamera
        self.camera = LiveWristCamera(camera_serial("right_wrist"), fps=15, warmup=6)
        self.K = np.asarray(self.camera.K, float)
        self.log["wrist_K"] = self.K.tolist()

    def look(self, label: str, expected: Sequence[float]) -> dict[str, Any]:
        state = self.arm.settle()
        pose = [float(v) for v in state["pose"]]
        frame = self.camera.grab(flush=3, require_fresh_pair=True)
        self.frames += 1
        name = f"{self.frames:02d}_{label}"
        folder = self.out_dir / "frames"
        folder.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / f"{name}.png"), frame["color"])
        np.save(folder / f"{name}_depth.npy", frame["depth"].astype(np.float32))
        T = pose_matrix(pose) @ self.T_tool_camera
        self.last_view = {"depth": frame["depth"], "T": T, "name": name}
        seen = wrist_bulb(frame, self.K, T, expected, search_mm=self.args.search_mm)
        plane = platform_height(T, self.K, frame["depth"],
                                cv2.dilate((seen.get("mask") if seen.get("mask") is not None
                                            else np.zeros(frame["depth"].shape, np.uint8)).astype(np.uint8),
                                           np.ones((25, 25), np.uint8)), TABLE, window=40.0)
        draw_wrist(frame["color"], seen, self.K, T, pose[:3], folder / f"{name}_seen.jpg")
        record = {k: v for k, v in seen.items() if k != "mask"}
        record.update(frame=name, pose=[round(v, 3) for v in pose], table_plane=plane)
        self.step("look", **record)
        if not seen.get("ok"):
            raise RuntimeError(f"右腕画面 {name} 里没找到捏头：{seen.get('reason')}")
        rim_txt = f"，管口离台面 {seen['rim_z'] - TABLE:.0f} mm" if seen.get("rim_z") else ""
        log_line(f"  {name}：捏头顶 ({seen['xy'][0]:.1f}, {seen['xy'][1]:.1f}, {seen['top_z']:.1f})，"
                 f"顶离台面 {seen['top_z'] - TABLE:.0f} mm{rim_txt}；"
                 f"台面 {plane.get('z', '?')}（应 {TABLE}）")
        return record

    def refine(self, tip_above_table: float, guess: list[float], label: str) -> list[float]:
        """Look and move over the bulb at this height until the correction is below tol."""
        args = self.args
        z = TABLE + tip_above_table
        tag = {"高位": "high", "低位": "low"}.get(label, "look")
        for it in range(args.max_iter):
            seen = self.look(f"{tag}{it}", guess)
            guess = [seen["xy"][0], seen["xy"][1], seen["top_z"]]
            error = math.dist(guess[:2], self.jog.xyz[:2])
            shift = math.dist(guess[:2], self.coarse_xy)
            log_line(f"  {label} 第 {it + 1} 次：指尖轴离捏头 {error:.1f} mm（离粗位置 {shift:.0f} mm）")
            if shift > args.max_shift:
                raise RuntimeError(f"腕部结果离粗位置 {shift:.0f} mm > {args.max_shift:.0f}：可能认错，停止")
            if error <= args.tol and it > 0:
                return guess
            target = list(guess[:2])
            if error > args.max_step:
                k = args.max_step / error
                target = [self.jog.xyz[i] + k * (guess[i] - self.jog.xyz[i]) for i in range(2)]
            if error > args.tol * 0.5:
                self.straight([target[0], target[1], z], f"{label}对准")
        raise RuntimeError(f"{args.max_iter} 次后仍未对准到 {args.tol} mm 以内")

    def grip(self, code: int, speed: int, label: str, timeout_s: float = 8.0) -> dict:
        feedback = (self.arm.grip_to(int(code), speed) if timeout_s == 8.0
                    else self.arm.grip_to(int(code), speed, timeout_s=timeout_s))
        self.step("gripper", label=label, **feedback)
        log_line(f"夹爪{label}：{feedback.get('start')} -> {feedback.get('final')}（目标 {code}）")
        return feedback

    def rotate_tool(self, rz: float, label: str) -> None:
        """Turn the tool about vertical to yaw ``rz`` in place. Checked every few degrees (the IK branch
        check refuses >15 deg joint jumps per sample), then sent as one MovL."""
        start = list(self.jog.rpy)
        delta = math.remainder(rz - start[2], 360.0)
        steps = max(1, math.ceil(abs(delta) / 5.0))
        seed = list(self.jog.joints)
        for k in range(1, steps + 1):
            rpy = [start[0], start[1], start[2] + delta * k / steps]
            seed = self.jog.check(list(self.jog.xyz), rpy, seed)
        if self.stop_pressed():
            raise RuntimeError("操作员停止")
        self._speed_for(label)
        final = [start[0], start[1], start[2] + delta]
        self.arm.move(list(self.jog.xyz), final, seed)
        self.arm.wait(list(self.jog.xyz), final, seed, self.stop_pressed)
        self.jog.rpy, self.jog.joints = final, list(seed)
        state = self.arm.settle()
        self.step("rotate", label=label, rz_from=round(start[2], 2), rz_to=round(final[2], 2),
                  measured=[round(v, 2) for v in state["pose"]])
        log_line(f"{label}：工具绕竖直轴转 {delta:+.1f}°（rz {start[2]:.1f} -> {final[2]:.1f}）")

    def measure_lean(self, bulb: Sequence[float], rim_z: float | None, label: str) -> dict[str, Any]:
        """Tube-mouth centre from the last wrist frame; lean = bulb minus centre (horizontal)."""
        if rim_z is None:
            raise RuntimeError("没测到管口高度，无法求管口圆心")
        view = self.last_view
        # The stored centre from earlier runs only counts when it fits what the wrist sees now (the
        # bulb leans <= ~18 mm off its tube centre): a moved rack must not be pulled back to old
        # coordinates (Kunyu 12-02: nothing from stored positions).
        prior = self.tube_prior
        if prior is not None and math.dist(prior, bulb[:2]) > PRIOR_BULB_MAX_MM:
            log_line(f"  {label}：上次的管口圆心离这次的捏头 {math.dist(prior, bulb[:2]):.0f} mm，不用")
            prior = None
        rim = tube_rim(view["depth"], self.K, view["T"], bulb[:2], rim_z, prior=prior)
        if not rim.get("ok"):
            if prior is None:
                raise RuntimeError(f"{label}：{rim['reason']}（没有合爪）")
            # A dropper leaning over its own rim hides most of it (17:00: 90 deg arc). The tube does not
            # move (centre within ~3 mm across all 11-25 runs), so use the last measured centre.
            log_line(f"  {label}：{rim['reason']}，用上次测得的管口圆心")
            rim = {"ok": True, "centre": list(prior), "radius": TUBE_RIM_RADIUS, "inliers": 0,
                   "from_prior": True, "fit_failure": rim["reason"]}
        lean = [bulb[0] - rim["centre"][0], bulb[1] - rim["centre"][1]]
        out = {**rim, "frame": view["name"], "bulb_xy": [round(v, 2) for v in bulb[:2]],
               "lean_xy": [round(v, 2) for v in lean], "lean_mm": round(math.hypot(*lean), 2)}
        self.step("rim", label=label, **out)
        log_line(f"  {label}：管口圆心 ({rim['centre'][0]:.1f}, {rim['centre'][1]:.1f}) 半径 {rim['radius']:.1f} mm"
                 f"（内点 {rim['inliers']}）；捏头偏 ({lean[0]:+.1f}, {lean[1]:+.1f}) = {out['lean_mm']:.1f} mm")
        if out["lean_mm"] > self.args.max_lean:
            raise RuntimeError(f"捏头偏离管口圆心 {out['lean_mm']:.0f} mm > {self.args.max_lean:.0f}：可能认错管口，停止")
        return out

    def snap_down(self) -> None:
        from task_skills.run_cartesian_jog import down_tilt_deg
        tilt = down_tilt_deg(self.jog.rpy)
        if tilt > 0.05:
            if tilt > TOOL_DOWN_TOL_DEG:
                raise RuntimeError(f"工具偏离竖直 {tilt:.2f}° > {TOOL_DOWN_TOL_DEG}°，不自动摆正")
            self.jog.snap_down()
            self.step("snap_down", tilt_before=round(tilt, 3), rpy=self.jog.rpy)

    # -- sequence
    def run(self, coarse: dict) -> str:
        args = self.args
        self.coarse_xy = coarse["xy"]
        self.log["coarse"] = coarse
        self.snap_down()
        home = list(self.home_override or self.jog.xyz)
        home_rpy = list(self.jog.rpy)
        if self.arm.gripper_position() < GRIPPER_OPEN - 5:
            self.grip(GRIPPER_OPEN, 10, "张开")
        self.open_camera()
        guess = [*self.coarse_xy, TABLE + args.bulb_top]
        self.travel([*self.coarse_xy, TABLE + args.hover], "到捏头粗位置上方")
        for n in range(1, args.attempts + 1):
            self.attempt_no = n
            if n > 1:
                log_line(f"—— 第 {n} 次抓取 ——")
            result = self.attempt(guess, home, home_rpy)
            if result != "retry":
                return result
            plan = self.log["plan"]
            guess = [*plan["bulb_xy"], TABLE + plan["bulb_top_above_table"]]
        return "提起后没确认夹住（重试次数用完，夹爪已张开，在悬停高度）"

    def attempt(self, guess: list[float], home: list[float], home_rpy: list[float]) -> str:
        """Align, (straighten,) grasp and lift once. Returns the result, or "retry" when the lift came
        up empty with the dropper back in its tube (jaws opened, arm at the hover height)."""
        args = self.args
        tag = "" if self.attempt_no == 1 else f"_try{self.attempt_no}"
        guess = self.refine(args.hover, guess, "高位")
        if args.straighten:
            # The dropper leans in its 50 ml tube (tip in the conical bottom, stem on the rim). Closing
            # the jaws across the lean squeezes it as it leans (11-25 15:55: ~13 mm off at the bulb,
            # jaws perpendicular to it). Turn the jaws onto the lean, then close around the tube axis:
            # the closing pad pushes the bulb over the tip and the dropper pivots upright.
            lean = self.measure_lean(guess, self._last_look().get("rim_z"), "高位管口")
            if lean["lean_mm"] >= args.align_min:
                turn = jaw_rotation_deg(self.jog.rpy, self.T_tool_camera, lean["lean_xy"])
                self.log["jaw_turn_deg"] = round(turn, 2)
                if abs(turn) > 1.0:
                    self.rotate_tool(self.jog.rpy[2] + turn, "夹爪合拢方向对准倾斜方向")
                    guess = self.refine(args.hover, guess, "高位")
        bulb_top = guess[2] - TABLE
        pre_tip = bulb_top + args.pre_clear
        if pre_tip < args.hover - 5:
            self.straight([self.jog.xyz[0], self.jog.xyz[1], TABLE + pre_tip], "降到捏头上方")
            guess = self.refine(pre_tip, guess, "低位")
        bulb_top = guess[2] - TABLE
        seen = self._last_look()
        width = args.bulb_width   # blue pixels see only part of the bulb (11-24 22:28 probe: ~10-12 mm)
        rim = seen.get("rim_z")
        rim_above = None if rim is None else rim - TABLE
        centre_xy, lean_mm = list(guess[:2]), 0.0
        if args.straighten:
            lean = self.measure_lean(guess, rim, "低位管口")
            for fix in range(2):
                # The high-height rim fit can fail and fall back to the last centre (11-30 23:30: the
                # dropper leaned another way after the put-back): turn again on the low-height fit.
                if lean["lean_mm"] < args.align_min or lean.get("from_prior"):
                    break
                jaw = jaw_axis_xy(self.jog.rpy, self.T_tool_camera)
                along = abs(float(np.dot(jaw, lean["lean_xy"])))
                if math.sqrt(max(0.0, lean["lean_mm"] ** 2 - along ** 2)) <= args.max_across:
                    break
                turn = jaw_rotation_deg(self.jog.rpy, self.T_tool_camera, lean["lean_xy"])
                self.rotate_tool(self.jog.rpy[2] + turn, f"按低位管口再转一次夹爪（第 {fix + 1} 次）")
                guess = self.refine(pre_tip if pre_tip < args.hover - 5 else args.hover, guess, "低位")
                seen = self._last_look()
                rim = seen.get("rim_z")
                rim_above = None if rim is None else rim - TABLE
                lean = self.measure_lean(guess, rim, "低位管口")
            bulb_top = guess[2] - TABLE
            self.log["lean"] = lean
            if lean["lean_mm"] >= args.align_min:
                jaw = jaw_axis_xy(self.jog.rpy, self.T_tool_camera)
                along = abs(float(np.dot(jaw, lean["lean_xy"])))
                across = math.sqrt(max(0.0, lean["lean_mm"] ** 2 - along ** 2))
                if across > args.max_across and not args.axis_grasp:
                    raise RuntimeError(f"倾斜方向与夹爪合拢方向还差 {across:.1f} mm（>{args.max_across}），没有合爪")
                pad = pad_offset_xy(self.jog.rpy)
                centre_xy = [lean["centre"][0] - pad[0], lean["centre"][1] - pad[1]]
                lean_mm = lean["lean_mm"]
        tips = bulb_top - args.grip_depth
        if rim_above is not None:
            tips = max(tips, rim_above + args.rim_clear)
        if tips > bulb_top - 12.0:
            raise RuntimeError(f"管口 {rim_above:.0f} mm 离捏头顶 {bulb_top:.0f} mm 太近，夹不住捏头")
        plan = {"bulb_xy": [round(v, 2) for v in guess[:2]], "bulb_top_above_table": round(bulb_top, 1),
                "rim_above_table": None if rim_above is None else round(rim_above, 1),
                "bulb_width_mm": round(width, 1), "grip_tips_above_table": round(tips, 1),
                "grasp_flange_xy": [round(v, 2) for v in centre_xy], "lean_mm": round(lean_mm, 2),
                "pre_close_code": int(min(255, round((width + 2 * args.jaw_margin + 2 * lean_mm) / MM_PER_CODE))),
                "close_code": int(max(0, round((width - args.squeeze) / MM_PER_CODE))),
                "lift_mm": args.lift}
        self.log["plan"] = plan
        log_line(f"计划：{plan}")
        if args.until == "look":
            self.grip(GRIPPER_OPEN, 10, "保持张开")
            if math.dist(centre_xy, self.jog.xyz[:2]) > 0.5:
                self.straight([*centre_xy, self.jog.xyz[2]], "移到管口圆心正上方（只看）")
                self.look("centre", guess)
            self.straight([self.jog.xyz[0], self.jog.xyz[1], TABLE + args.hover], "回到悬停高度")
            self.restore_yaw(home_rpy)
            self.straight(home, "直线回拍照位")
            return "只看：已对准并回拍照位"

        if args.axis_grasp:
            return self.axis_grasp(guess, plan, tag)
        grasp_z = TABLE + plan["grip_tips_above_table"]
        if grasp_z < TABLE + args.min_tip:
            raise RuntimeError(f"抓取高度 {plan['grip_tips_above_table']} mm 低于下限 {args.min_tip}")
        # Check the whole descent + lift before the jaws move.
        lift_z = grasp_z + args.lift
        carry = None
        if args.titrate:
            carry = self.titration_plan(plan["grip_tips_above_table"], self.jog.rpy)
            lift_z = carry["carry_z"]
            plan["lift_mm"] = round(lift_z - grasp_z, 1)
            self.log["titration"] = carry
            log_line(f"滴定计划：{carry}")
        out_xyz = None if args.titrate else self.retreat_point([*centre_xy, lift_z])
        # The whole descent + lift (+ retreat) must be reachable before the jaws move: at the first
        # rack position the arm topped out 82 mm up with the dropper tip still in its tube (00:59).
        saved = (list(self.jog.xyz), list(self.jog.joints))
        try:
            route = ([[*centre_xy, self.jog.xyz[2]], [*centre_xy, grasp_z], [*centre_xy, lift_z]]
                     + ([out_xyz] if out_xyz else [])
                     + ([[*carry["flange_xy"], carry["drip_z"]], [*centre_xy, lift_z]] if carry else []))
            self.jog.check_route(route)
        except Exception as error:  # noqa: BLE001
            what = "提起并平移到烧杯上方" if carry else f"提起 {args.lift:.0f} mm"
            raise RuntimeError(f"{what}够不到（{error}）：没有合爪。把试管架/烧杯往右臂底座方向挪近") from error
        finally:
            self.jog.xyz, self.jog.joints = saved
        self.grip(plan["pre_close_code"], 5, "预合到捏头宽度+余量" + ("+倾斜" if lean_mm else ""))
        if math.dist(centre_xy, self.jog.xyz[:2]) > 0.5:
            self.straight([*centre_xy, self.jog.xyz[2]], f"移到管口圆心正上方（捏头偏 {lean_mm:.1f} mm）")
        self.straight([self.jog.xyz[0], self.jog.xyz[1], grasp_z], "下降到抓取高度")
        before = self.camera.grab(flush=3, require_fresh_pair=True)
        cv2.imwrite(str(self.out_dir / "frames" / f"grasp_before_close{tag}.png"), before["color"])
        fb = self.close_centred(plan, centre_xy, grasp_z, tag)
        held_code = fb.get("final")
        if args.suck:
            # The closing jaws squeeze the bulb with the tip under water; opening them a little lets
            # the bulb spring back and draw water up. Fixed code from Kunyu (11-25): no camera check.
            sucked = self.grip(args.suck_code, 2, "松一点吸液")
            time.sleep(args.suck_wait)
            held_code = sucked.get("final")
            self.log["suck"] = {"squeezed_code": fb.get("final"), "released_code": held_code,
                                "wait_s": args.suck_wait}
        closed = self.camera.grab(flush=3, require_fresh_pair=True)
        cv2.imwrite(str(self.out_dir / "frames" / f"grasp_closed{tag}.png"), closed["color"])
        self.log["grasp"] = {"pose": [*self.jog.xyz, *self.jog.rpy], "held_code": held_code}
        self.save()
        self.straight([self.jog.xyz[0], self.jog.xyz[1], lift_z], f"竖直提起 {lift_z - grasp_z:.0f} mm")
        if out_xyz is not None:
            self.straight(out_xyz, f"斜向内上方移出 {args.retreat_in:.0f} mm")
        lifted = self.camera.grab(flush=3, require_fresh_pair=True)
        cv2.imwrite(str(self.out_dir / "frames" / f"lifted{tag}.png"), lifted["color"])
        np.save(self.out_dir / "frames" / f"lifted_depth{tag}.npy", lifted["depth"].astype(np.float32))
        self.vertical_overlay(lifted)
        held = self.held_check(closed, lifted)
        if lean_mm or args.straighten:
            pose = [*self.jog.xyz, *self.jog.rpy]
            tube = left_in_tube(lifted, self.K, pose_matrix(pose) @ self.T_tool_camera,
                                self.log.get("lean", {}).get("centre", plan["bulb_xy"]),
                                TABLE + plan["rim_above_table"], TABLE + plan["bulb_top_above_table"])
            held["tube_check"] = tube
            held["sliver_held"] = held["held"]
            # Either sign of the dropper coming along is enough, unless its bulb is seen back in the tube.
            # 11-25 runs: 15:55 sliver+tube, 16:21 tube only (bulb hidden), 16:37 sliver only (rim fit
            # failed), 16:27 slipped = bulb in tube, sliver at another depth.
            held["held"] = (not tube["bulb_in_tube"]) and (
                held["sliver_held"] or tube["tube_visible"])
        self.log["held_check"] = held
        self.log.setdefault("attempts", []).append({"attempt": self.attempt_no, "plan": plan, "held_check": held,
                                                    "grasp": self.log["grasp"]})
        log_line(f"提起后腕部判断：{held}")
        tube = held.get("tube_check") or {}
        if not held.get("held") and tube.get("bulb_in_tube") and self.attempt_no < args.attempts:
            self.save()
            log_line("滴管还在管里（提起时滑脱）：张开夹爪，回悬停高度重新对准")
            self.grip(GRIPPER_OPEN, 10, "张开（重试）")
            self.straight([*plan["bulb_xy"], TABLE + args.hover], "回到捏头上方悬停高度")
            return "retry"
        self.log["lifted_pose"] = [*self.jog.xyz, *self.jog.rpy]
        self.log["vertical_top_z"] = lift_z
        self.save()
        self.camera.pause()
        self.side_frames("lifted")
        return "提起" if held.get("held") else "提起后没确认夹住"

    def titration_plan(self, tips_above_table: float, rpy: Sequence[float],
                       tip_below_pad: float | None = None) -> dict[str, Any]:
        """Carry height and drip point. The dropper hangs below the pad midpoint, its tip about
        ``tips - TIP_ABOVE_TABLE_IN_TUBE`` below the fingertips (tip resting in the tube bottom at the
        grasp). Carry high enough that the tip clears the tube mouth and the beaker rim by
        ``--carry-clear``; drip at that height over a point ``--drip-offset`` from the beaker axis
        toward the right base (the side with the most reach, away from the glass rod)."""
        a = self.args
        bx, by = a.beaker_xy
        r = math.hypot(bx, by)
        shift = min(a.drip_offset, max(0.0, a.beaker_radius - 12.0))   # default 0: the centre
        drip = [bx - bx / r * shift, by - by / r * shift]
        pad = pad_offset_xy(rpy)
        # The grasp put the NOMINAL pad midpoint stored_across_offset() off the object so that the real pad
        # centre sits on it (pad_across_offset.json). Carrying, the same shift is needed again or the held
        # object lands that far off the drip / stirring point (12-02 21:48: the rod touched the beaker wall).
        T_tc = getattr(self, "T_tool_camera", None)
        if T_tc is not None and getattr(a, "until", "lift") != "scan":
            shift_b = across_dir_base(rpy, T_tc)[:2] * stored_across_offset()
            pad = [float(pad[0] - shift_b[0]), float(pad[1] - shift_b[1])]
        tip_below = (tips_above_table - TIP_ABOVE_TABLE_IN_TUBE if tip_below_pad is None
                     else tip_below_pad + PAD_TOOL[2])        # pad is 16 above the fingertips
        clear_of = max(a.beaker_rim, TUBE_MOUTH_ABOVE_TABLE)
        carry_z = TABLE + clear_of + a.carry_clear + tip_below
        # Over the beaker only its rim matters (the tube mouth is higher): drip lower, which is what
        # makes the centre reachable (11-30: 501.7 at the tube, centre tops out at ~494).
        drip_z = TABLE + a.beaker_rim + a.carry_clear + tip_below
        return {"beaker_xy": [round(bx, 1), round(by, 1)], "beaker_rim_above_table": a.beaker_rim,
                "drip_z": round(drip_z, 1),
                "drip_xy": [round(float(v), 2) for v in drip], "flange_xy": [round(float(drip[0] - pad[0]), 2), round(float(drip[1] - pad[1]), 2)],
                "tip_below_tips_mm": round(tip_below, 1), "carry_z": round(carry_z, 1),
                "tip_above_table_carrying": round(clear_of + a.carry_clear, 1),
                "tip_above_rim_at_drip": round(a.carry_clear, 1)}

    def correct_over_beaker(self, carry: dict) -> bool:
        """Right wrist depth from above the beaker (after leaving the rack): fit the rim circle and move the
        drip / stirring point onto its centre (12-02 21:48 and 22:28 the segmentation centre was 31 mm off
        and the rod stirred against the wall). True when the point now rests on a trusted rim fit (and,
        stirring, the whole route down and round is reachable); False leaves ``carry`` as planned."""
        a = self.args
        try:
            frame = self.camera.grab(flush=3, require_fresh_pair=True)
            T = pose_matrix([*self.jog.xyz, *self.jog.rpy]) @ self.T_tool_camera
            cv2.imwrite(str(self.out_dir / "frames" / "over_beaker_wrist.png"), frame["color"])
            # the top-depth rim height scatters +-6 mm (88-100 for a 95 mm beaker): search the height too
            rim = {"ok": False, "reason": "杯口高度附近都没拟合出圆"}
            for dz in np.arange(-12.0, 12.1, 3.0):
                fit = tube_rim(frame["depth"], np.asarray(self.camera.K, float), T, carry["beaker_xy"],
                               TABLE + a.beaker_rim + float(dz), search_mm=a.beaker_radius + 25.0,
                               radii=BEAKER_RIM_RADII[::2], what="杯口")
                if fit.get("ok") and (not rim.get("ok") or fit["inliers"] > rim["inliers"]):
                    rim = {**fit, "rim_above_table": round(a.beaker_rim + float(dz), 1)}
                elif not rim.get("ok"):
                    rim = {**fit, "ok": False}
        except Exception as error:  # noqa: BLE001 - keep the planned point
            rim = {"ok": False, "reason": f"腕部取图失败：{error}"}
        self.log["beaker_rim_wrist"] = rim
        if not rim.get("ok"):
            log_line(f"腕部看杯口：{rim['reason']}，滴加/搅拌点不改")
            return False
        weak = rim_fit_weakness(rim)
        if weak:
            log_line(f"腕部杯口拟合不可信（{weak}），滴加/搅拌点不改")
            return False
        dx, dy = rim["centre"][0] - carry["beaker_xy"][0], rim["centre"][1] - carry["beaker_xy"][1]
        shift = math.hypot(dx, dy)
        if shift > BEAKER_FIX_MAX_MM:
            log_line(f"腕部杯口圆心离分割中心 {shift:.0f} mm（>{BEAKER_FIX_MAX_MM:.0f}），不像同一个烧杯，滴加/搅拌点不改")
            return False
        before = (dict(carry), float(a.beaker_radius), float(a.beaker_rim), self.log.get("stir"))
        for key in ("beaker_xy", "drip_xy", "flange_xy"):
            carry[key] = [round(carry[key][0] + dx, 2), round(carry[key][1] + dy, 2)]
        a.beaker_radius = min(float(a.beaker_radius), float(rim["radius"]))   # segmentation includes the spout
        if abs(rim["rim_above_table"] - a.beaker_rim) > 0.5:
            dz = rim["rim_above_table"] - a.beaker_rim
            a.beaker_rim = rim["rim_above_table"]
            carry["drip_z"] = round(carry["drip_z"] + dz, 1)
            carry["beaker_rim_above_table"] = a.beaker_rim
            log_line(f"腕部杯口高度 {a.beaker_rim:.0f} mm：滴加/搅拌高度改 {dz:+.0f} mm")
        if self.log.get("stir"):
            try:
                self.log["stir"] = self.stir_plan(carry)
            except RuntimeError as error:   # keep what was planned (and checked) rather than stop holding the rod
                carry.clear()
                carry.update(before[0])
                a.beaker_radius, a.beaker_rim, self.log["stir"] = before[1], before[2], before[3]
                log_line(f"腕部杯口修正后搅拌计划不通过（{error}），按原计划")
                return False
        # the moved route (level over the rim centre, down, and stirring) must be reachable before any move
        # one leg from the rack exit (carry height) down to the drip height over the centre: 12-02 the rim
        # centre (500 mm from the right base) is reachable at Z<=474 but not at the 495 carry height, so
        # no level move over it. Both ends keep the tip >= rim + carry_clear, so the leg clears the rim.
        route = [[*carry["flange_xy"], carry["drip_z"]]]
        if self.log.get("stir"):
            route += [self.log["stir"]["down"], *self.log["stir"]["circle"]]
        try:
            self.jog.check_route(route)
        except RuntimeError as error:
            carry.clear()
            carry.update(before[0])
            a.beaker_radius, a.beaker_rim, self.log["stir"] = before[1], before[2], before[3]
            log_line(f"腕部杯口修正后的路线逆解不通过（{error}），按原计划")
            return False
        log_line(f"腕部杯口（高 {rim['rim_above_table']:.0f}）圆心 ({rim['centre'][0]:.1f}, {rim['centre'][1]:.1f}) r {rim['radius']:.0f}"
                 f"（{rim['arc_deg']}°，残差 {rim.get('residual_mm', 0):.1f} mm），滴加/搅拌点移 ({dx:+.1f}, {dy:+.1f}) mm")
        return True

    def plan_exit(self, carry: dict, lifted: Sequence[float], rpy: Sequence[float]) -> list[float]:
        """Where the carried tip, moving level from above its tube toward the drip point, is
        RACK_EXIT_MARGIN_MM outside the rack zone; stored in ``carry['exit_xy']`` (flange)."""
        if not self.rack_zone:
            raise RuntimeError("没有试管架范围（顶部 RGB-D），不搬运（防止管尖扫过其它试管）")
        pad = pad_offset_xy(rpy)
        start = [lifted[0] + pad[0], lifted[1] + pad[1]]
        end = [carry["flange_xy"][0] + pad[0], carry["flange_xy"][1] + pad[1]]
        tip = exit_point(start, end, self.rack_zone)
        carry["exit_xy"] = [round(tip[0] - pad[0], 2), round(tip[1] - pad[1], 2)]
        carry["exit_from_drip_mm"] = round(math.dist(tip, end), 1)
        log_line(f"搬运出口：管尖水平移到 ({tip[0]:.1f}, {tip[1]:.1f})（离试管架 ≥{RACK_EXIT_MARGIN_MM:.0f} mm，"
                 f"离滴加点 {carry['exit_from_drip_mm']:.0f} mm）再下降")
        return [*carry["exit_xy"], float(lifted[2])]

    def drip(self) -> dict[str, Any]:
        """Squeeze --drip-step codes more per drop, never releasing in between (no air drawn back)."""
        a = self.args
        start = int(self.arm.gripper_position())
        target, done = start, []
        for i in range(1, a.drips + 1):
            target = max(a.drip_min, target - a.drip_step)
            fb = self.grip(target, a.drip_speed, f"第 {i} 滴：捏紧到 {target}")
            done.append(int(fb.get("final", target)))
            time.sleep(a.drip_dwell)
            if target <= a.drip_min:
                log_line(f"已捏到最紧 {a.drip_min}，停止")
                break
        out = {"start_code": start, "reached": done, **{k: getattr(a, k) for k in
               ("drip_step", "drip_min", "drips", "drip_dwell", "drip_speed")}}
        self.log["drip"] = out
        return out

    def stir_plan(self, carry: dict) -> dict[str, Any]:
        """Glass rod (held like the dropper, its tip hanging tip_below under the fingertips): straight
        down at the beaker centre until the tip is --stir-tip above the table (inside the beaker), then
        --stir-laps circles of --stir-radius, back to the centre and straight up."""
        a = self.args
        tip_below = carry["tip_below_tips_mm"]
        drop = (a.beaker_rim + a.carry_clear) - a.stir_tip
        tips_above_table = a.stir_tip + tip_below
        if tips_above_table < a.beaker_rim + 10.0:
            raise RuntimeError(f"玻璃棒太短：棒尖到杯底上方 {a.stir_tip:.0f} mm 时指尖只高出台面 "
                               f"{tips_above_table:.0f} mm，会碰杯口（杯口 {a.beaker_rim:.0f}）；没有动夹爪")
        if a.stir_radius + 6.0 > a.beaker_radius - 8.0:
            raise RuntimeError("搅拌半径太大，棒会碰杯壁")
        fx, fy = carry["flange_xy"]
        z = carry["drip_z"] - drop
        n = max(6, int(a.stir_points))
        back = getattr(a, "stir_back_laps", None)
        back_laps = int(a.stir_laps if back is None else back)
        circle = []
        # --stir-laps one way, then (Kunyu 12-02 20:2x) --stir-back-laps the other way round
        for sign, laps in ((1, int(a.stir_laps)), (-1, back_laps)):
            for lap in range(laps):
                for k in range(1, n + 1):
                    t = sign * 2 * math.pi * k / n
                    circle.append([round(fx + a.stir_radius * math.cos(t), 2),
                                   round(fy + a.stir_radius * math.sin(t), 2), round(z, 1)])
        start = [round(fx + a.stir_radius, 2), round(fy, 2), round(z, 1)]
        return {"down": [fx, fy, round(z, 1)], "circle": [start, *circle], "drop_mm": round(drop, 1),
                "tip_above_table": a.stir_tip, "tips_above_table": round(tips_above_table, 1),
                "radius": a.stir_radius, "laps": int(a.stir_laps), "back_laps": back_laps}

    def stir(self, lifted: list) -> str:
        plan = self.log.get("stir") or self.stir_plan(self.log["titration"])
        self.straight(plan["down"], f"竖直伸进烧杯（棒尖离杯底约 {plan['tip_above_table']:.0f} mm）")
        self.side_frames("stir_down")
        self.straight(plan["circle"][0], "移到搅拌圆上")
        legs = plan["circle"][1:]
        finals = self.jog.check_route(legs)
        from task_skills.chemistry.driver import _reply_status
        rig = self.arm.rig
        # all circle points queued as one blended path at --stir-speed (Kunyu 12-02: faster stirring;
        # one MovL per point with an arrival wait each made it stop at every point)
        for cmd, value in (("SpeedFactor", int(self.args.stir_speed)), ("SpeedL", int(self.args.stir_speed)),
                           ("AccL", 100), ("CP", 100)):
            if _reply_status(getattr(rig.dashboard, cmd)(value)) != 0:
                raise RuntimeError(f"{cmd} 未被控制器确认")
        try:
            if self.stop_pressed():
                raise RuntimeError("操作员停止")
            for leg, joints in zip(legs, finals):
                self.arm.move(list(leg), list(self.jog.rpy), list(joints))
            self.arm.wait(list(legs[-1]), list(self.jog.rpy), list(finals[-1]), self.stop_pressed,
                          timeout_s=60.0 + 2.0 * len(legs))
            self.jog.xyz, self.jog.joints = list(legs[-1]), list(finals[-1])
        finally:
            self.arm.driver._configure_speed(rig, int(self.args.speed), linear=True)
            self._linear_speed = int(self.args.speed)
            _reply_status(rig.dashboard.CP(0))
        state = self.arm.settle()
        self.step("stir", laps=plan["laps"], points=len(legs), speed=self.args.stir_speed,
                  measured=[round(v, 2) for v in state["pose"][:3]])
        log_line(f"搅拌正转 {plan['laps']} 圈 + 反转 {plan.get('back_laps', 0)} 圈（{len(legs)} 点连续，速度 {self.args.stir_speed}%）完成")
        self.straight(plan["down"], "回到烧杯中心")
        carry = self.log["titration"]
        self.straight([*carry["flange_xy"], carry["drip_z"]], "竖直提出烧杯")
        self.side_frames("stir_up")
        self.straight([*carry["exit_xy"], lifted[2]], "斜向上移回试管架外")
        self.straight(lifted, "水平移回试管正上方")
        result = self.put_back(self.log)
        return f"搅拌完成：正转 {plan['laps']} 圈 + 反转 {plan.get('back_laps', 0)} 圈、半径 {plan['radius']:.0f} mm，{result}"

    def titrate(self) -> str:
        """Holding the filled dropper at the lifted pose: over the beaker, drip, back, put back."""
        carry = self.log["titration"]
        lifted = list(self.jog.xyz)
        exit_pose = [*carry["exit_xy"], lifted[2]]
        # Level at the carry height until the tip is clear of the whole rack, only then down to the
        # beaker (12-02 21:18: one straight leg down and across dragged the rod through other tubes).
        self.straight(exit_pose, "水平移出试管架")
        centred = self.correct_over_beaker(carry)
        if getattr(self.args, "stir", False):
            if not centred:
                # Without a trusted rim centre the rod goes back unused: 12-02 22:28 stirring at the
                # segmentation centre (31 mm off) scraped the wall and nearly tipped the beaker over.
                self.save()
                self.straight(lifted, "水平移回试管正上方")
                result = self.put_back(self.log)
                return f"没有可信的烧杯中心（腕部杯口拟合不通过），没搅拌；{result}"
            self.straight([*carry["flange_xy"], carry["drip_z"]], "斜向下移到烧杯中心上方")
            self.save()
            return self.stir(lifted)
        if not centred:
            # Kunyu 12-02 22:3x: the drops must land in the centre as well (22:25 they fell 31 mm off).
            self.save()
            self.straight(lifted, "水平移回试管正上方")
            result = self.put_back(self.log)
            return f"没有可信的烧杯中心（腕部杯口拟合不通过），没滴；{result}"
        self.straight([*carry["flange_xy"], carry["drip_z"]], "斜向下移到烧杯中心上方（滴加点）")
        self.log["drip_pose"] = [*self.jog.xyz, *self.jog.rpy]
        self.save()
        self.side_frames("over_beaker")
        out = self.drip()
        if self.args.relax_after_drip and out["reached"]:
            # Kunyu 12-02 17:04: kept squeezed at the last drop code, the dropper dripped a few more drops
            # on the way back. Back to the code it was held at before dripping (the hold test passed
            # there): the bulb springs back and draws the liquid at the tip up instead of out.
            relax = int(out["start_code"])
            fb = self.grip(relax, 2, f"滴完松回到 {relax}（捏头回弹，回程不漏）")
            out["relaxed_to"] = int(fb.get("final", relax))
            time.sleep(0.5)
        self.save()
        self.side_frames("after_drip")
        self.straight(exit_pose, "斜向上移回试管架外")
        self.straight(lifted, "水平移回试管正上方")
        result = self.put_back(self.log)
        return f"滴定完成：滴 {len(out['reached'])} 次（夹爪 {out['start_code']} -> {out['reached'][-1] if out['reached'] else out['start_code']}），{result}"

    # -- axis grasp: tool along the leaning dropper, symmetric close, checks before every lift
    def pose_path(self, xyz: Sequence[float], rpy: Sequence[float], seed=None) -> list[float]:
        """IK-check a straight pose move (position and orientation together) every 5 mm / 1 deg."""
        start_p, start_r = np.array(self.jog.xyz, float), list(self.jog.rpy)
        R0 = pose_matrix([0, 0, 0, *start_r])[:3, :3]
        R1 = pose_matrix([0, 0, 0, *rpy])[:3, :3]
        rv, _ = cv2.Rodrigues(R1 @ R0.T)
        angle = math.degrees(float(np.linalg.norm(rv)))
        n = max(1, math.ceil(math.dist(start_p, xyz) / 5.0), math.ceil(angle / 1.0))
        from task_skills.chemistry.geometry import matrix_to_euler_zyx
        seed = list(self.jog.joints if seed is None else seed)
        for k in range(1, n + 1):
            Rk, _ = cv2.Rodrigues(rv * k / n)
            rk = [float(v) for v in matrix_to_euler_zyx((Rk @ R0).tolist())] if k < n else list(rpy)
            pk = [float(v) for v in start_p + (np.asarray(xyz, float) - start_p) * k / n]
            seed = self.jog.check(pk, rk, seed)
        return seed

    def move_pose(self, xyz: Sequence[float], rpy: Sequence[float], label: str) -> None:
        self._speed_for(label)      # tilts near the tube: back to --speed after a fast leg
        xyz, rpy = [round(float(v), 3) for v in xyz], [round(float(v), 4) for v in rpy]
        joints = self.pose_path(xyz, rpy)
        if self.stop_pressed():
            raise RuntimeError("操作员停止")
        self.arm.move(xyz, rpy, joints)
        self.arm.wait(xyz, rpy, joints, self.stop_pressed)
        self.jog.xyz, self.jog.rpy, self.jog.joints = list(xyz), list(rpy), list(joints)
        state = self.arm.settle()
        self.step("move_pose", label=label, target=[*xyz, *rpy], measured=[round(v, 2) for v in state["pose"]])
        log_line(f"{label}：到达 {[round(v, 1) for v in xyz]} rpy {[round(v, 2) for v in rpy]}")

    def check_poses(self, poses: Sequence[tuple[Sequence[float], Sequence[float]]]) -> None:
        """Dry-run a chain of pose moves from the current pose; restores the jog state."""
        saved = (list(self.jog.xyz), list(self.jog.rpy), list(self.jog.joints))
        try:
            for xyz, rpy in poses:
                joints = self.pose_path(xyz, rpy)
                self.jog.xyz, self.jog.rpy, self.jog.joints = list(xyz), list(rpy), joints
        finally:
            self.jog.xyz, self.jog.rpy, self.jog.joints = saved

    def bulb_blob(self, frame: dict) -> dict[str, Any]:
        """Blue bulb between the jaws in camera coordinates (median of blue pixels with depth near the pads)."""
        cam = np.linalg.inv(self.T_tool_camera) @ np.array([*PAD_TOOL, 1.0])
        uv = self.K @ cam[:3]
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        h, w = frame["color"].shape[:2]
        roi = np.zeros((h, w), bool)
        x0, x1, y0, y1 = max(0, int(u - 90)), min(w, int(u + 90)), max(0, int(v - 110)), min(h, int(v + 60))
        roi[y0:y1, x0:x1] = True
        depth = frame["depth"].astype(np.float32)
        blue = (blue_mask(frame["color"], 5) > 0) & roi & (depth > 60) & (depth < 300)
        vs, us = np.nonzero(blue)
        out: dict[str, Any] = {"pad_px": [round(float(u), 1), round(float(v), 1)], "blue_px": int(blue.sum())}
        if len(vs) >= 30:
            pts = backproject(self.K, np.column_stack([us, vs]).astype(float), depth[vs, us])
            out["cam_xyz"] = [round(float(c), 2) for c in np.median(pts, axis=0)]
            out["px"] = [round(float(np.median(us)), 1), round(float(np.median(vs)), 1)]
        view = frame["color"].copy()
        cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
        view[blue] = (255, 0, 255)
        if "px" in out:
            cv2.circle(view, (int(out["px"][0]), int(out["px"][1])), 6, (0, 255, 255), 2)
        out["image"] = f"blob_{self.frames:02d}.jpg"
        cv2.imwrite(str(self.out_dir / "frames" / out["image"]), view)
        self.frames += 1
        return out

    def centring_error(self, blob: dict) -> dict[str, Any]:
        if getattr(self.args, "stir", False):
            # the rod's blue connector sits higher than the bulb and is not what the reference shows
            return {"ok": None, "reason": "玻璃棒：不按捏头居中参考判断（只用夹垫宽度方向偏移修正）"}
        if "cam_xyz" not in blob:
            return {"ok": False, "reason": f"两爪之间看不到捏头（蓝色 {blob['blue_px']} 像素）"}
        if not CENTRE_REF.exists():
            return {"ok": None, "reason": "还没有居中参考（centre_ref.json），只记录不判断"}
        ref = json.loads(CENTRE_REF.read_text(encoding="utf-8"))
        d = np.asarray(blob["cam_xyz"]) - np.asarray(ref["cam_xyz"])
        along, across = split_in_jaws(d, self.T_tool_camera)
        tol = self.args.centre_tol
        return {"ok": abs(along) <= tol and abs(across) <= tol, "along_mm": round(along, 2),
                "across_mm": round(across, 2), "tol_mm": tol, "ref": ref.get("source")}

    def axis_grasp(self, guess: list[float], plan: dict, tag: str) -> str:
        """Tool along the leaning dropper, open only a little, close slowly to touch, check centring,
        squeeze, (suck,) test-lift 8 mm, check it came along; only then pull out along the axis and
        turn upright in the air. Any failed check: open, back out along the axis, return "retry"."""
        a = self.args
        lean = self.log.get("lean") or {}
        centre = lean.get("centre") or plan["bulb_xy"]
        bulb_top = np.array([guess[0], guess[1], guess[2]])
        u = dropper_axis(bulb_top, centre)
        tilt = math.degrees(math.acos(float(u[2])))
        if tilt > a.max_tilt:
            raise RuntimeError(f"滴管倾斜 {tilt:.1f}° > {a.max_tilt}°，可能认错管口，没有夹")
        down_rpy = list(self.jog.rpy)
        rpy = tilted_rpy(down_rpy, u)
        # Fingertips go grip_depth down the axis from the bulb top, but never below rim + rim_clear
        # (the vertical plan caps the same way; 23:48 the bulb sat 7 mm lower than at 23:31).
        grip_len = a.grip_depth
        if plan["rim_above_table"] is not None:
            grip_len = min(grip_len, (bulb_top[2] - (TABLE + plan["rim_above_table"] + a.rim_clear)) / float(u[2]) - 0.5)
        if grip_len < 20.0:
            raise RuntimeError(f"捏头顶离管口太近，只能夹 {grip_len:.0f} mm 深，没有夹")
        pad_depth = grip_len + PAD_TOOL[2]                   # bulb top -> pad midpoint along the axis
        pad = bulb_top - u * pad_depth
        across_b = across_dir_base(rpy, self.T_tool_camera)
        offset = 0.0 if a.until == "scan" else stored_across_offset()
        # 12-02 22:11: open the bulb read -0.2..-1.3 mm (passes), the fast close then pushed it ~2.5 mm to
        # -3.2..-3.8 and every retry repeated it. An off-centre touch now shifts the next attempt's grasp
        # by the error it measured (same sign convention as the open-check correction).
        touch_bias = float(getattr(self, "touch_bias", 0.0))
        pad = pad + across_b * (offset + touch_bias)
        self.log["pad_across_offset_mm"] = offset
        self.log.setdefault("touch_bias_mm", []).append(round(touch_bias, 2))
        grasp = tcp_for_pad(pad, rpy)
        pre = [float(v) for v in np.asarray(grasp) + u * (grip_len + a.pre_clear)]
        tips_z = float((np.asarray(grasp) + _tips_offset(rpy))[2])
        if tips_z < TABLE + plan["rim_above_table"] + a.rim_clear - 0.5 if plan["rim_above_table"] else False:
            raise RuntimeError(f"指尖会低于管口+{a.rim_clear} mm，没有夹")
        tip_len = float(np.linalg.norm(pad - np.array([centre[0], centre[1], TABLE + TIP_ABOVE_TABLE_IN_TUBE])))
        out_len = (TUBE_MOUTH_ABOVE_TABLE + a.carry_clear - TIP_ABOVE_TABLE_IN_TUBE) / float(u[2])
        out_pad = pad + u * out_len
        out = tcp_for_pad(out_pad, rpy)
        upright = tcp_for_pad(out_pad, down_rpy)
        test = [float(v) for v in np.asarray(grasp) + u * a.test_lift]
        axis = {"axis_up": [round(float(c), 4) for c in u], "tilt_deg": round(tilt, 2), "tilted_rpy": rpy,
                "grip_len_mm": round(grip_len, 1),
                "down_rpy": down_rpy, "pad_point": [round(float(c), 2) for c in pad], "grasp_tcp": grasp,
                "pre_tcp": pre, "test_tcp": test, "out_tcp": out, "upright_tcp": upright,
                "tip_from_pad_mm": round(tip_len, 1)}
        self.log["axis"] = axis
        log_line(f"沿滴管轴线夹：倾斜 {tilt:.1f}°，夹垫中点 {axis['pad_point']}，抓取 TCP {[round(v, 1) for v in grasp]}")
        if a.titrate:   # titration after the upright turn: tip hangs tip_len below the pad
            carry = self.titration_plan(plan["grip_tips_above_table"], down_rpy, tip_below_pad=tip_len)
            self.log["titration"] = carry
            log_line(f"滴定计划：{carry}")
        lifted_z = max(upright[2], self.log["titration"]["carry_z"] if a.titrate else upright[2])
        lifted = [upright[0], upright[1], lifted_z]
        chain = [(pre, rpy), (grasp, rpy), (test, rpy), (out, rpy), (upright, down_rpy), (lifted, down_rpy)]
        if a.titrate:
            carry = self.log["titration"]
            over = [*carry["flange_xy"], carry["drip_z"]]
            exit_pose = self.plan_exit(carry, lifted, down_rpy)
            stir = []
            if getattr(a, "stir", False):
                self.log["stir"] = self.stir_plan(carry)
                stir = [(q, down_rpy) for q in [self.log["stir"]["down"], *self.log["stir"]["circle"],
                                                 self.log["stir"]["down"], over]]
            chain += [(exit_pose, down_rpy), (over, down_rpy), *stir, (exit_pose, down_rpy), (lifted, down_rpy),
                      (upright, down_rpy), (out, rpy), (grasp, rpy)]
        try:
            self.check_poses(chain)
        except Exception as error:  # noqa: BLE001
            raise RuntimeError(f"沿轴线夹取/拔出/转正/滴加路线够不到（{error}）：没有动夹爪") from error
        log_line("整条路线（斜下→抓→试提→拔出→空中转正" + ("→烧杯中心→返回" if a.titrate else "") + "）逆解检查通过")
        # Coaxial jaws close symmetrically, so a wide opening no longer pushes the bulb sideways; a narrow
        # one hits it on the way down (23:58: 19 mm knocked the bulb). Open to --axis-open.
        open_code = int(min(255, round(max(a.bulb_width + 2 * a.jaw_margin, a.axis_open) / MM_PER_CODE)))
        touch_code = int(round((a.bulb_width + 2.0 * a.touch_gap) / MM_PER_CODE))
        plan.update(pre_close_code=open_code, touch_code=touch_code, axis=True)
        hover_back = list(self.jog.xyz)

        def back_out(reason: str) -> str:
            self.grip(open_code, 5, f"张开（{reason}）")
            self.straight(pre, "沿轴线退回")
            self.move_pose(hover_back, down_rpy, "转回竖直、回到捏头上方")
            # fully open: half-open pads in the wrist depth read as a "tube rim" ~200 mm up (01:07)
            self.grip(GRIPPER_OPEN, 10, "全开")
            log_line(f"本次不提起：{reason}")
            return "retry"

        self.move_pose(pre, rpy, f"倾斜 {tilt:.1f}° 到滴管轴线上方")
        self.grip(open_code, 5, f"张开到 {open_code * MM_PER_CODE:.0f} mm")
        pre_frame = self.camera.grab(flush=3, require_fresh_pair=True)
        cv2.imwrite(str(self.out_dir / "frames" / f"pre_open{tag}.png"), pre_frame["color"])
        self.side_frames(f"pre{tag}")
        if a.until == "scan":
            return self.scan_across(pre, grasp, rpy, down_rpy, u, across_b, open_code, touch_code, hover_back, tag)
        self.straight(grasp, "沿轴线下降到抓取位置（张开）")
        err = {"ok": None}
        for k in range(1, a.centre_tries + 2):
            time.sleep(0.3)
            frame = self.camera.grab(flush=3, require_fresh_pair=True)
            cv2.imwrite(str(self.out_dir / "frames" / f"open_centring{tag}_{k}.png"), frame["color"])
            blob = self.bulb_blob(frame)
            err = self.centring_error(blob)
            self.step("open_centring", attempt=k, blob=blob, centring=err)
            self.log.setdefault("open_centring", []).append({"blob": blob, "centring": err})
            log_line(f"张开时居中检查（第 {k} 次）：{err}")
            if err.get("ok") is not False or "across_mm" not in err:
                break
            if k > a.centre_tries:
                break
            fix = across_b * float(np.clip(err["across_mm"], -a.max_centre_shift, a.max_centre_shift))
            grasp = [float(v) for v in np.asarray(grasp) + fix]
            pre = [float(v) for v in np.asarray(pre) + fix]
            test = [float(v) for v in np.asarray(test) + fix]
            out = [float(v) for v in np.asarray(out) + fix]
            upright = [float(v) for v in np.asarray(upright) + fix]
            lifted = [float(v) for v in np.asarray(lifted) + fix]
            axis.update(grasp_tcp=grasp, pre_tcp=pre, test_tcp=test, out_tcp=out, upright_tcp=upright)
            self.straight(grasp, f"沿夹垫宽度方向修正 {err['across_mm']:+.1f} mm")
        if err.get("ok") is False:
            return back_out(err.get("reason") or f"张开时捏头不居中（沿宽度 {err.get('across_mm')} mm）")
        if err.get("ok") is None and not a.allow_no_ref and a.until != "touch":
            return back_out("没有居中参考，不自动合爪（先 --until scan）")
        self.grip(touch_code, a.close_speed, "慢合到贴住捏头", timeout_s=25.0)
        time.sleep(0.5)
        touch = self.camera.grab(flush=3, require_fresh_pair=True)
        cv2.imwrite(str(self.out_dir / "frames" / f"touch{tag}.png"), touch["color"])
        blob = self.bulb_blob(touch)
        err = self.centring_error(blob)
        self.step("touch", blob=blob, centring=err)
        self.log.setdefault("touch", []).append({"blob": blob, "centring": err})
        (self.out_dir / "touch_candidate.json").write_text(json.dumps(
            {"cam_xyz": blob.get("cam_xyz"), "px": blob.get("px"), "source": str(self.out_dir)}, indent=2), encoding="utf-8")
        log_line(f"贴住后：捏头像素 {blob.get('px')}、相机坐标 {blob.get('cam_xyz')}（蓝色 {blob['blue_px']}）；居中检查 {err}")
        self.side_frames(f"touch{tag}")
        if a.until == "touch":
            log_line(f"只做到贴住：保持 {a.touch_hold_s:.0f} s")
            time.sleep(a.touch_hold_s)
            back_out("只做到贴住")
            self.straight([self.jog.xyz[0], self.jog.xyz[1], TABLE + a.hover], "回到悬停高度")
            self.restore_yaw(self.start_pose[3:6])
            self.straight(self.start_pose[:3], "直线回拍照位")
            return "只做到贴住，已张开回拍照位（touch_candidate.json 可存为居中参考）"
        if err.get("ok") is False and "across_mm" in err:
            # Kunyu 12-02 20:18: the bulb ended at the edge of the V pad and it was lifted anyway; an
            # off-centre touch must open and re-align; the next attempt grasps shifted by this error
            self.touch_bias = float(np.clip(getattr(self, "touch_bias", 0.0) + err["across_mm"],
                                            -a.max_centre_shift, a.max_centre_shift))
            return back_out(f"贴住后捏头不居中（沿夹垫宽度 {err['across_mm']:+.1f} mm，限 {err['tol_mm']} mm），张开重新对准")
        if not blob.get("cam_xyz"):
            if getattr(a, "stir", False):
                # glass rod held by its body: the connector may be above the jaws, out of the wrist view
                # (12-02 18:30). The symmetric close centres the rod; the jaw-reading hold test decides.
                log_line("  贴住后两爪之间看不到蓝色接头（夹的是棒身），继续，由试提时的夹爪读数判断是否夹稳")
            else:
                return back_out("贴住后两爪之间看不到捏头")
        fb = self.grip(plan["close_code"], a.close_speed, "捏紧", timeout_s=25.0)
        held_code = fb.get("final")
        if a.suck:
            sucked = self.grip(a.suck_code, 2, "松一点吸液")
            time.sleep(a.suck_wait)
            held_code = sucked.get("final")
            self.log["suck"] = {"squeezed_code": fb.get("final"), "released_code": held_code, "wait_s": a.suck_wait}
        before = self.camera.grab(flush=3, require_fresh_pair=True)
        b0 = self.bulb_blob(before)
        self.log["grasp"] = {"pose": [*self.jog.xyz, *self.jog.rpy], "held_code": held_code}
        self.save()
        self.straight(test, f"沿轴线试提 {a.test_lift:.0f} mm（管尖仍在管里）")
        time.sleep(0.3)
        after = self.camera.grab(flush=3, require_fresh_pair=True)
        b1 = self.bulb_blob(after)
        code_now = int(self.arm.gripper_position())
        moved = (None if "cam_xyz" not in b0 or "cam_xyz" not in b1
                 else float(np.linalg.norm(np.asarray(b1["cam_xyz"]) - np.asarray(b0["cam_xyz"]))))
        ok = (moved is not None and moved <= a.hold_tol and b1["blue_px"] >= 0.5 * b0["blue_px"]
              and abs(code_now - int(held_code)) <= 2)
        by_jaws = False
        if not ok and getattr(a, "stir", False) and moved is None and held_code is not None:
            # Glass rod held by its body (Kunyu 12-02 18:25): the blue connector is above the jaws and out of
            # the wrist view, so the blob test cannot run (18:28: blue 0 -> 0). The jaws themselves tell:
            # they stopped well short of the close target (the rod is between them) and are STILL stopped
            # short of it after the 8 mm test lift: a rod that slipped out lets them run on to the target.
            # (They creep a few codes tighter on the glass under the close torque: 18:33 26 -> 23.)
            close = int(plan["close_code"])
            by_jaws = (int(held_code) >= close + 4 and code_now >= close + 4 and code_now <= int(held_code) + 2)
            ok = by_jaws
        hold = {"blob_before": b0, "blob_after": b1, "moved_mm": None if moved is None else round(moved, 2),
                "code_before": held_code, "code_after": code_now, "held": ok, "by_jaws_only": by_jaws}
        self.log["hold_test"] = hold
        self.log.setdefault("attempts", []).append({"attempt": self.attempt_no, "axis": axis, "touch": err, "hold": hold})
        log_line(f"试提检查：捏头相对夹爪移动 {hold['moved_mm']} mm（≤{a.hold_tol}），蓝色 {b0['blue_px']}→{b1['blue_px']}，"
                 f"夹爪 {held_code}→{code_now}：{'夹稳' if ok else '没夹稳'}"
                 + ("（夹棒身看不到接头：按夹爪被挡住且试提前后读数不变判断）" if by_jaws else ""))
        if not ok:
            self.straight(grasp, "放回试提前位置")
            return back_out("试提时没夹稳")
        self.straight(out, "沿轴线拔出试管")
        self.move_pose(upright, down_rpy, f"空中以夹持点为中心转回竖直（{tilt:.1f}°）")
        if lifted[2] > upright[2] + 0.5:
            self.straight(lifted, "竖直升到搬运高度")
        lifted_frame = self.camera.grab(flush=3, require_fresh_pair=True)
        cv2.imwrite(str(self.out_dir / "frames" / f"lifted{tag}.png"), lifted_frame["color"])
        self.vertical_overlay(lifted_frame)
        self.log["lifted_pose"] = [*self.jog.xyz, *self.jog.rpy]
        self.log["vertical_top_z"] = self.jog.xyz[2]
        self.log["held_check"] = {"held": True, "by": "test lift"}
        self.save()
        self.camera.pause()
        self.side_frames("lifted")
        return "提起"

    def scan_across(self, pre, grasp, rpy, down_rpy, u, across_b, open_code, touch_code, hover_back, tag) -> str:
        """Find where the real pad centre is across the pad width: touch the bulb (never squeeze) at
        shifts along across_b and watch the front C920. Centred = the bulb hidden behind the near V
        finger (least visible blue). Saves the offset and the wrist touch reference at that shift."""
        from chem_demo.cameras import grab_c920 as _grab

        def grab_c920():
            # The C920 stalled (V4L2 select timeout) while the wrist D405 streamed: pause it, retry.
            self.camera.pause()
            try:
                for k in range(3):
                    try:
                        return _grab(1280, 720, 1.0)
                    except Exception as error:  # noqa: BLE001
                        log_line(f"  正面 C920 第 {k + 1} 次取图失败：{error}")
                raise RuntimeError("正面 C920 连续 3 次取图失败")
            finally:
                self.camera.resume()
        a = self.args
        folder = self.out_dir / "scan"
        folder.mkdir(exist_ok=True)
        ref_img = grab_c920()
        cv2.imwrite(str(folder / "front_open.png"), ref_img)
        hsv = cv2.cvtColor(ref_img, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (85, 80, 60), (115, 255, 255))
        n, lab, st, ce = cv2.connectedComponentsWithStats(mask)
        comps = [i for i in range(1, n) if st[i, 4] >= 80]
        if not comps:
            raise RuntimeError("正面 C920 里没看到蓝色捏头，无法扫描")
        best = max(comps, key=lambda i: st[i, 4] if 800 < ce[i][0] < 1170 and ce[i][1] < 400 else -1)
        x, y, w, h = st[best, :4]
        roi = (max(0, x - 70), max(0, y - 70), x + w + 70, y + h + 70)
        log_line(f"正面捏头区域 {roi}，张开时蓝色 {front_blue(ref_img, roi)} 像素")
        results = []
        for off in np.arange(a.scan_range[0], a.scan_range[1] + 1e-6, a.scan_step):
            shift = across_b * float(off)
            g = [float(v) for v in np.asarray(grasp) + shift]
            pr = [float(v) for v in np.asarray(pre) + shift]
            self.straight(pr, f"扫描 {off:+.0f} mm：移到轴线上方")
            self.straight(g, f"扫描 {off:+.0f} mm：沿轴线下降（夹爪张开，不碰捏头）")
            time.sleep(0.4)
            wrist = self.camera.grab(flush=3, require_fresh_pair=True)
            front = grab_c920()
            blob = self.bulb_blob(wrist)
            vis = front_blue(front, roi)
            name = f"{off:+05.1f}".replace("+", "p").replace("-", "m")
            cv2.imwrite(str(folder / f"front_{name}.png"), front[roi[1]:roi[3], roi[0]:roi[2]])
            cv2.imwrite(str(folder / f"wrist_{name}.png"), wrist["color"])
            results.append({"offset_mm": round(float(off), 1), "front_blue": vis, "wrist_blob": blob,
                            "gripper": int(self.arm.gripper_position())})
            log_line(f"  偏移 {off:+.0f} mm：正面可见蓝色 {vis}，腕部蓝色 {blob['blue_px']}，夹爪 {results[-1]['gripper']}")
            self.straight(pr, "沿轴线退回")
            self.log["scan"] = {"roi": [int(v) for v in roi], "results": results}
            self.save()
        vals = np.array([r["front_blue"] for r in results], float)
        offs = np.array([r["offset_mm"] for r in results], float)
        low = vals <= vals.min() + max(15.0, 0.15 * (vals.max() - vals.min()))
        if low[0] or low[-1]:
            # hidden at a scan end: the hidden band is not bounded, its middle is unknown
            self.log["scan"]["unbounded"] = True
        centre = float(offs[low].mean())
        self.log["scan"]["centre_offset_mm"] = centre
        log_line(f"扫描结果：可见蓝色最少的偏移 {offs[low].tolist()} -> 居中偏移 {centre:+.1f} mm")
        # confirm at the centre, keep that touch as the wrist reference
        shift = across_b * centre
        g = [float(v) for v in np.asarray(grasp) + shift]
        pr = [float(v) for v in np.asarray(pre) + shift]
        self.straight(pr, f"居中偏移 {centre:+.1f} mm：移到轴线上方")
        self.straight(g, "沿轴线下降（张开）")
        time.sleep(0.4)
        wrist = self.camera.grab(flush=3, require_fresh_pair=True)
        front = grab_c920()
        blob = self.bulb_blob(wrist)
        vis = front_blue(front, roi)
        cv2.imwrite(str(folder / "front_centre.png"), front)
        cv2.imwrite(str(folder / "wrist_centre.png"), wrist["color"])
        self.log["scan"]["confirm"] = {"front_blue": vis, "wrist_blob": blob}
        log_line(f"居中确认：正面可见蓝色 {vis}（最少 {int(vals.min())}，最多 {int(vals.max())}）")
        self.straight(pr, "沿轴线退回")
        self.move_pose(hover_back, down_rpy, "转回竖直、回到捏头上方")
        self.straight([self.jog.xyz[0], self.jog.xyz[1], TABLE + a.hover], "回到悬停高度")
        self.restore_yaw(self.start_pose[3:6])
        self.straight(self.start_pose[:3], "直线回拍照位")
        contrast = vals.max() - vals.min()
        if self.log["scan"].get("unbounded"):
            self.save()
            return (f"扫描完成但看不到被挡住区间的另一端（最少的偏移 {offs[low].tolist()} 在扫描边上），"
                    f"没有保存；请把 --scan-range 往那一侧扩大")
        if contrast < 40 or "cam_xyz" not in blob:
            self.save()
            return f"扫描完成但不可信（正面可见蓝色变化只有 {contrast:.0f} 像素或腕部没看到捏头），没有保存"
        PAD_ACROSS.write_text(json.dumps({"offset_mm": round(centre, 2), "run": str(self.out_dir),
                                          "saved": datetime.now().isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
        CENTRE_REF.write_text(json.dumps({"cam_xyz": blob["cam_xyz"], "px": blob.get("px"), "jaws": "open",
                                          "source": f"scan {self.out_dir}", "offset_mm": round(centre, 2)}, indent=2),
                              encoding="utf-8")
        self.save()
        return f"扫描完成：夹垫中心沿宽度方向偏 {centre:+.1f} mm，已保存偏移和腕部居中参考"

    def put_back_axis(self, saved: dict) -> str:
        ax = saved["axis"]
        here = list(self.jog.xyz)
        lifted = saved["lifted_pose"]
        if math.dist(here, lifted[:3]) > 3.0:
            raise RuntimeError(f"右臂不在提起位置（差 {math.dist(here, lifted[:3]):.1f} mm），不自动放回")
        if math.dist(here, ax["upright_tcp"]) > 0.5:
            self.straight(ax["upright_tcp"], "放回：降到转正位置")
        self.move_pose(ax["out_tcp"], ax["tilted_rpy"], "放回：空中转到滴管原来的倾斜")
        self.straight(ax["grasp_tcp"], "放回：沿轴线插回试管")
        self.grip(saved["plan"]["pre_close_code"], 5, "松开")
        self.straight(ax["pre_tcp"], "沿轴线退出")
        self.grip(GRIPPER_OPEN, 10, "张开")
        hover = [ax["pre_tcp"][0], ax["pre_tcp"][1], TABLE + self.args.hover]
        self.move_pose(hover, ax["down_rpy"], "转回竖直、升到悬停高度")
        self.restore_yaw(saved["start_pose"][3:6])
        if os.environ.get("CHEM_FLOW_RIGHT_STAY") == "1":
            # run_full_flow: the stirring stage comes next and starts from here (Kunyu 12-02: going back
            # to the photo pose between the dropper and the rod wastes time)
            log_line("停在悬停高度，不回拍照位（整套流程下一段直接去拿玻璃棒）")
            return "已放回（停在悬停高度）"
        self.straight(saved["start_pose"][:3], "直线回拍照位")
        return "已放回"

    def bulb_in_jaws(self, frame: dict) -> dict[str, Any]:
        """Bulb position between the nearly closed jaws: blue pixels with depth around the pad midpoint,
        back-projected to the base and split into along-the-closing-axis / across (along the pad width).
        Across is what the 11-30 grasp got wrong: the bulb ended at the pad edge, half outside."""
        pose = [*self.jog.xyz, *self.jog.rpy]
        T = pose_matrix(pose) @ self.T_tool_camera
        cam = np.linalg.inv(self.T_tool_camera) @ np.array([3.0, 0.0, -16.0, 1.0])
        uv = self.K @ cam[:3]
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        h, w = frame["color"].shape[:2]
        roi = np.zeros((h, w), bool)
        x0, x1, y0, y1 = max(0, int(u - 90)), min(w, int(u + 90)), max(0, int(v - 110)), min(h, int(v + 50))
        roi[y0:y1, x0:x1] = True
        depth = frame["depth"].astype(np.float32)
        blue = (blue_mask(frame["color"], 5) > 0) & roi & (depth > 60) & (depth < 300)
        out: dict[str, Any] = {"pad_px": [round(float(u), 1), round(float(v), 1)], "roi": [x0, y0, x1, y1],
                               "blue_px": int(blue.sum())}
        view = frame["color"].copy()
        cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
        view[blue] = (255, 0, 255)
        cv2.circle(view, (int(u), int(v)), 6, (0, 255, 255), 2)
        cv2.imwrite(str(self.out_dir / "frames" / f"centring_{self.frames:02d}.jpg"), view)
        self.frames += 1
        if out["blue_px"] < 15:
            return {**out, "ok": False, "reason": "两爪之间看不到捏头（蓝色像素太少）"}
        vs, us = np.nonzero(blue)
        pts = transform(T, backproject(self.K, np.column_stack([us, vs]).astype(float), depth[vs, us]))
        centre = np.median(pts[:, :2], axis=0)
        pad = np.array(self.jog.xyz[:2]) + pad_offset_xy(self.jog.rpy)
        jaw = jaw_axis_xy(self.jog.rpy, self.T_tool_camera)
        across_dir = np.array([-jaw[1], jaw[0]])
        d = centre - pad
        out.update(ok=True, bulb_xy=[round(float(c), 2) for c in centre], pad_xy=[round(float(c), 2) for c in pad],
                   along_mm=round(float(d @ jaw), 2), across_mm=round(float(d @ across_dir), 2),
                   across_dir=[round(float(c), 4) for c in across_dir])
        return out

    def close_centred(self, plan: dict, centre_xy: list[float], grasp_z: float, tag: str) -> dict:
        """Two-step close: slowly to just around the bulb (pushes a leaning bulb upright without
        squeezing), look whether it sits in the middle of the pads, re-centre if not, then squeeze.
        11-30: one fast close from 64 mm dragged the tube along and pinched the bulb at the pad edge."""
        a = self.args
        touch = int(round((a.bulb_width + 2.0 * a.touch_gap) / MM_PER_CODE))
        for k in range(1, a.centre_tries + 2):
            self.grip(touch, a.close_speed, f"慢合到贴住捏头（第 {k} 次）", timeout_s=25.0)
            time.sleep(0.5)
            frame = self.camera.grab(flush=3, require_fresh_pair=True)
            cv2.imwrite(str(self.out_dir / "frames" / f"grasp_touch{tag}_{k}.png"), frame["color"])
            seen = self.bulb_in_jaws(frame)
            self.step("centring", attempt=k, **seen)
            self.log.setdefault("centring", []).append(seen)
            if not seen.get("ok"):
                self.grip(plan["pre_close_code"], 5, "张开（没看到捏头）")
                raise RuntimeError(f"贴住后{seen['reason']}，已张开，没有夹")
            log_line(f"  捏头在两爪间：沿合拢方向 {seen['along_mm']:+.1f} mm，沿夹垫宽度方向 {seen['across_mm']:+.1f} mm"
                     f"（蓝色 {seen['blue_px']} 像素）")
            if abs(seen["across_mm"]) <= a.max_centre_off:
                break
            if k > a.centre_tries:
                self.grip(plan["pre_close_code"], 5, "张开（捏头不居中）")
                raise RuntimeError(f"捏头偏离夹垫中线 {seen['across_mm']:+.1f} mm，重新对准 {a.centre_tries} 次后仍超过 "
                                   f"{a.max_centre_off} mm，已张开，没有夹")
            shift = max(-a.max_centre_shift, min(a.max_centre_shift, seen["across_mm"]))
            step = np.array(seen["across_dir"]) * shift
            self.grip(plan["pre_close_code"], 5, "张开，重新对准")
            target = [self.jog.xyz[0] + float(step[0]), self.jog.xyz[1] + float(step[1]), grasp_z]
            self.straight(target, f"沿夹垫宽度方向平移 {shift:+.1f} mm 使捏头居中")
        return self.grip(plan["close_code"], a.close_speed, "捏紧", timeout_s=25.0)

    def _last_look(self) -> dict[str, Any]:
        return [s for s in self.log["steps"] if s["step"] == "look"][-1]

    def restore_yaw(self, rpy: Sequence[float]) -> None:
        if abs(math.remainder(self.jog.rpy[2] - rpy[2], 360.0)) > 0.5:
            self.rotate_tool(rpy[2], "工具转回原朝向")

    def vertical_overlay(self, frame: dict) -> None:
        """Lifted wrist frame with the vertical line through the pad midpoint drawn on it: a vertical
        dropper hangs along it (visual check only; the stem is transparent, no usable depth)."""
        pose = [*self.jog.xyz, *self.jog.rpy]
        T = pose_matrix(pose) @ self.T_tool_camera
        pad = pad_offset_xy(self.jog.rpy)
        top = np.array([self.jog.xyz[0] + pad[0], self.jog.xyz[1] + pad[1], self.jog.xyz[2] - 16.0])
        pts = np.array([top - [0, 0, d] for d in range(0, 181, 10)])
        uv = _project(self.K, T, pts)
        view = frame["color"].copy()
        for a, b in zip(uv[:-1], uv[1:]):
            cv2.line(view, tuple(int(v) for v in a), tuple(int(v) for v in b), (0, 255, 0), 1)
        cv2.imwrite(str(self.out_dir / "frames" / "lifted_vertical.jpg"), view)

    def retreat_point(self, at: Sequence[float]) -> list[float] | None:
        """Second leg after the vertical lift: toward the right base and up (reach grows ~1 mm per mm)."""
        if self.args.retreat_in <= 0:
            return None
        r = math.hypot(at[0], at[1])
        k = (r - self.args.retreat_in) / r
        return [at[0] * k, at[1] * k, at[2] + self.args.retreat_rise * self.args.retreat_in]

    def held_check(self, closed: dict, lifted: dict) -> dict[str, Any]:
        """The camera rides with the gripper. Closed jaws hide most of the bulb; what stays visible is a
        blue sliver in the finger gap at the pads. Held = that sliver is still there after the lift,
        at about the same depth (a bulb left behind would be ~lift mm farther or gone).
        (The first version compared whole-image blue masks and picked up a blue cap on the table, 00:58.)"""
        pad_tool = np.array([3.0, 0.0, -16.0, 1.0])            # pad midpoint, hand-eye (fingertip) frame
        cam = np.linalg.inv(self.T_tool_camera) @ pad_tool
        uv = self.K @ cam[:3]
        u, v = uv[0] / uv[2], uv[1] / uv[2]
        h, w = closed["color"].shape[:2]
        roi = np.zeros((h, w), bool)
        y0, y1 = max(0, int(v - 70)), min(h, int(v + 40))
        x0, x1 = max(0, int(u - 35)), min(w, int(u + 35))
        roi[y0:y1, x0:x1] = True
        out = {"pad_px": [round(float(u), 1), round(float(v), 1)], "roi": [x0, y0, x1, y1]}
        for tag, frame in (("closed", closed), ("lifted", lifted)):
            blue = (blue_mask(frame["color"], 5) > 0) & roi
            depth = frame["depth"][blue & (frame["depth"] > 0)]
            out[f"{tag}_blue_px"] = int(blue.sum())
            out[f"{tag}_depth_mm"] = None if depth.size == 0 else round(float(np.median(depth)), 1)
            view = frame["color"].copy()
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 255, 0), 2)
            view[blue] = (255, 0, 255)
            cv2.imwrite(str(self.out_dir / "frames" / f"held_{tag}.jpg"), view)
        same_depth = (out["closed_depth_mm"] is not None and out["lifted_depth_mm"] is not None
                      and abs(out["closed_depth_mm"] - out["lifted_depth_mm"]) < 25.0)
        out["held"] = out["closed_blue_px"] >= 10 and out["lifted_blue_px"] >= 10 and same_depth
        return out

    def side_frames(self, tag: str) -> None:
        if os.environ.get("CHEM_FLOW_FAST") == "1":
            return            # run_full_flow: ~20 s per call (C920 select timeouts); the flow records video
        from chem_demo.cameras import grab_c920
        try:
            cv2.imwrite(str(self.out_dir / f"{tag}_top.png"), grab_top())
        except Exception as error:  # noqa: BLE001 - evidence only
            log_line(f"顶部相机取图失败：{error}")
        if os.environ.get("CHEM_FLOW_NO_FRONT") == "1":
            return            # run_full_flow is recording the C920
        try:
            cv2.imwrite(str(self.out_dir / f"{tag}_front.png"), grab_c920())
        except Exception as error:  # noqa: BLE001
            log_line(f"正面 C920 取图失败：{error}")

    def put_back(self, saved: dict) -> str:
        if saved.get("axis") and saved.get("plan", {}).get("axis"):
            here = list(self.jog.xyz)
            drip_pose = saved.get("drip_pose")
            if drip_pose and math.dist(here, drip_pose[:3]) <= 3.0:
                self.straight(list(saved["lifted_pose"][:3]), "放回：先从烧杯上方移回试管上方")
            return self.put_back_axis(saved)
        grasp = saved["grasp"]
        lifted = saved["lifted_pose"]
        here = list(self.jog.xyz)
        drip_pose = saved.get("drip_pose")
        if drip_pose and math.dist(here, drip_pose[:3]) <= 3.0 and math.dist(here, lifted[:3]) > 3.0:
            self.straight(list(lifted[:3]), "放回：先从烧杯上方平移回试管正上方")
            here = list(self.jog.xyz)
        if math.dist(here, lifted[:3]) > 3.0:
            raise RuntimeError(f"右臂不在上次提起的位置（差 {math.dist(here, lifted[:3]):.1f} mm），不自动放回")
        gx, gy, gz = grasp["pose"][:3]
        top = saved.get("vertical_top_z", gz + saved["plan"]["lift_mm"])
        if math.dist(here[:2], [gx, gy]) > 1.0:
            self.straight([gx, gy, top], "放回：斜向回到抓取点正上方")
        self.straight([gx, gy, gz], "放回：竖直下降到抓取高度")
        here = [gx, gy, gz]
        self.grip(saved["plan"]["pre_close_code"], 5, "松开")
        self.straight([here[0], here[1], grasp["pose"][2] + self.args.pre_clear + self.args.grip_depth], "竖直退出")
        self.grip(GRIPPER_OPEN, 10, "张开")
        self.straight([gx, gy, TABLE + self.args.hover], "升到悬停高度")
        self.restore_yaw(saved["start_pose"][3:6])
        self.straight(saved["start_pose"][:3], "直线回拍照位")
        return "已放回"


def last_tube_centre(max_age_h: float = 12.0, runs: int = 5) -> dict[str, Any] | None:
    """Tube-mouth centre: median of the newest ``runs`` live runs that measured it (recent, near the
    rack hint). A median so one bad fit (17:03: 10 mm off) does not carry into the next run."""
    found = []
    for path in sorted(DATA.glob("live-*/dropper_run.json"), key=lambda q: q.stat().st_mtime, reverse=True):
        if time.time() - path.stat().st_mtime > max_age_h * 3600 or len(found) >= runs:
            break
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if (run.get("args") or {}).get("stir"):
            continue                  # the glass rod's tube, not the dropper's
        lean = run.get("lean") or {}
        centre = lean.get("centre")
        if centre and not lean.get("from_prior"):
            found.append((path.parent.name, centre))
    if not found:
        return None
    xy = np.median(np.array([c for _, c in found], float), axis=0)
    return {"xy": [float(xy[0]), float(xy[1])], "run": f"median of {len(found)}: " + ", ".join(n for n, _ in found)}


def coarse_from_top(args, out_dir: Path) -> dict[str, Any]:
    """Coarse position: --bulb-xy, else the top RGB-D rack detection (dropper = lower blue top, rod =
    higher). No stored position and no fallback to an earlier run (Kunyu 12-02)."""
    if args.bulb_xy:
        return {"xy": list(args.bulb_xy), "source": "command line"}
    found = detect_rack_items(out_dir)
    if not found.get("ok"):
        raise RuntimeError(f"顶部相机没认出试管架上的蓝色顶：{found['reason']}")
    item = found["rod" if getattr(args, "stir", False) else "dropper"]
    log_line(f"顶部识别粗位置 ({item['xy'][0]:.1f}, {item['xy'][1]:.1f})，顶离台面 {item['top_above_table']:.0f} mm")
    if not getattr(args, "rack_zone", None):
        args.rack_zone = out_dir / "rack_items.json"
    return {"xy": list(item["xy"]), "source": "top RGB-D rack detection", "top_above_table": item["top_above_table"]}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="右臂从试管架夹起滴管（蓝色捏头），竖直提起")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="只读：顶部定位 + 控制器逆解查整条路线，不动")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--put-back", action="store_true", help="把手里的滴管放回原管，回拍照位")
    mode.add_argument("--drip", action="store_true",
                      help="原地滴加：从当前夹爪值起每滴再捏紧 --drip-step 码，共 --drips 滴，中间不松（手里须有吸了水的滴管）")
    mode.add_argument("--go-home", action="store_true",
                      help="手里没有滴管时用：张开夹爪、转回原朝向、直线回拍照位（右臂须在悬停高度以上）")
    p.add_argument("--until", choices=("look", "touch", "scan", "lift"), default="lift")
    p.add_argument("--scan-range", type=float, nargs=2, default=(-24.0, 0.0), help="--until scan：扫描偏移范围 mm")
    p.add_argument("--scan-step", type=float, default=3.0, help="--until scan：步长 mm")
    p.add_argument("--speed", type=int, default=10, help="直线速度 %%（1-10）")
    p.add_argument("--bulb-xy", type=float, nargs=2, help="跳过顶部相机，直接给粗位置（右臂基座 mm）")
    p.add_argument("--hover", type=float, default=200.0, help="高位对准时指尖离台面 mm")
    p.add_argument("--pre-clear", type=float, default=25.0, help="低位对准时指尖在捏头顶上方 mm")
    p.add_argument("--grip-depth", type=float, default=40.0,
                   help="合爪时指尖在捏头顶下方 mm（受管口限制）。11-25 16:27 用 30 时捏头落在三角夹垫窄尖处，提起滑脱")
    p.add_argument("--rim-clear", type=float, default=8.0, help="合爪时指尖至少高出管口 mm")
    p.add_argument("--bulb-width", type=float, default=11.0, help="捏头直径 mm（蓝色只看到一部分，先用估计值）")
    p.add_argument("--jaw-margin", type=float, default=4.0,
                   help="预合时每侧余量 mm（11-30 前为 12：张到 64 mm，合爪时把试管带偏）")
    p.add_argument("--touch-gap", type=float, default=2.0, help="第一步慢合时每侧离捏头的间隙 mm")
    p.add_argument("--push-straighten", dest="axis_grasp", action="store_false",
                   help="用旧的“推正”抓法（默认是沿滴管轴线斜着夹）")
    p.add_argument("--axis-open", type=float, default=36.0, help="沿轴线下降时夹爪张开 mm（19 时撞到捏头）")
    p.add_argument("--max-tilt", type=float, default=12.0, help="滴管倾斜超过此角度视为认错 deg")
    p.add_argument("--centre-tol", type=float, default=1.5, help="贴住后捏头偏离居中参考的上限 mm")
    p.add_argument("--allow-no-ref", action="store_true", help="没有居中参考时也继续（不建议）")
    p.add_argument("--test-lift", type=float, default=8.0, help="捏紧后沿轴线试提 mm（管尖仍在管里）")
    p.add_argument("--hold-tol", type=float, default=4.0, help="试提时捏头相对夹爪允许移动 mm")
    p.add_argument("--touch-hold-s", type=float, default=25.0, help="--until touch 时贴住后停留秒数")
    mode.add_argument("--save-centre-ref", type=Path, help="把某次 --until touch 的 touch_candidate.json 存为居中参考")
    # 12-02 21:2x Kunyu: closing slowly, the first pad that touches pushes the dropper / rod aside and
    # the grasp ends off-centre although the location was right; close fast once it is located
    p.add_argument("--close-speed", type=int, default=6, help="合爪速度（1-10）")
    p.add_argument("--rack-zone", type=Path, default=None,
                   help="试管架范围（rack_items.json，顶部 RGB-D 识别）；搬运时管尖出了这个范围才下降")
    p.add_argument("--max-centre-off", type=float, default=3.0, help="捏头偏离夹垫中线超过此值就重新对准 mm")
    p.add_argument("--max-centre-shift", type=float, default=8.0, help="单次重新对准的最大平移 mm")
    p.add_argument("--centre-tries", type=int, default=5, help="张开时捏头不居中，原高度横向修正再看的最多次数")
    p.add_argument("--squeeze", type=float, default=7.0,
                   help="合爪目标比捏头宽度小这么多 mm（11 mm 捏头夹到约 4 mm；4 时夹到 6.8 mm，提起滑脱过一次）")
    p.add_argument("--lift", type=float, default=160.0,
                   help="竖直提起 mm（11-25 实测 130 时管尖只高出管口几 mm，留 3 cm 余量）")
    p.add_argument("--attempts", type=int, default=3, help="提起后滴管仍在管里时，张开重新对准再抓，总次数")
    p.add_argument("--suck", action="store_true", help="合爪捏紧后松到 --suck-code 吸液，再提起（管尖须在水里）")
    p.add_argument("--stir", action="store_true",
                   help="玻璃棒搅拌（与 --live/--preflight 一起用）：按滴管的方法识别蓝色接头、沿轴线夹起，"
                        "伸进目标烧杯搅拌后放回原管；不吸液")
    p.add_argument("--bulb-top", type=float, default=ASSUMED_BULB_TOP,
                   help="蓝色顶端离台面 mm（滴管捏头 163；玻璃棒接头 12-02 顶部深度测得约 181）")
    p.add_argument("--stir-tip", type=float, default=15.0, help="搅拌时棒尖离台面 mm（杯底上方）")
    p.add_argument("--stir-radius", type=float, default=10.0, help="搅拌圆半径 mm")
    p.add_argument("--stir-laps", type=int, default=5, help="搅拌圈数")
    p.add_argument("--stir-back-laps", type=int, default=None, help="正转之后反方向再转几圈（默认同 --stir-laps）")
    # 12-02 20:2x Kunyu: faster. 12 points of ~5 mm never reached the 80 % speed (acceleration-bound);
    # 8 points per lap, CP 100 blended, at 100 %
    p.add_argument("--stir-points", type=int, default=8, help="每圈分几段直线")
    p.add_argument("--stir-speed", type=int, default=100, help="搅拌时直线速度 %%（其余动作仍用 --speed）")
    p.add_argument("--fast-speed", type=int, default=25,
                   help="离开试管口的长距离移动（平移、搬到烧杯、回拍照位、转腕）的直线速度 %%")
    p.add_argument("--no-relax-after-drip", dest="relax_after_drip", action="store_false",
                   help="滴完不松回（默认滴完松回到滴前开度，避免回程漏液）")
    p.add_argument("--suck-code", type=int, default=SUCK_CODE,
                   help=f"吸液时夹爪松到的码值（默认 {SUCK_CODE} ≈ {SUCK_CODE * 91.6 / 255:.1f} mm；合紧时停在约 14）")
    p.add_argument("--suck-wait", type=float, default=2.0, help="松开后等水上来的秒数")
    p.add_argument("--drip-step", type=int, default=DRIP_STEP_CODE, help="每滴多捏紧的码值（1 码 ≈ 0.36 mm）")
    p.add_argument("--drip-min", type=int, default=DRIP_MIN_CODE, help="最紧捏到的码值（捏头捏扁时约 13）")
    p.add_argument("--drips", type=int, default=5, help="滴数")
    p.add_argument("--drip-dwell", type=float, default=1.5, help="每滴后停留秒数")
    p.add_argument("--drip-speed", type=int, default=2, help="夹爪速度（1-10，慢一点容易出单滴）")
    p.add_argument("--titrate", action="store_true",
                   help="与 --live 一起用：夹起时吸水，平移到烧杯上方滴加，再放回原管、回拍照位（与 --preflight 一起用：查整条路线）")
    p.add_argument("--beaker-xy", type=float, nargs=2, default=(-297.0, -388.0),
                   help="目标烧杯轴线（右臂基座 mm）；默认 11-30 顶部相机测得的 250 ml 烧杯")
    p.add_argument("--beaker-rim", type=float, default=95.0, help="烧杯口离台面 mm（250 ml 约 95）")
    p.add_argument("--beaker-radius", type=float, default=34.0, help="烧杯口半径 mm")
    p.add_argument("--drip-offset", type=float, default=0.0, help="滴加点从烧杯轴线往右臂底座方向偏 mm（默认 0 = 正中）")
    p.add_argument("--carry-clear", type=float, default=20.0, help="平移时管尖高出管口/杯口 mm")
    p.add_argument("--no-straighten", dest="straighten", action="store_false",
                   help="不做扶正（夹爪不转向、对准捏头而不是管口圆心）")
    p.add_argument("--align-min", type=float, default=2.0, help="捏头偏离管口圆心小于此值就不转向/不平移 mm")
    p.add_argument("--max-lean", type=float, default=25.0, help="捏头偏离管口圆心超过此值视为认错 mm")
    p.add_argument("--max-across", type=float, default=3.0, help="转向后倾斜在夹爪不合拢方向上的残余上限 mm")
    p.add_argument("--retreat-in", type=float, default=0.0, help="竖直提起后再朝底座方向收回 mm（0 = 不收）")
    p.add_argument("--retreat-rise", type=float, default=0.9, help="收回时每 mm 升高多少 mm")
    p.add_argument("--tol", type=float, default=1.5)
    p.add_argument("--max-step", type=float, default=40.0)
    p.add_argument("--max-shift", type=float, default=70.0)
    p.add_argument("--max-iter", type=int, default=5)
    p.add_argument("--search-mm", type=float, default=70.0)
    p.add_argument("--min-tip", type=float, default=80.0, help="指尖离台面的最低高度 mm")
    p.add_argument("--radius", type=float, default=320.0, help="以拍照位为圆心的水平软限位 mm")
    return p


def _stop():
    try:
        from chem_demo.run_neck_pick import _stop_key
        return _stop_key()
    except Exception:  # noqa: BLE001 - no console when started in the background
        return False


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.save_centre_ref:
        src = args.save_centre_ref
        src = src / "touch_candidate.json" if src.is_dir() else src
        data = json.loads(src.read_text(encoding="utf-8"))
        if not data.get("cam_xyz"):
            raise SystemExit(f"{src} 里没有捏头坐标")
        data["saved"] = datetime.now().isoformat(timespec="seconds")
        CENTRE_REF.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"居中参考已存：{CENTRE_REF} <- {src}")
        return 0
    if args.until in ("touch", "scan") and not args.live:
        raise SystemExit("--until touch 只能和 --live 一起用")
    if args.stir:
        args.titrate = True           # same route as the titration: grasp, carry over the beaker, put back
    if args.titrate:
        if not (args.live or args.preflight):
            raise SystemExit("--titrate 只能和 --live 或 --preflight 一起用")
        if args.until != "lift":
            raise SystemExit("--titrate 不能和 --until 一起用")
        args.suck = not args.stir     # the rod is held firmly; only the dropper draws liquid
        # Lift = carry height above the grasp (the tip clears the tube mouth / beaker rim): the
        # preflight's generic lift check then uses the same height as the titration.
        args.lift = max(args.beaker_rim, TUBE_MOUTH_ABOVE_TABLE) + args.carry_clear - TIP_ABOVE_TABLE_IN_TUBE
    from chem_demo.bottle_observation import read_passive_robot_state
    from chem_demo.run_neck_pick import NeckArm
    from chem_demo.stations import near_photo
    from task_skills.run_cartesian_jog import DEFAULT_PROFILE, start_refusal, snap_down_rpy

    profile = json.loads(DEFAULT_PROFILE.read_text(encoding="utf-8"))
    states = {a: read_passive_robot_state(profile["arms"][a]["ip"]) for a in ("right", "left")}
    tag = ("preflight" if args.preflight else "putback" if args.put_back else "gohome" if args.go_home
           else "drip" if args.drip
           else "live-lift-stir" if args.stir else "live-lift-titrate" if args.titrate else f"live-{args.until}")
    out_dir = DATA / f"{tag}-{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log_line(f"记录目录 {out_dir}")
    for a, s in states.items():
        log_line(f"{a}: mode {s['mode']} pose {[round(v, 1) for v in s['pose']]}")
    if not near_photo("left", states["left"]["pose"]):
        log_line("左臂不在拍照位，拒绝启动（没有发送任何指令）")
        return 5
    from_hover = False
    if not (args.put_back or args.go_home or args.drip) and not near_photo("right", states["right"]["pose"]):
        here = [float(v) for v in states["right"]["pose"]]
        tilt = math.degrees(math.acos(float(np.clip(-pose_matrix([0, 0, 0, *here[3:6]])[2, 2], -1.0, 1.0))))
        from_hover = (os.environ.get("CHEM_FLOW_RIGHT_FROM_HOVER") == "1" and args.live and args.stir
                      and abs(here[2] - (TABLE + args.hover)) <= 3.0 and tilt <= 1.0)
        if not from_hover:
            log_line("右臂不在拍照位，拒绝启动（没有发送任何指令）")
            return 5
        log_line(f"右臂在上一段结束的悬停高度 {[round(v, 1) for v in here[:3]]}，直接从这里开始（结束时回拍照位）")
    problem = start_refusal(states["right"]["mode"])
    if problem:
        log_line(f"拒绝启动：{problem}")
        return 5

    arm = NeckArm(profile, "right", args.speed, log=log_line)
    pick = None
    result, code = "未开始", 1
    try:
        if args.preflight:
            coarse = coarse_from_top(args, out_dir)
            pick = DropperPick(arm, args, out_dir)
            pick.jog.rpy = snap_down_rpy(pick.jog.rpy)
            hover = [*coarse["xy"], TABLE + args.hover]
            legs, finals, tz = pick.jog._plan_travel(hover, "悬停点", "-")
            log_line(f"悬停点可达：{len(legs)} 段，平移高度 {tz:.0f}，到达关节 {[round(v, 1) for v in finals[-1]]}")
            hover_joints = list(finals[-1])
            pick.jog.xyz, pick.jog.joints = list(hover), list(finals[-1])
            grasp_z = TABLE + args.bulb_top - args.grip_depth   # 11-25 00:58 measured: tips 133 mm
            finals = pick.jog.check_route([[*coarse["xy"], grasp_z]])
            log_line(f"下降到假设抓取高度 Z={grasp_z:.0f} 可达，关节 {[round(v, 1) for v in finals[-1]]}")
            pick.jog.xyz, pick.jog.joints = [*coarse["xy"], grasp_z], list(finals[-1])
            base_rpy = list(pick.jog.rpy)
            # The straightening grasp turns the jaws onto the lean (any yaw within +-90 deg): check the
            # turn at the hover and the whole descent + lift at the turned yaws as well.
            for turn in ((0.0, 45.0, 90.0, -45.0, -90.0) if args.straighten else (0.0,)):
                rpy = [base_rpy[0], base_rpy[1], base_rpy[2] + turn]
                try:
                    seed = list(hover_joints)
                    for k in range(1, max(1, math.ceil(abs(turn) / 5.0)) + 1):
                        part = [base_rpy[0], base_rpy[1], base_rpy[2] + turn * k / max(1, math.ceil(abs(turn) / 5.0))]
                        seed = pick.jog.check(list(hover), part, seed)
                    pick.jog.rpy, pick.jog.xyz, pick.jog.joints = rpy, list(hover), seed
                    finals = pick.jog.check_route([[*coarse["xy"], grasp_z]])
                    pick.jog.xyz, pick.jog.joints = [*coarse["xy"], grasp_z], list(finals[-1])
                    lo, hi = grasp_z, 560.0     # highest reachable flange Z straight above the bulb
                    while hi - lo > 2.0:
                        mid = (lo + hi) / 2
                        try:
                            pick.arm.plan([*coarse["xy"], mid], rpy, pick.jog.joints)
                            lo = mid
                        except RuntimeError:
                            hi = mid
                    up = [*coarse["xy"], grasp_z + args.lift]
                    legs = [up] + ([pick.retreat_point(up)] if args.retreat_in > 0 else [])
                    pick.jog.check_route(legs)
                    log_line(f"夹爪转 {turn:+.0f}°：转向可达，下降+竖直提起 {args.lift:.0f} mm 可达"
                             f"（最高法兰 Z≈{lo:.0f}，最多提 {lo - grasp_z:.0f} mm）")
                except Exception as error:  # noqa: BLE001 - report every yaw
                    log_line(f"夹爪转 {turn:+.0f}°：不可达 —— {error}")
                    if turn == 0.0:
                        raise
            pick.jog.rpy = base_rpy
            if args.titrate:
                tips = args.bulb_top - args.grip_depth
                for turn in ((0.0, 45.0, 90.0, -45.0, -90.0) if args.straighten else (0.0,)):
                    rpy = [base_rpy[0], base_rpy[1], base_rpy[2] + turn]
                    carry = pick.titration_plan(tips, rpy)
                    try:
                        seed = list(hover_joints)
                        for k in range(1, max(1, math.ceil(abs(turn) / 5.0)) + 1):
                            part = [base_rpy[0], base_rpy[1], base_rpy[2] + turn * k / max(1, math.ceil(abs(turn) / 5.0))]
                            seed = pick.jog.check(list(hover), part, seed)
                        pick.jog.rpy, pick.jog.xyz, pick.jog.joints = rpy, list(hover), seed
                        cz = carry["carry_z"]
                        dz = carry["drip_z"]
                        ex = pick.plan_exit(carry, [*coarse["xy"], cz], rpy)
                        pick.jog.check_route([[*coarse["xy"], grasp_z], [*coarse["xy"], cz], ex,
                                              [*carry["flange_xy"], dz], ex, [*coarse["xy"], cz], [*coarse["xy"], grasp_z]])
                        top = dz
                        while True:   # margin above the carry height at the drip point
                            try:
                                pick.arm.plan([*carry["flange_xy"], top + 2.0], rpy, pick.jog.joints)
                                top += 2.0
                                if top > dz + 80:
                                    break
                            except RuntimeError:
                                break
                        log_line(f"滴定 夹爪转 {turn:+.0f}°：抓取 -> 提到 Z={cz:.0f}（管尖离台面约 "
                                 f"{carry['tip_above_table_carrying']:.0f}）-> 斜向下到烧杯中心上方 {carry['flange_xy']} Z={dz:.0f}"
                                 f"（管尖高出杯口 {carry['tip_above_rim_at_drip']:.0f}）-> 回来 -> 放回 可达；滴加点上方余量 ≥{top - dz:.0f} mm")
                        if args.stir:
                            # carry["tip_below_tips_mm"] assumes the rod rests on the tube bottom (as the dropper)
                            sp = pick.stir_plan(carry)
                            saved = (list(pick.jog.xyz), list(pick.jog.joints))
                            over = [*carry["flange_xy"], dz]
                            pick.jog.xyz, pick.jog.joints = over, pick.arm.plan(over, rpy, pick.jog.joints)
                            pick.jog.check_route([sp["down"], *sp["circle"], sp["down"], over])
                            pick.jog.xyz, pick.jog.joints = saved
                            log_line(f"搅拌 夹爪转 {turn:+.0f}°：伸进烧杯 {sp['drop_mm']:.0f} mm（棒尖离台面 "
                                     f"{sp['tip_above_table']:.0f}，指尖离台面 {sp['tips_above_table']:.0f}）+ "
                                     f"{sp['laps']} 圈 r={sp['radius']:.0f} mm 可达")
                        pick.log.setdefault("titration_preflight", []).append({"turn": turn, **carry, "margin_mm": top - dz})
                    except Exception as error:  # noqa: BLE001 - report every yaw
                        log_line(f"滴定 夹爪转 {turn:+.0f}°：不可达 —— {error}")
                        if turn == 0.0:
                            raise
                pick.jog.rpy = base_rpy
            pick.jog.xyz, pick.jog.joints = list(hover), list(hover_joints)
            pick.jog.check_route([list(pick.start_pose[:3])])
            log_line("从悬停点直线回拍照位可达")
            result, code = "预检完成（未动）", 0
            pick.log["coarse"] = coarse
            return code
        if args.drip:
            runs = sorted(DATA.glob("live-lift-*/dropper_run.json"), key=lambda q: q.stat().st_mtime)
            saved = json.loads(runs[-1].read_text(encoding="utf-8")) if runs else {}
            here = [float(v) for v in states["right"]["pose"]]
            if "lifted_pose" not in saved or math.dist(here[:3], saved["lifted_pose"][:3]) > 3.0:
                raise RuntimeError("右臂不在上次提起滴管的位置，不滴加")
            arm.open_session(home=False)
            pick = DropperPick(arm, args, out_dir, stop_pressed=_stop)
            start = int(arm.gripper_position())
            target, done = start, []
            for i in range(1, args.drips + 1):
                target = max(args.drip_min, target - args.drip_step)
                fb = pick.grip(target, args.drip_speed, f"第 {i} 滴：捏紧到 {target}")
                done.append(int(fb.get("final", target)))
                time.sleep(args.drip_dwell)
                if target <= args.drip_min:
                    log_line(f"已捏到最紧 {args.drip_min}，停止")
                    break
            pick.log["drip"] = {"start_code": start, "reached": done, **{k: getattr(args, k) for k in
                                ("drip_step", "drip_min", "drips", "drip_dwell", "drip_speed")}}
            result, code = f"滴加 {len(done)} 滴完成（夹爪 {start} -> {done[-1] if done else start}，中间不松）", 0
            return code
        if args.go_home:
            from chem_demo.stations import photo_pose
            here = [float(v) for v in states["right"]["pose"]]
            photo_xyz, photo_rpy = photo_pose("right")
            low = here[2] < TABLE + args.hover - 2.0
            if low and here[2] < TABLE + args.min_tip:
                raise RuntimeError(f"右臂指尖离台面 {here[2] - TABLE:.0f} mm，太低，不自动回位")
            arm.open_session(home=False)
            if low and arm.gripper_position() < GRIPPER_OPEN - 60:
                raise RuntimeError("右臂在悬停高度以下且夹爪未张开（可能夹着或卡着东西），不自动回位")
            pick = DropperPick(arm, args, out_dir, stop_pressed=_stop)
            pick.jog.limits.z_max = max(pick.jog.limits.z_max, photo_xyz[2] + 5.0, here[2] + 5.0)
            pick.jog.limits.center = tuple(photo_xyz[:2])
            if low:   # jaws already open: straight up is the way it came down
                pick.straight([here[0], here[1], TABLE + args.hover], "竖直升到悬停高度")
            pick.grip(GRIPPER_OPEN, 10, "张开")
            pick.restore_yaw(photo_rpy)
            pick.straight(list(photo_xyz), "直线回拍照位")
            result, code = "已回拍照位", 0
            return code
        if args.put_back:
            runs = sorted(DATA.glob("live-lift-*/dropper_run.json"))
            if not runs:
                raise RuntimeError("找不到上次提起的记录")
            saved = json.loads(runs[-1].read_text(encoding="utf-8"))
            if "lifted_pose" not in saved:
                raise RuntimeError(f"{runs[-1]} 没有提起记录")
            arm.open_session(home=False)
            pick = DropperPick(arm, args, out_dir, stop_pressed=_stop)
            pick.jog.limits.z_max = max(pick.jog.limits.z_max, saved["start_pose"][2] + 5)
            pick.jog.limits.center = tuple(saved["start_pose"][:2])
            result = pick.put_back(saved)
            code = 0
            return code
        coarse = coarse_from_top(args, out_dir)
        arm.open_session(home=False)
        arm.set_linear_speed(args.speed)
        pick = DropperPick(arm, args, out_dir, stop_pressed=_stop)
        if from_hover:
            from chem_demo.stations import photo_pose
            photo_xyz, photo_rpy = photo_pose("right")
            pick.start_pose = [*map(float, photo_xyz), *map(float, photo_rpy)]
            pick.home_override = list(pick.start_pose[:3])
            pick.log["start_pose"] = pick.start_pose
            pick.jog.limits.z_max = max(pick.jog.limits.z_max, photo_xyz[2] + 5.0)
            pick.jog.limits.center = tuple(photo_xyz[:2])
        result = pick.run(coarse)
        code = 0
        if args.titrate:
            if result != "提起":
                code = 1
                result = f"{result}：没有去滴加（右臂停在提起位置）"
            else:
                result = pick.titrate()
    except Exception as error:  # noqa: BLE001 - report, keep the arm where it stopped, then disable
        result, code = f"中止：{type(error).__name__}: {error}", 1
        log_line(f"已中止，机械臂停在当前位置：{error}")
        try:
            if arm.session_open:
                arm.stop()
        except Exception:  # noqa: BLE001
            pass
    finally:
        if pick is not None and pick.camera is not None:
            try:
                pick.camera.close()
            except Exception:  # noqa: BLE001
                pass
        arm.close()
        if pick is not None:
            pick.log.update(end=datetime.now().isoformat(timespec="seconds"), result=result)
            pick.save()
        log_line(f"结果：{result}；记录 {out_dir}")
    return code


if __name__ == "__main__":
    sys.exit(main())
