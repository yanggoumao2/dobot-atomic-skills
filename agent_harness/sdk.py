"""Bench SDK: what the coding agent imports. Client only: numpy + the standard library.

    from agent_harness import sdk
    sdk.connect("http://127.0.0.1:18790")            # through ssh -L; or set BENCH_URL
    obs = sdk.get_observation("top")                 # saves rgb (+ depth .npy) to the run folder
    res = sdk.segment_sam3_text_prompt(obs, "glass beaker")
    pts = sdk.convert_depth_to_pointcloud(obs, res["masks"][0]["mask"])    # Nx3, world frame, mm
    sdk.goto_pose("right", [-300, -300, 400], [180, 0, 90], speed=10)

Frames: world = right-arm base frame, mm; rpy = [rx, ry, rz] degrees with R = Rz(rz) Ry(ry) Rx(rx)
(controller convention). Z is real controller Z of the flange (Tool0); the closed fingertips are 180 mm
below the flange for a tool pointing down. Every pose you send for either arm is a WORLD pose.

Motion calls never raise on a refusal: they return ``{"ok": False, "refused": True, "reason": ..,
"detail": .., "hint": ..}``. Check ``result["ok"]``. Call ``configure(raise_on_refusal=True)`` to raise
``BenchRefused`` instead. Transport failures raise ``BenchError``. Every call is logged to
``<run_dir>/calls.jsonl``; images land in ``<run_dir>/images``.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import frames as _F

__all__ = ["connect", "configure", "get_info", "get_observation", "segment_sam3_text_prompt", "segment_sam3_point_prompt",
           "point_prompt_molmo", "convert_depth_to_pointcloud", "pixel_to_world", "world_to_pixel", "get_state",
           "forward_kinematics", "solve_ik", "goto_pose", "move_waypoints", "move_joints", "validate_motion", "open_gripper",
           "close_gripper", "stop", "get_scene", "set_obstacles", "load_rgb", "pose_to_matrix", "matrix_to_pose",
           "rpy_to_matrix", "matrix_to_rpy", "BenchError", "BenchRefused", "run_dir"]


class BenchError(RuntimeError):
    """Transport or server failure (not a refusal)."""


class BenchRefused(BenchError):
    def __init__(self, result: dict):
        super().__init__(f"{result.get('reason')}: {result.get('detail')}")
        self.result = result


# -------------------------------------------------------------------------------- pose helpers
rpy_to_matrix = _F.rot_from_rpy
matrix_to_rpy = _F.rpy_from_rot
pose_to_matrix = _F.pose_to_matrix
matrix_to_pose = _F.matrix_to_pose


class _Client:
    def __init__(self, url: str | None = None, run_dir: str | os.PathLike | None = None, raise_on_refusal: bool = False, timeout: float = 120.0):
        self.url = (url or os.environ.get("BENCH_URL") or "http://127.0.0.1:18790").rstrip("/")
        given = run_dir or os.environ.get("BENCH_RUN_DIR")
        self.run_dir = Path(given) if given else Path("agent_runs") / time.strftime("run-%Y%m%d_%H%M%S")
        (self.run_dir / "images").mkdir(parents=True, exist_ok=True)
        self.raise_on_refusal = raise_on_refusal
        self.timeout = timeout
        self.n = 0

    def call(self, name: str, params: dict, timeout: float | None = None) -> dict:
        t = time.time()
        body = json.dumps(params, default=_json_default).encode()
        req = urllib.request.Request(f"{self.url}/api/{name}", data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                out = json.loads(resp.read().decode())
        except urllib.error.HTTPError as error:
            raise BenchError(f"{name}: HTTP {error.code} {error.read()[:300]!r}") from None
        except (urllib.error.URLError, OSError, TimeoutError) as error:
            raise BenchError(f"cannot reach the bench server at {self.url} ({error}). Is the ssh -L tunnel up and the server running?") from None
        self._log(name, params, out, time.time() - t)
        if self.raise_on_refusal and out.get("ok") is False and out.get("refused", True):
            raise BenchRefused(out)
        return out

    def _log(self, name: str, params: dict, out: dict, dt: float) -> None:
        def elide(o):
            if isinstance(o, str) and len(o) > 300:
                return f"<{len(o)} chars>"
            if isinstance(o, dict):
                return {k: elide(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [elide(v) for v in o[:40]]
            return o
        with open(self.run_dir / "calls.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time(), 3), "dt_s": round(dt, 3), "call": name, "args": elide(params), "result": elide(out)},
                               ensure_ascii=False, default=_json_default) + "\n")


def _json_default(o: Any):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(type(o).__name__)


_client: _Client | None = None


def connect(url: str | None = None, run_dir: str | os.PathLike | None = None, raise_on_refusal: bool = False, timeout: float = 120.0) -> dict:
    """Connect (default http://127.0.0.1:18790 or $BENCH_URL), create the run folder, return server info."""
    global _client
    _client = _Client(url, run_dir, raise_on_refusal, timeout)
    info = _client.call("ping", {})
    return info


def configure(raise_on_refusal: bool | None = None, timeout: float | None = None) -> None:
    c = _c()
    if raise_on_refusal is not None:
        c.raise_on_refusal = raise_on_refusal
    if timeout is not None:
        c.timeout = timeout


def _c() -> _Client:
    global _client
    if _client is None:
        _client = _Client()
        _client.call("ping", {})
    return _client


def run_dir() -> Path:
    return _c().run_dir


def get_info() -> dict:
    """Frames, limits (speed cap, workspace box, clearances), calibration notes, registered scene, gripper codes."""
    return _c().call("info", {})


# -------------------------------------------------------------------------------- observations
def get_observation(camera: str) -> dict:
    """Capture one frame. camera in {"top", "left_wrist", "right_wrist", "front"}.

    Returns a dict: obs_id, camera, timestamp, rgb_path (PNG, BGR-correct standard image), depth_path (float32
    .npy in mm, 0 = invalid; None for the front camera), width, height, K (3x3), dist (5), T_world_cam (4x4, mm,
    camera -> world; None if uncalibrated), calibrated, notes, arm_states. Images are undistorted by K+dist
    (top camera: use dist; wrist: dist is zero). Wrist cameras move: T_world_cam is for the arm pose at capture.
    The top camera sees the platform from above; its depth is a resized aligned D405 depth (see notes).
    """
    c = _c()
    out = c.call("observe", {"camera": camera}, timeout=max(c.timeout, 120.0))
    if not out.get("ok"):
        return out
    stem = c.run_dir / "images" / out["obs_id"]
    rgb_path = Path(f"{stem}.png")
    rgb_path.write_bytes(base64.b64decode(out.pop("rgb_png_b64")))
    depth_path = None
    if out.get("depth_npz_b64"):
        depth = np.load(io.BytesIO(zlib.decompress(base64.b64decode(out.pop("depth_npz_b64")))))
        depth_path = Path(f"{stem}_depth.npy")
        np.save(depth_path, depth)
    out.pop("depth_npz_b64", None)
    out["rgb_path"], out["depth_path"] = str(rgb_path), None if depth_path is None else str(depth_path)
    out["K"] = None if out["K"] is None else np.array(out["K"], float)
    out["dist"] = None if out["dist"] is None else np.array(out["dist"], float)
    out["T_world_cam"] = None if out["T_world_cam"] is None else np.array(out["T_world_cam"], float)
    return out


def load_rgb(obs: dict) -> np.ndarray:
    """RGB uint8 (H, W, 3) of an observation; needs Pillow or OpenCV installed."""
    try:
        from PIL import Image
        return np.array(Image.open(obs["rgb_path"]).convert("RGB"))
    except ImportError:
        import cv2
        return cv2.imread(obs["rgb_path"])[:, :, ::-1]


def _as_obs(camera_or_obs: str | dict) -> dict:
    if isinstance(camera_or_obs, str):
        obs = get_observation(camera_or_obs)
        if not obs.get("ok", True) or "obs_id" not in obs:
            raise BenchError(f"observation failed: {obs}")
        return obs
    return camera_or_obs


def _unpack_masks(out: dict, obs: dict) -> dict:
    c = _c()
    masks = []
    h, w = obs["height"], obs["width"]
    for m in out.get("masks", []):
        flat = np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(m["mask_packed_b64"])), np.uint8))[:h * w]
        arr = flat.reshape(h, w).astype(bool)
        path = c.run_dir / "images" / f"{obs['obs_id']}_{int(time.time() * 1000)}_mask{m['index']}.png"
        path.write_bytes(base64.b64decode(m["mask_png_b64"]))
        masks.append({"index": m["index"], "box": m["box"], "score": m["score"], "area_px": m["area_px"], "mask": arr, "mask_path": str(path)})
    return {"ok": out.get("ok", True), "obs": obs, "obs_id": obs["obs_id"], "count": len(masks), "masks": masks, "stub": out.get("stub", False)}


def segment_sam3_text_prompt(camera_or_obs: str | dict, text: str, threshold: float | None = None) -> dict:
    """SAM3 text-prompted instance masks. Returns {"masks": [{"mask" (bool HxW), "mask_path", "box" [x0,y0,x1,y1], "score", "area_px"}], "obs"}.
    Masks are in the original image resolution of the observation. Pass an observation dict (re-use it for depth) or a camera name."""
    obs = _as_obs(camera_or_obs)
    out = _c().call("segment_text", {"obs_id": obs["obs_id"], "prompt": text, "threshold": threshold}, timeout=300)
    return _unpack_masks(out, obs) if out.get("ok") else out


def segment_sam3_point_prompt(obs: dict, points: Sequence[Sequence[float]], labels: Sequence[int] | None = None) -> dict:
    """SAM3 point-prompted mask. points = [[u, v], ...] pixels; labels 1 = foreground (default), 0 = background."""
    out = _c().call("segment_points", {"obs_id": obs["obs_id"], "points": [list(map(float, p)) for p in points],
                                       "labels": None if labels is None else [int(v) for v in labels]}, timeout=300)
    return _unpack_masks(out, obs) if out.get("ok") else out


def point_prompt_molmo(obs: dict, text: str) -> dict:
    """Molmo pointing: returns {"points": [[u, v], ...] (pixels), "raw_text", "out_of_image"}."""
    return _c().call("molmo_point", {"obs_id": obs["obs_id"], "prompt": text}, timeout=300)


# -------------------------------------------------------------------------------- geometry from images
def _depth(obs: dict) -> np.ndarray:
    if not obs.get("depth_path"):
        raise BenchError(f"observation {obs.get('obs_id')} has no depth")
    return np.load(obs["depth_path"])


def _mask_array(mask) -> np.ndarray | None:
    if mask is None:
        return None
    if isinstance(mask, dict):
        mask = mask["mask"]
    if isinstance(mask, (str, os.PathLike)):
        try:
            from PIL import Image
            return np.array(Image.open(mask).convert("L")) > 0
        except ImportError as error:
            raise BenchError("loading a mask from a file needs Pillow; pass the mask array instead") from error
    return np.asarray(mask).astype(bool)


def convert_depth_to_pointcloud(obs: dict, mask=None, frame: str = "world", stride: int = 1, min_depth_mm: float = 50.0,
                                max_depth_mm: float = 3000.0) -> np.ndarray:
    """Nx3 points in mm: frame="world" (right-base frame, needs a calibrated observation) or "camera".
    ``mask`` = bool array, a mask dict from segment_*, or a PNG path. Invalid (0) depth and points outside
    [min_depth_mm, max_depth_mm] are dropped. Glass returns no depth: masks of transparent objects often have few points;
    use pixel_to_world(..., z=plane height) or the depth of the surface around them."""
    depth = _depth(obs)
    m = _mask_array(mask)
    h, w = depth.shape
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    keep = (depth[vs, us] >= min_depth_mm) & (depth[vs, us] <= max_depth_mm)
    if m is not None:
        keep &= m[vs, us]
    u, v, z = us[keep].astype(float), vs[keep].astype(float), depth[vs, us][keep].astype(float)
    cam = _F.backproject_depth(np.column_stack([u, v]), z, obs["K"], obs["dist"])
    if frame == "camera":
        return cam
    if obs.get("T_world_cam") is None:
        raise BenchError(f"{obs['camera']} observation has no T_world_cam (not calibrated): use frame='camera'")
    return _F.transform_points(obs["T_world_cam"], cam)


def pixel_to_world(obs: dict, u: float, v: float, z: float | None = None, window: int = 2) -> list[float] | None:
    """World point (mm) of pixel (u, v). With ``z`` given: intersection of the pixel ray with the horizontal plane Z = z
    (use the table height, ~60 mm, or a rim height). Without: median depth in a (2*window+1)^2 patch. None if no valid depth."""
    if obs.get("T_world_cam") is None:
        raise BenchError(f"{obs['camera']} observation has no T_world_cam (not calibrated)")
    if z is not None:
        p = _F.ray_plane_world(u, v, obs["K"], obs["dist"], obs["T_world_cam"], float(z))
        return None if p is None else [float(x) for x in p]
    depth = _depth(obs)
    iu, iv = int(round(u)), int(round(v))
    patch = depth[max(0, iv - window):iv + window + 1, max(0, iu - window):iu + window + 1]
    patch = patch[patch > 0]
    if patch.size == 0:
        return None
    pt = _F.backproject_depth(np.array([[u, v]]), np.array([np.median(patch)]), obs["K"], obs["dist"])
    return [float(x) for x in _F.transform_points(obs["T_world_cam"], pt)[0]]


def world_to_pixel(obs: dict, xyz: Sequence[float]) -> list[float] | None:
    """Pixel (u, v) of a world point (pinhole + the observation's distortion). None if behind the camera."""
    if obs.get("T_world_cam") is None:
        raise BenchError("observation has no T_world_cam")
    p = _F.invert(obs["T_world_cam"]) @ np.array([*map(float, xyz), 1.0])
    if p[2] <= 1e-6:
        return None
    x, y = p[0] / p[2], p[1] / p[2]
    K, d = obs["K"], np.zeros(5)
    if obs.get("dist") is not None:
        d[:len(obs["dist"])] = obs["dist"][:5]
    k1, k2, p1, p2, k3 = d
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    xd = x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)
    yd = y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y
    return [float(K[0, 0] * xd + K[0, 2]), float(K[1, 1] * yd + K[1, 2])]


# -------------------------------------------------------------------------------- state / kinematics
def get_state(arm: str) -> dict:
    """{"joints" (deg), "tcp_world" {xyz, rpy}, "tcp_base" (arm's own base), "gripper" {code 0..255 (255 open), width_mm, open},
    "mode", "enabled", "error"}. The first call may open the gripper serial port."""
    return _c().call("state", {"arm": arm})


def forward_kinematics(arm: str, joints: Sequence[float]) -> dict:
    """TCP of ``joints`` (deg): {"tcp_world", "tcp_base"}."""
    return _c().call("fk", {"arm": arm, "joints": list(map(float, joints))})


def solve_ik(arm: str, xyz: Sequence[float], rpy: Sequence[float], seed: Sequence[float] | None = None, payload: dict | None = None) -> dict:
    """IK for a WORLD pose. {"ok", "reachable", "joints", "safe", "unsafe_reason"/"unsafe_detail"}. Seed defaults to the current joints
    (the solver stays on that branch). ``safe`` runs the collision/limit checks on the single pose (not the path)."""
    return _c().call("ik", {"arm": arm, "xyz": list(map(float, xyz)), "rpy": list(map(float, rpy)),
                            "seed": None if seed is None else list(map(float, seed)), "payload": payload})


# -------------------------------------------------------------------------------- motion
def goto_pose(arm: str, xyz: Sequence[float], rpy: Sequence[float], speed: float | None = None, payload: dict | None = None, blend: int = 0) -> dict:
    """Straight-line (MovL) move of the flange to a WORLD pose. ``speed`` = controller speed percent (default 10, server cap 30).
    ``payload`` = {"start_mm", "end_mm", "radius_mm"}: a held object along tool Z from the flange, included in the collision checks.
    The whole straight path is IK/limit/collision checked before the arm moves. A declared payload is remembered for that arm until its gripper opens (pass ``payload={}`` to clear it); the other arm's checks include it. Returns {"ok", "error_mm", "state", ...} or a refusal."""
    return _c().call("goto_pose", {"arm": arm, "xyz": list(map(float, xyz)), "rpy": list(map(float, rpy)), "speed": speed, "payload": payload,
                                   "blend": blend}, timeout=1800)


def move_waypoints(arm: str, waypoints: Sequence[tuple[Sequence[float], Sequence[float]]], speed: float | None = None,
                   payload: dict | None = None, blend: int = 0) -> dict:
    """Queued continuous move through WORLD (xyz, rpy) waypoints. All legs are validated first; nothing moves if any leg is refused
    (``waypoint_index`` says which). Legs are queued and each is checked as an exact straight line. ``blend`` > 0 is refused (``blend_not_allowed``): blending rounds corners the checks do not cover."""
    return _c().call("move_waypoints", {"arm": arm, "waypoints": [[list(map(float, a)), list(map(float, b))] for a, b in waypoints],
                                        "speed": speed, "payload": payload, "blend": blend}, timeout=1800)


def move_joints(arm: str, joints: Sequence[float], speed: float | None = None, payload: dict | None = None) -> dict:
    """Joint-interpolated move (JointMovJ) to ``joints`` (deg). The joint-space path is sampled and checked like a Cartesian one."""
    return _c().call("move_joints", {"arm": arm, "joints": list(map(float, joints)), "speed": speed, "payload": payload}, timeout=1800)


def validate_motion(arm: str, waypoints=None, joints=None, speed: float | None = None, payload: dict | None = None,
                    start_joints=None) -> dict:
    """Dry run of goto_pose/move_waypoints (pass waypoints) or move_joints (pass joints): same checks, nothing moves.
    ``start_joints``: check the path as if the arm started at these joints (e.g. ``end_joints`` of the previous dry run), so the
    stages after a grasp can be validated before anything moves. The start pose itself is also checked."""
    return _c().call("validate", {"arm": arm, "waypoints": None if waypoints is None else [[list(map(float, a)), list(map(float, b))] for a, b in waypoints],
                                  "joints": None if joints is None else list(map(float, joints)), "speed": speed, "payload": payload,
                                  "start_joints": None if start_joints is None else list(map(float, start_joints))})


def open_gripper(arm: str, speed: int | None = None) -> dict:
    """Open fully (code 255, 91.6 mm between pads)."""
    return _c().call("open_gripper", {"arm": arm, "speed": speed}, timeout=60)


def close_gripper(arm: str, code_or_width: float | None = None, *, code: int | None = None, width_mm: float | None = None, speed: int | None = None) -> dict:
    """Close to a jaw code (0 = fully closed .. 255 = open) or to a width in mm: ``close_gripper("right", code=120)`` or ``width_mm=45``.
    A bare positional number is read as a CODE. Returns start/target/final codes and width; final stopping short of the target
    means something is between the pads (feedback only, not proof of a grasp)."""
    if code_or_width is not None:
        if code is not None or width_mm is not None:
            raise ValueError("give the value once")
        code = int(code_or_width)
    return _c().call("close_gripper", {"arm": arm, "code": code, "width_mm": width_mm, "speed": speed}, timeout=60)


def stop(latch: bool = False) -> dict:
    """Stop motion now (StopScript on both arms; the arms stay enabled and holding). ``latch=True`` also creates the STOP file so every later
    motion/gripper call is refused until a human deletes it."""
    return _c().call("stop", {"latch": latch}, timeout=20)


def get_scene() -> dict:
    """Registered obstacles (static furniture + yours), table height, far partition."""
    return _c().call("get_scene", {})


def set_obstacles(obstacles: Sequence[dict]) -> dict:
    """Replace YOUR registered obstacles (the static furniture stays unless an entry has its name, e.g. "rack").
    Each: {"name", "x", "y", "radius", "z_bottom", "z_top"[, "allow_links": ["fingers", "gripper"]][, "clearance_mm": 5..]}
    as vertical cylinders in world mm. Objects you mean to grasp should list the links allowed to touch them.
    ``clearance_mm`` (default 12, floor 5) is for MEASURED obstacles only. A payload inside the footprint of an obstacle
    that allows "payload" is not checked against the table there (a rod resting in its tube)."""
    return _c().call("set_obstacles", {"obstacles": list(obstacles)})
