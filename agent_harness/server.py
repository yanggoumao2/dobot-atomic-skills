"""HTTP/JSON service that owns the bench hardware (or its simulator) for the agent SDK.

    python -m agent_harness.server --backend fake --port 18790
    python -m agent_harness.server --backend live --allow-live --port 18790     # real arms; see README.md

Binds to 127.0.0.1 only unless --host is given; the Windows client reaches it through ``ssh -L``.
Every endpoint is ``POST /api/<name>`` with a JSON body and answers HTTP 200 with a JSON body: a
refused or failed command is data (``ok: false`` + ``reason``), not an HTTP error. Every call is
logged to ``<run dir>/calls.jsonl`` and every image saved under ``<run dir>/images``.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import signal
import sys
import threading
import time
import traceback
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import frames as F
from . import kin
from .backends import CAMERAS, GRIP_OPEN, MM_PER_CODE, Backend, FakeBackend, IKError, MotionAborted
from .calib import ROOT, Calibration
from .limits import Limits
from .perception_client import PerceptionClient, PerceptionError, StubPerception, decode_mask, encode_png, encode_mask_png, pack_mask
from .scene import Scene
from .validator import ARMS, Plan, Refused, Validator, _pose_dict

DEFAULT_RUN_ROOT = ROOT / "calibration-data" / "agent-harness"     # git-ignored, like all demo run data
MAX_OBS = 64


def _jsonable(o: Any) -> Any:
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o).__name__}")


def _elide(o: Any) -> Any:
    """Copy for the log: long strings (base64 images) replaced by their length."""
    if isinstance(o, str) and len(o) > 300:
        return f"<{len(o)} chars>"
    if isinstance(o, dict):
        return {k: _elide(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_elide(v) for v in o] if len(o) <= 60 else [*[_elide(v) for v in o[:20]], f"... {len(o)} items"]
    return o


class HarnessService:
    def __init__(self, backend: Backend, calib: Calibration, limits: Limits, run_root: Path,
                 perception: PerceptionClient | StubPerception, log: Callable[[str], None] = print):
        self.backend, self.calib, self.limits, self.perception, self.log = backend, calib, limits, perception, log
        self.run_root = Path(run_root)
        self.run_dir = self.run_root / time.strftime("run-%Y%m%d_%H%M%S")
        (self.run_dir / "images").mkdir(parents=True, exist_ok=True)
        self.scene = Scene(limits)
        self.validator = Validator(backend, calib, self.scene, limits, self.run_root)
        self.hw_lock = threading.RLock()
        self.log_lock = threading.Lock()
        self.stop_seq = 0                    # bumped by every stop(); requests that arrived before the latest stop never move
        self.stop_lock = threading.Lock()
        self._tl = threading.local()
        self.obs: dict[str, dict] = {}
        self.counter = 0
        self.t0 = time.time()
        self.observe_only = False            # --observe-only: refuse every motion and gripper command (rehearsals)

    ACTUATING = frozenset({"goto_pose", "move_waypoints", "move_joints", "open_gripper", "close_gripper"})

    # ------------------------------------------------------------------ dispatch + logging
    def handle(self, name: str, params: dict) -> dict:
        t = time.time()
        self._tl.seq = self.stop_seq         # stop generation at the moment this request arrived
        try:
            fn = getattr(self, f"api_{name}", None)
            if self.observe_only and name in self.ACTUATING:
                raise Refused("observe_only", f"this server runs with --observe-only: {name} is refused, nothing moved",
                              hint="This session is a look-and-plan rehearsal. Use validate_motion to check a plan instead of executing it.")
            if fn is None:
                out = {"ok": False, "reason": "unknown_endpoint", "detail": f"no endpoint {name!r}"}
            else:
                out = fn(**params)
        except Refused as r:
            out = r.to_dict()
        except PerceptionError as e:
            out = {"ok": False, "refused": False, "reason": e.reason, "detail": e.detail}
        except TypeError as e:
            out = {"ok": False, "reason": "bad_input", "detail": f"bad parameters for {name}: {e}"}
        except Exception as e:  # noqa: BLE001
            out = {"ok": False, "refused": False, "reason": "server_error", "detail": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc(limit=4)}
        out = json.loads(json.dumps(out, default=_jsonable))
        with self.log_lock:
            with open(self.run_dir / "calls.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": round(t, 3), "dt_s": round(time.time() - t, 3), "endpoint": name, "request": _elide(params),
                                    "response": _elide(out)}, ensure_ascii=False, default=_jsonable) + "\n")
        return out

    # ------------------------------------------------------------------ info
    def api_ping(self) -> dict:
        return {"ok": True, "backend": self.backend.name, "observe_only": self.observe_only, "uptime_s": round(time.time() - self.t0, 1), "run_dir": str(self.run_dir),
                "stop_file": (self.run_root / self.limits.stop_file).exists()}

    def api_info(self) -> dict:
        return {"ok": True, "backend": self.backend.name, "live": self.backend.live, "observe_only": self.observe_only, "run_dir": str(self.run_dir),
                "frames": "world = right-arm base frame, mm, rpy degrees R=Rz(rz)Ry(ry)Rx(rx), real controller Z (flange)",
                "arms": list(ARMS), "cameras": list(CAMERAS), "limits": self.limits.to_json(),
                "calibration": self.calib.describe(), "scene": self.scene.describe(),
                "stop_file": str(self.run_root / self.limits.stop_file),
                "gripper": {"open_code": GRIP_OPEN, "closed_code": 0, "mm_per_code": MM_PER_CODE},
                "perception": getattr(self.perception, "name", "http")}

    # ------------------------------------------------------------------ cameras
    def api_observe(self, camera: str) -> dict:
        if camera not in CAMERAS:
            raise Refused("bad_input", f"camera must be one of {CAMERAS}")
        with self.hw_lock:
            cap = self.backend.capture(camera)
            arms = {a: self._state_brief(a) for a in ARMS}
        color = cap["color"]
        h, w = color.shape[:2]
        self.counter += 1
        obs_id = f"{camera}-{self.counter:04d}"
        png = encode_png(color)
        (self.run_dir / "images" / f"{obs_id}.png").write_bytes(png)
        depth_b64 = None
        if cap.get("depth") is not None:
            buf = BytesIO()
            np.save(buf, cap["depth"].astype(np.float32))
            depth_b64 = base64.b64encode(zlib.compress(buf.getvalue(), 3)).decode()
            np.save(self.run_dir / "images" / f"{obs_id}_depth.npy", cap["depth"].astype(np.float32))
        T = cap.get("T_world_cam")
        meta = {"obs_id": obs_id, "camera": camera, "timestamp": time.time(), "width": w, "height": h,
                "K": None if cap.get("K") is None else np.asarray(cap["K"]).tolist(),
                "dist": None if cap.get("dist") is None else np.asarray(cap["dist"]).reshape(-1).tolist(),
                "T_world_cam": None if T is None else np.asarray(T).tolist(),
                "calibrated": T is not None, "has_depth": depth_b64 is not None, "notes": cap.get("notes", []),
                "arm_states": arms, "backend": self.backend.name}
        self.obs[obs_id] = {"png": png, "shape": (h, w), "meta": meta}
        while len(self.obs) > MAX_OBS:
            self.obs.pop(next(iter(self.obs)))
        return {"ok": True, **meta, "rgb_png_b64": base64.b64encode(png).decode(), "depth_npz_b64": depth_b64}

    def _obs(self, obs_id: str) -> dict:
        if obs_id not in self.obs:
            raise Refused("unknown_obs", f"observation {obs_id!r} not on the server (kept: last {MAX_OBS}); call get_observation again")
        return self.obs[obs_id]

    def _masks_out(self, obs_id: str, raw: dict) -> dict:
        o = self._obs(obs_id)
        masks = []
        for i, entry in enumerate((raw.get("masks") or [])[:20]):
            m = decode_mask(entry, o["shape"])
            png = encode_mask_png(m)
            (self.run_dir / "images" / f"{obs_id}_mask{self.counter}_{i}.png").write_bytes(png)
            masks.append({"index": i, "box": [float(v) for v in entry.get("box", [0, 0, 0, 0])], "score": float(entry.get("score", 0.0)),
                          "area_px": int(m.sum()), "shape": list(m.shape), "mask_png_b64": base64.b64encode(png).decode(),
                          "mask_packed_b64": pack_mask(m)})
        self.counter += 1
        return {"ok": True, "obs_id": obs_id, "masks": masks, "count": len(masks), "stub": bool(raw.get("stub"))}

    def api_segment_text(self, obs_id: str, prompt: str, threshold: float | None = None) -> dict:
        o = self._obs(obs_id)
        return self._masks_out(obs_id, self.perception.text(o["png"], str(prompt), threshold))

    def api_segment_points(self, obs_id: str, points: list, labels: list | None = None) -> dict:
        o = self._obs(obs_id)
        labels = [1] * len(points) if labels is None else labels
        if len(points) == 0 or len(points) != len(labels):
            raise Refused("bad_input", "points and labels must be non-empty lists of equal length")
        return self._masks_out(obs_id, self.perception.points(o["png"], points, labels))

    def api_molmo_point(self, obs_id: str, prompt: str) -> dict:
        o = self._obs(obs_id)
        raw = self.perception.molmo(o["png"], str(prompt))
        h, w = o["shape"]
        pts = [[float(u), float(v)] for u, v in raw.get("points", [])]
        return {"ok": True, "obs_id": obs_id, "points": pts, "raw_text": raw.get("raw_text", ""),
                "out_of_image": [not (0 <= u < w and 0 <= v < h) for u, v in pts]}

    # ------------------------------------------------------------------ state / kinematics
    def _state_brief(self, arm: str) -> dict:
        st = self.backend.read_state(arm)
        T_wb = self.calib.T_world_base(arm)
        wx, wr = F.pose_base_to_world(T_wb, st["pose"][:3], st["pose"][3:])
        return {"joints": st["joints"], "tcp_world": _pose_dict(wx, wr), "tcp_base": _pose_dict(st["pose"][:3], st["pose"][3:]),
                "mode": st.get("mode"), "enabled": st.get("enabled"), "error": st.get("error")}

    def api_state(self, arm: str) -> dict:
        self.validator.check_ready(arm, motion=False)
        with self.hw_lock:
            out = self._state_brief(arm)
            try:
                code = self.backend.gripper_code(arm)
                out["gripper"] = {"code": int(code), "width_mm": round(code * MM_PER_CODE, 1), "open": code >= GRIP_OPEN - 5}
            except Exception as error:  # noqa: BLE001
                out["gripper"] = {"error": f"{type(error).__name__}: {error}"}
        out.update(ok=True, arm=arm, frame="tcp_world: world (right base) frame; tcp_base: this arm's own base frame",
                   stop_file=(self.run_root / self.limits.stop_file).exists())
        return out

    def api_fk(self, arm: str, joints: list) -> dict:
        self.validator.check_ready(arm, motion=False)
        try:
            j = [float(v) for v in joints]
            assert len(j) == 6 and all(math.isfinite(v) for v in j)
        except Exception:  # noqa: BLE001
            raise Refused("bad_input", "joints must be 6 finite numbers (deg)") from None
        xyz, rpy = self.backend.fk_base(arm, j)
        wx, wr = F.pose_base_to_world(self.calib.T_world_base(arm), xyz, rpy)
        return {"ok": True, "arm": arm, "tcp_world": _pose_dict(wx, wr), "tcp_base": _pose_dict(xyz, rpy)}

    def api_ik(self, arm: str, xyz: list, rpy: list, seed: list | None = None, payload: dict | None = None) -> dict:
        with self.hw_lock:
            out = self.validator.solve_ik(arm, xyz, rpy, seed, payload)
        out["arm"] = arm
        return out

    # ------------------------------------------------------------------ scene
    def api_get_scene(self) -> dict:
        return {"ok": True, **self.scene.describe()}

    def api_set_obstacles(self, obstacles: list) -> dict:
        try:
            listing = self.scene.set_dynamic(obstacles)
        except ValueError as error:
            raise Refused("bad_input", str(error)) from None
        return {"ok": True, "obstacles": listing}

    # ------------------------------------------------------------------ motion
    def _should_stop(self, seq0: int) -> bool:
        return self.stop_seq != seq0 or self.validator.stop_file_present()

    def _stale(self) -> dict | None:
        """A request that arrived before the latest stop() must not move anything, however long it queued behind hw_lock."""
        if self.stop_seq != getattr(self._tl, "seq", self.stop_seq):
            return {"ok": False, "refused": True, "reason": "stopped", "detail": "stop() was called after this request arrived; it was not executed",
                    "hint": "Re-read get_state() and send the command again if you still want it."}
        return None

    def _finish(self, arm: str, plan: Plan, res: dict, target_world: dict) -> dict:
        st = self._state_brief(arm)
        last = plan.legs[-1]
        measured = np.array(res["state"]["pose"][:3]) if res.get("state") else np.array(st["tcp_base"]["xyz"])
        err = float(np.max(np.abs(measured - np.array(last["xyz"]))))
        ok = plan.kind == "joints" or err <= self.limits.arrival_tol_mm
        return {"ok": ok, "refused": False, "arm": arm, "reason": None if ok else "not_at_target",
                "detail": None if ok else f"stopped {err:.1f} mm from the target", "error_mm": round(err, 2),
                "target_world": target_world, "state": st, "speed": plan.speed, "samples_checked": plan.samples,
                "path_length_mm": round(plan.length_mm, 1), "max_ik_joint_step_deg": round(plan.max_joint_step_deg, 2),
                "min_table_gap_mm": None if plan.min_table_gap_mm is None else round(plan.min_table_gap_mm, 1)}

    def _execute(self, arm: str, make_plan: Callable[[], Plan], run: Callable[[Plan], dict], payload: Any = None) -> dict:
        with self.hw_lock:
            stale = self._stale()
            if stale:
                return stale
            seq0 = self.stop_seq
            plan = make_plan()
            try:
                res = run(plan, lambda: self._should_stop(seq0))
            except MotionAborted as error:
                return {"ok": False, "refused": False, "reason": "stopped", "detail": str(error), "arm": arm, "state": self._state_brief(arm),
                        "halt": getattr(error, "halt_report", None)}
            except Exception as error:  # noqa: BLE001
                self.log(f"[{arm}] execution error: {error}")
                return {"ok": False, "refused": False, "reason": "execution_error", "detail": f"{type(error).__name__}: {error}",
                        "arm": arm, "halt": getattr(error, "halt_report", None),
                        "hint": "Motion may have been interrupted (the arm was stopped): read get_state() before continuing."}
            out = self._finish(arm, plan, res, plan.legs[-1]["world"])
            if payload is not None:                      # remember a declared payload until this gripper opens; {} clears it
                if payload:
                    self.validator.held[arm] = kin.parse_payload(payload)
                else:
                    self.validator.held.pop(arm, None)
            return out

    def api_goto_pose(self, arm: str, xyz: list, rpy: list, speed: float | None = None, payload: dict | None = None, blend: int = 0) -> dict:
        return self.api_move_waypoints(arm, [[xyz, rpy]], speed, payload, blend)

    def api_move_waypoints(self, arm: str, waypoints: list, speed: float | None = None, payload: dict | None = None, blend: int = 0) -> dict:
        return self._execute(arm, lambda: self.validator.plan_waypoints(arm, waypoints, speed, blend, payload),
                             lambda p, stop: self.backend.run_cartesian(arm, p.legs, p.speed, p.blend, stop), payload)

    def api_move_joints(self, arm: str, joints: list, speed: float | None = None, payload: dict | None = None) -> dict:
        return self._execute(arm, lambda: self.validator.plan_joints(arm, joints, speed, payload),
                             lambda p, stop: self.backend.run_joints(arm, p.legs[0]["joints"], p.speed, stop), payload)

    def api_validate(self, arm: str, waypoints: list | None = None, joints: list | None = None, speed: float | None = None,
                     payload: dict | None = None, start_joints: list | None = None) -> dict:
        """Dry run: the same checks as a motion call, nothing moves. ``start_joints``: plan from these joints instead of the
        current ones (e.g. the joints a previous dry run ended at), so a whole multi-stage task can be checked in advance."""
        with self.hw_lock:
            plan = self.validator.plan_waypoints(arm, waypoints, speed, 0, payload, start_joints) if waypoints is not None \
                else self.validator.plan_joints(arm, joints, speed, payload, start_joints)
        return {"ok": True, "refused": False, "dry_run": True, "samples_checked": plan.samples, "path_length_mm": round(plan.length_mm, 1),
                "min_table_gap_mm": plan.min_table_gap_mm, "end_world": plan.legs[-1]["world"], "end_joints": plan.legs[-1]["joints"]}

    # ------------------------------------------------------------------ gripper
    def _gripper(self, arm: str, code: int, speed: Any) -> dict:
        self.validator.check_ready(arm, motion=False)
        if self.validator.stop_file_present() and not self.limits.allow_gripper_when_stopped:
            raise Refused("stop_file", "STOP file present: gripper is blocked too", hint="Remove the STOP file first.")
        speed = self.limits.default_gripper_speed if speed is None else speed
        if isinstance(speed, bool) or not isinstance(speed, (int, float)) or speed < 1:
            raise Refused("bad_input", f"gripper speed must be a number >= 1 (max {self.limits.max_gripper_speed})")
        if speed > self.limits.max_gripper_speed:
            raise Refused("too_fast", f"gripper speed {speed:g} exceeds the cap {self.limits.max_gripper_speed}")
        with self.hw_lock:
            stale = self._stale()
            if stale:
                return stale
            seq0 = self.stop_seq
            try:
                out = self.backend.set_gripper(arm, int(code), int(speed), lambda: self._should_stop(seq0))
            except MotionAborted as error:
                return {"ok": False, "refused": False, "reason": "stopped", "detail": str(error), "arm": arm}
            except Exception as error:  # noqa: BLE001
                self.log(f"[{arm}] gripper error: {error}")
                return {"ok": False, "refused": False, "reason": "execution_error", "detail": f"{type(error).__name__}: {error}", "arm": arm}
        final = int(out["final"])
        if int(code) >= GRIP_OPEN - 5 and final >= GRIP_OPEN - 5:
            self.validator.held.pop(arm, None)           # jaws open: whatever was held is released
        return {"ok": True, "refused": False, "arm": arm, "start_code": out["start"], "target_code": out["target"], "final_code": final,
                "final_width_mm": round(final * MM_PER_CODE, 1), "blocked_short_of_target": max(0, final - int(code)),
                "note": "Feedback only: a jaw stopping short of the target suggests something is between the pads; it does not prove a grasp."}

    def api_open_gripper(self, arm: str, speed: int | None = None) -> dict:
        return self._gripper(arm, GRIP_OPEN, speed)

    def api_close_gripper(self, arm: str, code: int | None = None, width_mm: float | None = None, speed: int | None = None) -> dict:
        if (code is None) == (width_mm is None):
            raise Refused("bad_gripper_value", "give exactly one of code (0..255, 255 = open) or width_mm")
        if width_mm is not None:
            if not isinstance(width_mm, (int, float)) or not 0 <= width_mm <= 255 * MM_PER_CODE:
                raise Refused("bad_gripper_value", f"width_mm must be in 0..{255 * MM_PER_CODE:.1f}")
            code = int(round(width_mm / MM_PER_CODE))
        if not isinstance(code, (int, float)) or isinstance(code, bool) or int(code) != code or not 0 <= code <= 255:
            raise Refused("bad_gripper_value", "code must be an integer 0..255")
        return self._gripper(arm, int(code), speed)

    def api_stop(self, latch: bool = False) -> dict:
        with self.stop_lock:
            self.stop_seq += 1                 # every request that arrived before this point is now void
        out = self.backend.stop()              # not under hw_lock: interrupts a motion in progress, returns once the arms are stationary
        if latch:
            (self.run_root).mkdir(parents=True, exist_ok=True)
            (self.run_root / self.limits.stop_file).write_text(f"latched by stop(latch=True) at {time.ctime()}\n")
            out["latched_stop_file"] = str(self.run_root / self.limits.stop_file)
        return {"ok": True, "stop_seq": self.stop_seq, **out}


# ================================================================================================ HTTP
def make_handler(service: HarnessService):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: D401
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj, default=_jsonable).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path in ("/", "/health", "/api/ping"):
                self._send(200, service.handle("ping", {}))
            else:
                self._send(404, {"ok": False, "reason": "unknown_endpoint"})

        def do_POST(self):  # noqa: N802
            if not self.path.startswith("/api/"):
                self._send(404, {"ok": False, "reason": "unknown_endpoint"})
                return
            try:
                n = int(self.headers.get("Content-Length", 0))
                params = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(params, dict):
                    raise ValueError("body must be a JSON object")
            except ValueError as error:
                self._send(400, {"ok": False, "reason": "bad_request", "detail": str(error)})
                return
            self._send(200, service.handle(self.path[5:], params))

    return Handler


def build_service(args: argparse.Namespace, log: Callable[[str], None] = print) -> HarnessService:
    limits = Limits.from_json(args.limits)
    run_root = Path(args.run_root) if args.run_root else DEFAULT_RUN_ROOT
    if args.synthetic_calibration:
        calib = Calibration.synthetic()
    else:
        calib = Calibration.load(Path(args.session) if args.session else None)
    if args.backend == "live":
        if not args.allow_live:
            raise SystemExit("live backend refused: pass --allow-live (this enables real arms and grippers)")
        from .backends import LiveBackend
        backend: Backend = LiveBackend(calib, allow_live=True, log=log)
    else:
        backend = FakeBackend(calib, snap_dir=Path(args.fake_images) if args.fake_images else None)
    if args.perception in (None, "stub"):
        if args.backend == "live":
            perception: Any = PerceptionClient("http://127.0.0.1:18800")
        else:
            perception = StubPerception()
    else:
        perception = PerceptionClient(args.perception)
    return HarnessService(backend, calib, limits, run_root, perception, log)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("fake", "live"), default="fake")
    p.add_argument("--allow-live", action="store_true", help="required for --backend live: lets the server enable real arms")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18790)
    p.add_argument("--perception", default=None, help="perception service URL (default http://127.0.0.1:18800 live, in-process stub in fake mode; 'stub' forces the stub)")
    p.add_argument("--run-root", default=None, help=f"folder for run logs and the STOP file (default {DEFAULT_RUN_ROOT})")
    p.add_argument("--limits", default=None, help="JSON file overriding safety limits")
    p.add_argument("--session", default=None, help="top-camera calibration session folder (default: the demo's)")
    p.add_argument("--fake-images", default=None, help="folder with top/left_wrist/right_wrist/front .png for the fake backend")
    p.add_argument("--synthetic-calibration", action="store_true", help="fake mode without calibration-data (documented approximations)")
    p.add_argument("--observe-only", action="store_true", help="refuse every motion and gripper command (look-and-plan rehearsal)")
    args = p.parse_args(argv)
    if args.backend == "live" and args.host not in ("127.0.0.1", "localhost", "::1"):
        raise SystemExit(f"--host {args.host} refused: the live server (real arms) may only bind to loopback; use the ssh -L tunnel")
    if args.backend == "live" and args.synthetic_calibration:
        raise SystemExit("--synthetic-calibration is for fake mode only")
    service = build_service(args)
    service.observe_only = bool(args.observe_only)
    httpd = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    httpd.daemon_threads = True

    def shutdown(*_):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    print(f"agent_harness server: backend={service.backend.name} http://{args.host}:{args.port} run_dir={service.run_dir} "
          f"STOP file={service.run_root / service.limits.stop_file}" + (" OBSERVE-ONLY" if service.observe_only else ""), flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
        with service.stop_lock:
            service.stop_seq += 1          # any request still in flight is void and a running motion aborts
        service.backend.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
