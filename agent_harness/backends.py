"""Hardware backends: ``FakeBackend`` (offline simulator) and ``LiveBackend`` (real arms/cameras).

Both expose the same small surface, in each ARM'S OWN BASE FRAME (world conversion and every safety
decision live in server.py / validator.py, not here):

    read_state(arm) -> {"joints", "pose" (xyz+rpy), "mode", "enabled", "error"}
    fk_base(arm, joints), ik_base(arm, xyz, rpy, seed) (raises IKError)
    run_cartesian(arm, legs, speed, blend, should_stop) / run_joints(arm, joints, speed, should_stop)
    gripper_code(arm), set_gripper(arm, code, speed)
    capture(camera) -> {"color" BGR uint8, "depth" float32 mm | None, "K", "dist", "T_world_cam" | None, "notes"}
    stop(), close()

LiveBackend reuses: task_skills.run_cartesian_jog.LiveArm (lease-guarded session, strict MovL echo,
state reads, StopScript) over one shared task_skills.chemistry.driver.LiveDriver; the Feetech gripper
through the same driver call the demo uses (codes 0..255, 255 open); chem_demo.cameras.grab_realsense /
grab_c920 and chem_demo.wrist_camera.LiveWristCamera for images.
"""
from __future__ import annotations

import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from . import frames as F
from . import kin
from .calib import Calibration, ROOT

CAMERAS = ("top", "left_wrist", "right_wrist", "front")
MM_PER_CODE = 91.6 / 255.0          # chem_demo.run_beaker_lift: code 255 = fully open = 91.6 mm between pads
GRIP_OPEN = 255


class IKError(RuntimeError):
    pass


class MotionAborted(RuntimeError):
    """Stop requested (STOP file or stop() call) while a motion was running."""


class Backend:
    name = "base"
    live = False

    def __init__(self, calib: Calibration):
        self.calib = calib

    def fk_base(self, arm: str, joints: Sequence[float]) -> tuple[list[float], list[float]]:
        return kin.fk(joints)

    def ik_base(self, arm: str, xyz: Sequence[float], rpy: Sequence[float], seed: Sequence[float]) -> list[float]:
        try:
            return kin.ik(xyz, rpy, seed)
        except RuntimeError as error:
            raise IKError(str(error)) from None

    def close(self) -> None:
        pass


# ============================================================================================ fake
class FakeBackend(Backend):
    """Simulated arms (nova2_model kinematics, instantaneous moves), recorded camera frames, fake gripper."""
    name = "fake"
    SNAP = ROOT / "calibration-data" / "chem-demo" / "snap-20261121_110109"

    def __init__(self, calib: Calibration, snap_dir: Path | None = None):
        super().__init__(calib)
        from task_skills.layout import physical_nova_home_degrees
        self.snap = Path(snap_dir) if snap_dir else self.SNAP
        self.joints = {a: [float(v) for v in physical_nova_home_degrees(a)] for a in ("left", "right")}
        self.code = {"left": GRIP_OPEN, "right": GRIP_OPEN}
        self.history: list[dict] = []
        self._top_depth: np.ndarray | None = None
        self.stopped = False

    def set_joints(self, arm: str, joints: Sequence[float]) -> None:
        self.joints[arm] = [float(v) for v in joints]

    def read_state(self, arm: str) -> dict:
        xyz, rpy = kin.fk(self.joints[arm])
        return {"joints": list(self.joints[arm]), "pose": [*xyz, *rpy], "mode": 5, "enabled": True, "error": None, "source": "fake"}

    def run_cartesian(self, arm, legs, speed, blend, should_stop, step_hook: Callable | None = None) -> dict:
        for leg in legs:
            if should_stop():
                raise MotionAborted("stop requested")
            self.history.append({"arm": arm, "kind": "cartesian", "xyz": leg["xyz"], "rpy": leg["rpy"], "speed": speed})
            self.joints[arm] = [float(v) for v in leg["joints"]]
        return {"state": self.read_state(arm)}

    def run_joints(self, arm, joints, speed, should_stop) -> dict:
        if should_stop():
            raise MotionAborted("stop requested")
        self.history.append({"arm": arm, "kind": "joints", "joints": list(joints), "speed": speed})
        self.joints[arm] = [float(v) for v in joints]
        return {"state": self.read_state(arm)}

    def gripper_code(self, arm: str) -> int:
        return self.code[arm]

    def set_gripper(self, arm: str, code: int, speed: int, should_stop: Callable[[], bool] = lambda: False) -> dict:
        if should_stop():
            raise MotionAborted("stop requested")
        start = self.code[arm]
        self.code[arm] = int(code)
        self.history.append({"arm": arm, "kind": "gripper", "code": int(code), "speed": speed})
        return {"start": start, "target": int(code), "final": int(code)}

    def stop(self) -> dict:
        self.stopped = True
        return {"stopped": True, "backend": "fake"}

    # ------------------------------------------------------------------ cameras
    def _read(self, name: str, flags: int = 1):
        import cv2
        path = self.snap / name
        return cv2.imread(str(path), flags) if path.exists() else None

    def _synthetic_color(self, w: int, h: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        base = np.linspace(40, 200, w, dtype=np.float32)[None, :, None] * np.ones((h, 1, 3), np.float32)
        base += rng.normal(0, 6, (h, w, 3)).astype(np.float32)
        return np.clip(base, 0, 255).astype(np.uint8)

    def top_depth(self) -> np.ndarray:
        """Depth (mm, z along the optical axis) of the empty table plane seen by the top camera."""
        if self._top_depth is None:
            w, h = 1280, 720
            c = self.calib
            uu, vv = np.meshgrid(np.arange(w), np.arange(h))
            n = F.undistort_normalized(np.column_stack([uu.ravel(), vv.ravel()]).astype(float), c.top_K, c.top_dist)
            d_world = np.column_stack([n, np.ones(len(n))]) @ c.T_world_top[:3, :3].T
            z_table = 60.18
            s = (z_table - c.T_world_top[2, 3]) / d_world[:, 2]
            depth = np.where(s > 0, s, 0.0).reshape(h, w).astype(np.float32)   # z_cam = s (ray scale at z_cam = 1)
            depth[(depth < 100) | (depth > 3000)] = 0.0
            self._top_depth = depth
        return self._top_depth

    def capture(self, camera: str) -> dict:
        import cv2
        c = self.calib
        notes = ["FAKE backend: recorded/synthetic frame, not the current scene"]
        if camera == "top":
            color = self._read("top.png")
            if color is None:
                color = self._synthetic_color(1280, 720, 1)
            return {"color": color, "depth": self.top_depth().copy(), "K": c.top_K, "dist": c.top_dist,
                    "T_world_cam": c.T_world_top, "notes": notes + ["top depth is synthetic: empty table plane"]}
        if camera in ("left_wrist", "right_wrist"):
            arm = camera.split("_")[0]
            color = self._read(f"{camera}.png")
            if color is None:
                color = self._synthetic_color(1280, 720, 2)
            depth = self._read(f"{camera}_depth.png", cv2.IMREAD_UNCHANGED)
            depth = depth.astype(np.float32) if depth is not None else np.full(color.shape[:2], 400.0, np.float32)
            K = np.array([[652.5, 0, color.shape[1] / 2], [0, 652.5, color.shape[0] / 2], [0, 0, 1.0]])
            he = c.wrist.get(arm)
            if he is not None:
                T = c.wrist_T_world_cam(arm, self.read_state(arm)["pose"])
            else:
                from chem_demo.wrist_camera import SIM_T_FLANGE_CAMERA
                pose = self.read_state(arm)["pose"]
                T = c.T_world_base(arm) @ F.pose_to_matrix(pose[:3], pose[3:]) @ F.translate_z(F.FINGERTIP_FROM_FLANGE_MM) @ SIM_T_FLANGE_CAMERA
                notes.append("wrist T_world_cam uses the simulator mount (SIM_T_FLANGE_CAMERA), no real hand-eye")
            return {"color": color, "depth": depth, "K": K, "dist": np.zeros(5), "T_world_cam": T, "notes": notes}
        if camera == "front":
            color = self._read("front.png")
            if color is None:
                color = self._synthetic_color(1920, 1080, 3)
            return {"color": color, "depth": None, "K": None, "dist": None, "T_world_cam": None,
                    "notes": notes + ["front C920 is not calibrated: observer image only"]}
        raise ValueError(f"unknown camera {camera!r}; use one of {CAMERAS}")


# ============================================================================================ live
class LiveBackend(Backend):
    """Real hardware. Construction takes the device lease; arms are enabled lazily on first motion."""
    name = "live"
    live = True

    def __init__(self, calib: Calibration, profile: dict | None = None, arm_factory: Callable | None = None,
                 camera_factory: Callable | None = None, allow_live: bool = False, log: Callable[[str], None] = print):
        super().__init__(calib)
        if not allow_live:
            raise RuntimeError("LiveBackend refuses to start without --allow-live")
        import json
        if profile is None:
            from task_skills.run_cartesian_jog import DEFAULT_PROFILE
            profile = json.loads(Path(DEFAULT_PROFILE).read_text(encoding="utf-8"))
        self.profile = profile
        self.log = log
        self._arms: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._wrist_cams: dict[str, Any] = {}
        self._camera_factory = camera_factory
        self.driver = None
        self._arm_factory = arm_factory
        self._setup()

    def _setup(self) -> None:
        if self._arm_factory is not None:           # injected arms (tests): no lease, no network
            self.driver = None
            for arm in ("left", "right"):
                self._arms[arm] = self._arm_factory(arm)
            return
        from task_skills.chemistry.driver import LiveDriver
        from task_skills.device_lease import DeviceLease
        from task_skills.run_cartesian_jog import LiveArm, start_refusal
        from chem_demo.bottle_observation import read_passive_robot_state
        # refuse if any arm is in an unstartable mode (alarm, e-stop) -- same gate as the demo
        for arm in ("left", "right"):
            state = read_passive_robot_state(self.profile["arms"][arm]["ip"])
            problem = start_refusal(state["mode"])
            if problem:
                raise RuntimeError(f"{arm} arm: {problem}")
        self.driver = LiveDriver(self.profile, allow_live=True, confirmation=lambda: True, log=self.log)
        lease = DeviceLease(path=self.driver._lock_path, purpose="agent-harness")
        lease.acquire()          # raises if another process (demo, gateway) holds the rig
        self.driver._lease = lease
        speed = int(self.profile["arms"]["left"].get("speed_default", 10))

        class SharedLiveArm(LiveArm):
            """LiveArm over the ONE shared driver (one device lease for both arms)."""
            def __init__(self, profile, arm, speed, driver, log):
                self.profile, self.arm, self.speed, self.log = profile, arm, speed, log
                self.session_open = False
                self.driver = driver
                self.rig = driver._rig(arm, profile, with_motion=False)

        for arm in ("left", "right"):
            self._arms[arm] = SharedLiveArm(self.profile, arm, speed, self.driver, self.log)

    # ------------------------------------------------------------------ state
    def _session(self, arm: str):
        a = self._arms[arm]
        if not a.session_open:
            self.log(f"{arm}: opening session (EnableRobot, no homing)")
            a.open_session(home=False)
        return a

    def read_state(self, arm: str) -> dict:
        with self._lock:
            st = self._arms[arm].read()
        mode = st.get("mode")
        return {"joints": [float(v) for v in st["joints"]], "pose": [float(v) for v in st["pose"]], "mode": mode,
                "enabled": mode in (5, 7), "error": "controller alarm (RobotMode 9)" if mode == 9 else None,
                "source": st.get("source"), "session_open": bool(getattr(self._arms[arm], "session_open", False))}

    def fk_base(self, arm, joints):
        try:
            with self._lock:
                f = self._arms[arm].forward(list(joints))
            return [float(v) for v in f["xyz"]], [float(v) for v in f["rpy"]]
        except Exception:  # noqa: BLE001 - fall back to the offline model (0.3 mm)
            return kin.fk(joints)

    def ik_base(self, arm, xyz, rpy, seed):
        try:
            with self._lock:
                return [float(v) for v in self._arms[arm].plan([float(v) for v in xyz], [float(v) for v in rpy], [float(v) for v in seed])]
        except Exception as error:  # noqa: BLE001
            raise IKError(f"controller InverseSolution failed: {error}") from None

    # ------------------------------------------------------------------ motion
    GRIPPER_POLL_S = 0.2
    STATIONARY_TIMEOUT_S = 10.0
    STATIONARY_POLL_S = 0.05

    def _wait(self, a, xyz, rpy, joints, should_stop, timeout):
        from task_skills.run_cartesian_jog import JogStopped
        try:
            a.wait(list(xyz), list(rpy), list(joints), should_stop, timeout_s=timeout)
        except JogStopped as error:
            raise MotionAborted(str(error)) from None

    @staticmethod
    def _timeout_cartesian(dist_mm: float, speed: int, turn_deg: float = 0.0) -> float:
        # Assume the worse case, effective speed = speed^2/100 percent, so the arrival timeout cannot fire early.
        # Measured 12-07 (hwcheck): speed 5/10/20/30 -> 3.5/12.5/33/44 mm/s, far above 0.8 mm/s per percent.
        # Orientation counts too: on 12-08 a pure 74 deg turn at speed 3 (0 mm) ran ~2 deg/s and hit the old 30 s floor.
        rate = max(0.2, 0.8 * speed * speed / 100.0)
        turn_rate = max(0.25, 5.0 * speed * speed / 100.0)          # deg/s; speed 3 -> 0.45 deg/s (measured ~2)
        return min(1500.0, max(30.0, dist_mm / rate + turn_deg / turn_rate + 30.0))

    @staticmethod
    def _timeout_joint(span_deg: float, speed: int) -> float:
        rate = max(0.2, 0.5 * speed * speed / 100.0)
        return min(1500.0, max(30.0, span_deg / rate + 30.0))

    def _wait_stationary(self, a, timeout: float | None = None) -> dict:
        """Poll until the arm is out of RobotMode 7 (running) on two consecutive reads, bounded."""
        deadline = time.time() + (self.STATIONARY_TIMEOUT_S if timeout is None else timeout)
        calm, mode = 0, None
        while time.time() < deadline:
            try:
                mode = a.read()["mode"]
            except Exception:  # noqa: BLE001
                mode = None
            calm = calm + 1 if mode is not None and mode != 7 else 0
            if calm >= 2:
                return {"stationary": True, "mode": mode}
            time.sleep(self.STATIONARY_POLL_S)
        return {"stationary": False, "mode": mode}

    def _send_stop(self, a) -> dict:
        try:
            a.stop()
            return {"arm": a.arm, "stop": "StopScript sent"}
        except Exception as error:  # noqa: BLE001
            return {"arm": a.arm, "stop": f"StopScript failed: {error}"}

    def _halt(self, a, *, recover: bool = True, already_sent: dict | None = None) -> dict:
        """StopScript this arm (unless ``already_sent``) and wait until it is stationary; never raises. With ``recover`` the
        stationary arm is also cleared and disabled so the next motion re-enables it (see below)."""
        report: dict = dict(already_sent) if already_sent else self._send_stop(a)
        report.update(self._wait_stationary(a))
        if self.driver is not None:
            self.driver._stop_requested = False        # driver.stop() latches it; later dashboard retries must not fail on it
        # 2026-12-07 on the rig: after StopScript the controller accepted the next MovL but never executed it (mode 5, no
        # motion for 54 s). The phone-remote code (task_skills/mobile_arm.py _clear_alarm) always follows StopScript with
        # ClearError before moving again; do the same, only once the arm is stationary.
        if recover and report.get("stationary"):
            try:
                from task_skills.chemistry.driver import _reply_status
                reply = a.rig.dashboard.ClearError()
                report["clear_error"] = "ok" if _reply_status(reply) == 0 else f"not acknowledged: {reply!r}"
            except Exception as error:  # noqa: BLE001
                report["clear_error"] = f"failed: {error}"
            # ClearError alone was not enough on the rig (second run, same day): the next MovL was echoed but still not executed.
            # A server restart (new connections, fresh EnableRobot) did work. So: disable the stationary arm (brakes on, the
            # jaws keep their grip), drop its dashboard/motion/feedback connections, and let the next motion open a new
            # session (connect -> EnableRobot -> speed -> Tool/User), exactly what a restart does for this one arm.
            # (Third run showed why a plain disable/enable was not enough: the driver only sends EnableRobot while
            # rig.configured is False, so the re-enable never reached the controller.)
            try:
                report["disable"] = a.disable()
            except Exception as error:  # noqa: BLE001
                report["disable"] = f"failed: {error}"
            report["reconnect"] = self._reconnect(a)
            report["re_enable"] = "new session on the next motion"
        self.log(f"halted {a.arm}: {report}")
        return report

    def _reconnect(self, a) -> str:
        """Close this arm's controller connections (not the gripper serial port) and mark the session closed, so the next
        motion reconnects and runs the full enable sequence. Never raises."""
        rig = a.rig
        notes = []
        for attr in ("motion", "feedback", "dashboard"):
            conn = getattr(rig, attr, None)
            if conn is None:
                continue
            try:
                conn.close()
            except Exception as error:  # noqa: BLE001
                notes.append(f"{attr} close: {error}")
            setattr(rig, attr, None)
        rig.configured = False                    # otherwise the driver would skip EnableRobot on the new session
        a.session_open = False
        if self.driver is not None and hasattr(self.driver, "_rig"):
            try:
                self.driver._rig(a.arm, self.profile, with_motion=True)    # reopen now so a dead controller shows up here
            except Exception as error:  # noqa: BLE001
                notes.append(f"reopen: {error} (will retry on the next motion)")
        return "reconnected" + (f" ({'; '.join(notes)})" if notes else "")

    def _clear_cp(self, a) -> None:
        """CP(0) before every motion, checked (fail closed): a CP left by a demo script (run_beaker_lift uses CP 80) must not persist."""
        from task_skills.chemistry.driver import _reply_status
        reply = a.rig.dashboard.CP(0)
        if _reply_status(reply) != 0:
            raise RuntimeError(f"CP(0) not acknowledged by {a.arm} (reply {reply!r}); refusing to move with an unknown blend setting")

    def run_cartesian(self, arm, legs, speed, blend, should_stop) -> dict:
        if blend:
            raise RuntimeError("blending is disabled (corner envelope is not checked)")
        with self._lock:
            a = self._session(arm)
            try:
                self._clear_cp(a)
                a.driver._configure_speed(a.rig, int(speed), linear=True)
                a.speed = int(speed)
                here = a.read()["pose"]
                prev = np.array(here[:3], float)
                prev_R = F.rot_from_rpy(here[3:6])
                total, turn = 0.0, 0.0
                for leg in legs:
                    if should_stop():
                        raise MotionAborted("stop requested")
                    a.move([float(v) for v in leg["xyz"]], [float(v) for v in leg["rpy"]], [float(v) for v in leg["joints"]])
                    total += float(np.linalg.norm(np.array(leg["xyz"]) - prev))
                    R = F.rot_from_rpy(leg["rpy"])
                    turn += F.rotation_angle_deg(prev_R.T @ R)
                    prev, prev_R = np.array(leg["xyz"]), R
                last = legs[-1]
                self._wait(a, last["xyz"], last["rpy"], last["joints"], should_stop, self._timeout_cartesian(total, int(speed), turn))
                st = a.settle()
            except BaseException as error:
                error.halt_report = self._halt(a)       # legs 0..k-1 may already be queued: stop them before the lock is released
                raise
        return {"state": {"joints": st["joints"], "pose": st["pose"], "mode": st["mode"]}}

    def run_joints(self, arm, joints, speed, should_stop) -> dict:
        with self._lock:
            a = self._session(arm)
            try:
                self._clear_cp(a)
                a.driver._configure_speed(a.rig, int(speed), linear=False)
                a.speed = int(speed)
                xyz, rpy = self.fk_base(arm, joints)
                here = np.array(a.read()["joints"])
                span = float(np.max(np.abs(np.array(joints) - here)))
                if should_stop():
                    raise MotionAborted("stop requested")
                a.move_joint(xyz, rpy, [float(v) for v in joints])
                self._wait(a, xyz, rpy, joints, should_stop, self._timeout_joint(span, int(speed)))
                st = a.settle()
            except BaseException as error:
                error.halt_report = self._halt(a)
                raise
        return {"state": {"joints": st["joints"], "pose": st["pose"], "mode": st["mode"]}}

    # ------------------------------------------------------------------ gripper
    def gripper_code(self, arm: str) -> int:
        with self._lock:
            return int(self._arms[arm].gripper_position())

    def set_gripper(self, arm: str, code: int, speed: int, should_stop: Callable[[], bool] = lambda: False) -> dict:
        """Command the jaws and poll until stable; the poll yields to ``should_stop`` (stop() / STOP file)."""
        with self._lock:
            a = self._arms[arm]
            start = int(a.gripper_position())
            a.driver._gripper_move(a.rig, a.profile, int(code), int(speed))
            deadline, previous, stable, last = time.time() + 20.0, None, 0, start
            while time.time() < deadline:
                if should_stop():
                    try:
                        a.driver._gripper_move(a.rig, a.profile, int(a.gripper_position()), int(speed))   # hold where it is
                    finally:
                        pass
                    raise MotionAborted("stop requested during the gripper move")
                last = int(a.gripper_position())
                stable = stable + 1 if previous is not None and abs(last - previous) <= 3 else 0
                if (abs(last - start) >= 10 or abs(last - code) <= 3) and stable >= 5:
                    return {"start": start, "target": int(code), "final": last}
                previous = last
                time.sleep(self.GRIPPER_POLL_S)
            raise RuntimeError(f"gripper on {arm} did not reach {code} and stabilise; last {last}")

    def stop(self) -> dict:
        """StopScript on every enabled arm, then wait until each is stationary; clears the driver's latched stop flag."""
        enabled = {arm: a for arm, a in self._arms.items() if getattr(a, "session_open", False)}
        sent = {arm: self._send_stop(a) for arm, a in enabled.items()}     # StopScript to every arm first, without the lock
        report = {}
        # Recovery closes and reopens connections, so it must not run under a motion thread that is still using them.
        # The caller bumped the stop sequence first, so a running motion aborts, recovers its own arm under the lock and
        # releases it; only arms nobody recovered yet are settled and reconnected here.
        with self._lock:
            for arm, a in enabled.items():
                if getattr(a, "session_open", False):
                    report[arm] = self._halt(a, already_sent=sent[arm])
                else:
                    report[arm] = {**sent[arm], "recovered": "by the interrupted motion (disabled, reconnected)"}
        return {"stopped": True, "arms": report}

    def close(self) -> None:
        """Shutdown: StopScript both arms, wait stationary, disable each WITHOUT closing the shared driver, close the driver once."""
        enabled = {arm: a for arm, a in self._arms.items() if getattr(a, "session_open", False)}
        sent = {arm: self._send_stop(a) for arm, a in enabled.items()}
        for arm, a in enabled.items():          # first stop BOTH and wait until both are stationary ...
            self._halt(a, recover=False, already_sent=sent[arm])
        for arm, a in enabled.items():          # ... only then disable (brakes must not catch a moving arm)
            try:
                self.log(f"{arm}: {a.disable()}")
            except Exception as error:  # noqa: BLE001
                self.log(f"{arm}: DISABLE FAILED, disable it at the pendant: {error}")
        for cam in self._wrist_cams.values():
            try:
                cam.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            if self.driver is not None:
                self.driver.close()
        except Exception:  # noqa: BLE001
            pass

    # ------------------------------------------------------------------ cameras (one-shot; never streaming while the gripper moves)
    def capture(self, camera: str) -> dict:
        if self._camera_factory:
            return self._camera_factory(camera, self)
        import cv2
        from chem_demo.cameras import TOP_ROTATE_180, grab_c920, grab_realsense, load_roles
        c = self.calib
        roles = load_roles()
        with self._lock:
            if camera == "top":
                color, depth, _ = grab_realsense(roles["top"], width=848, height=480, depth=True)   # as run_dropper.grab_top_rgbd
                color = cv2.resize(color, (1280, 720), interpolation=cv2.INTER_LINEAR)
                depth = cv2.resize(depth.astype(np.float32), (1280, 720), interpolation=cv2.INTER_NEAREST)
                if TOP_ROTATE_180:
                    color, depth = cv2.rotate(color, cv2.ROTATE_180), cv2.rotate(depth, cv2.ROTATE_180)
                notes = ["top depth: 848x480 aligned depth resized to 1280x720 (nearest) and rotated 180 deg with the colour; "
                         "intrinsics are the calibrated 1280x720 K"]
                # The top D405 sits ~1 m above the table, beyond its short-range sweet spot: raw depth is 1-3 % short and the
                # bias changes frame to frame (2026-12-07: table read at Z 67-86 instead of 60.18). Rescale every frame so the
                # visible table lands on its known plane (residual about +-6 mm, p5-p95, on recorded frames).
                from .depth_check import fit_scale
                fit = fit_scale(c, depth, model="scale")
                if fit["table_pixels"] >= 5000 and 0.9 < fit["coef"][0] < 1.1:
                    depth = depth * fit["coef"][0]
                    notes.append(f"depth rescaled x{fit['coef'][0]:.4f} to the table plane Z=60.18 ({fit['table_pixels']} table pixels; "
                                 f"raw table Z {fit['table_z_raw_median']} -> {fit['table_z_corrected_median']}, "
                                 f"p5-p95 {fit['table_z_corrected_p5_p95']}); expect a few mm of depth noise at this range")
                else:
                    notes.append(f"depth NOT rescaled (table fit unusable: {fit}); raw top depth can be 10-30 mm off in Z")
                return {"color": color, "depth": depth, "K": c.top_K, "dist": c.top_dist, "T_world_cam": c.T_world_top, "notes": notes}
            if camera in ("left_wrist", "right_wrist"):
                from chem_demo.wrist_camera import LiveWristCamera
                arm = camera.split("_")[0]
                cam = self._wrist_cams.get(camera)
                if cam is None:
                    cam = self._wrist_cams[camera] = LiveWristCamera(roles[camera])
                frame = cam.grab(require_fresh_pair=True)
                cam.pause()          # D405s and gripper FTDIs share one USB hub (run_beaker_lift note)
                pose = self.read_state(arm)["pose"]
                T = c.wrist_T_world_cam(arm, pose)
                notes = [] if T is not None else [f"{arm} wrist hand-eye calibration file missing: T_world_cam is None, depth only in camera frame"]
                return {"color": frame["color"], "depth": frame["depth"].astype(np.float32), "K": np.array(cam.K, float),
                        "dist": np.zeros(5), "T_world_cam": T, "notes": notes + ["colour/depth are undistorted by LiveWristCamera"]}
            if camera == "front":
                return {"color": grab_c920(), "depth": None, "K": None, "dist": None, "T_world_cam": None,
                        "notes": ["front C920 is not calibrated: observer image only"]}
        raise ValueError(f"unknown camera {camera!r}; use one of {CAMERAS}")
