"""LiveBackend with scripted stand-ins for the demo's LiveArm: checks the command sequence it would send
(speed setup, queued MovL legs, CP blend, waiting, stopping, gripper) without any hardware."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ah_fixtures as fx
from agent_harness import kin
from agent_harness.backends import LiveBackend
from agent_harness.calib import Calibration
from agent_harness.limits import Limits
from agent_harness.perception_client import StubPerception
from agent_harness.server import HarnessService

DOWN = [180.0, 0.0, 90.0]


class _Dashboard:
    def __init__(self, log, cp_reply="0,{},CP(0);"):
        self.log, self.cp_reply = log, cp_reply

    def CP(self, v):
        self.log.append(("CP", v))
        return self.cp_reply

    def ClearError(self):
        self.log.append(("ClearError",))
        return "0,{},ClearError();"

    def close(self):
        self.log.append(("dashboard_close",))


class _Driver:
    """One driver shared by both mock arms, like the real LiveDriver."""

    def __init__(self, log):
        self.log = log
        self._stop_requested = False
        self.arms = {}
        self.rigs = {}
        self.closes = 0

    def _rig(self, arm, profile, with_motion=True):
        """Reopen the arm's connections (LiveDriver._rig reopens whatever is None)."""
        rig = self.rigs[arm]
        if rig.dashboard is None:
            rig.dashboard = _Dashboard(self.log)
        self.log.append(("connect", arm))
        return rig

    def _configure_speed(self, rig, speed, linear):
        self.log.append(("speed", speed, "linear" if linear else "joint"))

    def _gripper_move(self, rig, profile, code, speed):
        self.log.append(("grip", code, speed))
        arm = rig.arm_obj
        if arm.grip_error:
            raise OSError(arm.grip_error)
        if arm.grip_moves:
            arm.grip = max(code, 40)                 # jaws stopped by an object at code 40

    def stop(self, arms):
        self._stop_requested = True

    def close(self):
        self.closes += 1
        self.log.append(("driver_close",))


class MockArm:
    """Same surface as task_skills.run_cartesian_jog.LiveArm that LiveBackend uses."""

    def __init__(self, arm, log, driver=None, mode=5):
        from task_skills.layout import physical_nova_home_degrees
        self.arm, self.log, self.session_open = arm, log, False
        self.joints = [float(v) for v in physical_nova_home_degrees(arm)]
        self.driver = driver or _Driver(log)
        self.rig = type("Rig", (), {"dashboard": _Dashboard(log), "arm_obj": self, "arm": arm, "motion": None, "feedback": None,
                                    "configured": False})()
        if hasattr(self.driver, "rigs"):
            self.driver.rigs[arm] = self.rig
        self.profile = {}
        self.queue = []
        self.mode, self.grip = mode, 255
        self.grip_moves, self.grip_error = True, None
        self.fail_on_move = None            # 1-based index of the queued command whose echo "fails"
        self.moves = 0
        self.stop_modes = [5]               # RobotMode readings after a StopScript (7 = still running)
        self.disable_error = None

    def open_session(self, home=True):
        self.log.append(("open_session", self.arm, home, self.rig.configured))
        self.rig.configured = True
        self.stopped = False
        self.session_open = True
        self.mode = 5

    def read(self):
        if self.stop_modes and self.stopped:
            self.mode = self.stop_modes.pop(0) if len(self.stop_modes) > 1 else self.stop_modes[0]
        xyz, rpy = kin.fk(self.joints)
        return {"joints": list(self.joints), "pose": [*xyz, *rpy], "mode": self.mode, "source": "mock"}

    stopped = False

    def plan(self, xyz, rpy, seed):
        return kin.ik(xyz, rpy, seed)

    def forward(self, joints):
        xyz, rpy = kin.fk(joints)
        return {"xyz": xyz, "rpy": rpy}

    def _queue(self, kind, joints, extra):
        self.moves += 1
        if self.fail_on_move == self.moves:
            raise RuntimeError("expected the exact status-0 echo (mock mismatch)")
        self.log.append((kind, self.arm, extra))
        self.queue.append(list(joints))

    def move(self, xyz, rpy, joints):
        self._queue("MovL", joints, [round(v, 1) for v in xyz])

    def move_joint(self, xyz, rpy, joints):
        self._queue("JointMovJ", joints, None)

    def wait(self, xyz, rpy, joints, stop_pressed, progress=None, timeout_s=None):
        from task_skills.run_cartesian_jog import JogStopped
        self.log.append(("wait", round(timeout_s, 1)))
        if stop_pressed():
            raise JogStopped("space")
        self.joints = self.queue[-1]
        self.queue.clear()

    def settle(self):
        return self.read()

    def stop(self):
        self.log.append(("StopScript", self.arm))
        self.stopped = True
        self.driver._stop_requested = True

    def disable(self):
        self.log.append(("disable", self.arm))
        if self.disable_error:
            raise RuntimeError(self.disable_error)
        self.session_open = False
        return "disabled"

    def gripper_position(self):
        return self.grip

    def close(self):                         # LiveArm.close() closes the SHARED driver: LiveBackend must not call it
        self.log.append(("arm_close", self.arm))
        self.driver.close()


class LiveWiring(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.calib = Calibration.synthetic()
        self.driver = _Driver(self.log)
        self.backend = LiveBackend(self.calib, profile={"arms": {}}, arm_factory=lambda arm: MockArm(arm, self.log, self.driver), allow_live=True, log=lambda *_: None)
        self.backend.driver = self.driver
        self.backend.GRIPPER_POLL_S = 0.005
        self.tmp = tempfile.TemporaryDirectory()
        self.service = HarnessService(self.backend, self.calib, Limits(), Path(self.tmp.name), StubPerception(), log=lambda *_: None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_requires_allow_live(self):
        with self.assertRaises(RuntimeError):
            LiveBackend(self.calib, profile={"arms": {}}, arm_factory=lambda arm: MockArm(arm, []), allow_live=False)

    def test_waypoints_are_queued_then_awaited_once(self):
        out = self.service.handle("move_waypoints", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN], [[-100, -480, 400], DOWN]], "speed": 12})
        self.assertTrue(out["ok"], out)
        self.assertEqual(self.log[0], ("open_session", "right", False, False))  # enabled lazily, never homed, fresh session
        self.assertEqual(self.log[1], ("CP", 0))                                # blend reset BEFORE anything moves
        self.assertEqual(self.log[2], ("speed", 12, "linear"))
        self.assertEqual([e[0] for e in self.log[3:6]], ["MovL", "MovL", "wait"])
        self.assertFalse([e for e in self.log if e[0] == "open_session" and e[1] == "left"])   # the other arm was never enabled
        self.assertLess(out["error_mm"], 0.5)

    def test_turn_in_place_gets_time_for_the_rotation(self):
        # 12-08 live: a pure 74 deg turn at speed 3 (0 mm) hit the 30 s floor at ~2 deg/s and was stopped.
        out = self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN, "speed": 10})
        self.assertTrue(out["ok"], out)
        out = self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": [180.0, 0.0, 16.0], "speed": 3})
        self.assertTrue(out["ok"], out)
        timeout = [e for e in self.log if e[0] == "wait"][-1][1]
        self.assertGreater(timeout, 74.0 / 2.0 * 2)                             # at least twice the measured ~37 s

    def test_blend_is_refused_and_cp0_failure_fails_closed(self):
        out = self.service.handle("move_waypoints", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN]], "blend": 20})
        self.assertEqual(out["reason"], "blend_not_allowed")
        self.assertEqual(self.log, [])
        arm = self.backend._arms["right"]
        arm.rig.dashboard.cp_reply = "-1,{},CP(0);"                             # controller does not acknowledge
        out = self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})
        self.assertEqual(out["reason"], "execution_error")
        self.assertIn("CP(0)", out["detail"])
        self.assertNotIn("MovL", [e[0] for e in self.log])

    def test_joint_move_uses_joint_speed(self):
        out = self.service.handle("move_joints", {"arm": "left", "joints": [88, 0, 90, 0, -90, -90], "speed": 8})
        self.assertTrue(out["ok"], out)
        self.assertIn(("speed", 8, "joint"), self.log)
        self.assertIn("JointMovJ", [e[0] for e in self.log])

    def test_refused_motion_sends_nothing(self):
        out = self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 200], "rpy": DOWN})
        self.assertEqual(out["reason"], "below_table_clearance")
        self.assertEqual(self.log, [])                                          # not even a session

    def test_stop_during_wait_reports_stopped(self):
        original = self.service._should_stop
        self.service._should_stop = lambda seq0: True
        try:
            out = self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})
        finally:
            self.service._should_stop = original
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "stopped")

    def test_stop_endpoint_stops_enabled_arms_only(self):
        self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})
        self.log.clear()
        out = self.service.handle("stop", {})
        self.assertTrue(out["ok"])
        self.assertEqual(self.log[0], ("StopScript", "right"))
        self.assertIn(("disable", "right"), self.log)                            # stopped arm is left disabled at rest ...
        self.assertNotIn(("StopScript", "left"), self.log)                        # ... and the never-enabled arm is untouched
        self.assertFalse(self.driver._stop_requested)                            # latched flag cleared once the arm is stationary

    def test_gripper_reports_blocked_jaws(self):
        out = self.service.handle("close_gripper", {"arm": "left", "code": 10})
        self.assertTrue(out["ok"])
        self.assertEqual(out["final_code"], 40)
        self.assertEqual(out["blocked_short_of_target"], 30)
        self.assertIn(("grip", 10, 5), self.log)


if __name__ == "__main__":
    unittest.main()
