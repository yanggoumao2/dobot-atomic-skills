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
    def __init__(self, log):
        self.log = log

    def CP(self, v):
        self.log.append(("CP", v))
        return "0,{},CP();"


class _Driver:
    def __init__(self, log):
        self.log = log

    def _configure_speed(self, rig, speed, linear):
        self.log.append(("speed", speed, "linear" if linear else "joint"))

    def _gripper_move(self, rig, profile, code, speed):
        self.log.append(("grip", code, speed))

    def _wait_for_gripper(self, rig, profile, start, target):
        return {"start": start, "target": target, "final": max(target, 40)}      # jaws stopped by an object at code 40


class MockArm:
    """Same surface as task_skills.run_cartesian_jog.LiveArm that LiveBackend uses."""

    def __init__(self, arm, log, stop_after_moves=None):
        from task_skills.layout import physical_nova_home_degrees
        self.arm, self.log, self.session_open = arm, log, False
        self.joints = [float(v) for v in physical_nova_home_degrees(arm)]
        self.driver, self.rig, self.profile = _Driver(log), type("Rig", (), {"dashboard": _Dashboard(log)})(), {}
        self.queue = []
        self.stop_after_moves = stop_after_moves
        self.grip = 255

    def open_session(self, home=True):
        self.log.append(("open_session", self.arm, home))
        self.session_open = True

    def read(self):
        xyz, rpy = kin.fk(self.joints)
        return {"joints": list(self.joints), "pose": [*xyz, *rpy], "mode": 5, "source": "mock"}

    def plan(self, xyz, rpy, seed):
        return kin.ik(xyz, rpy, seed)

    def forward(self, joints):
        xyz, rpy = kin.fk(joints)
        return {"xyz": xyz, "rpy": rpy}

    def move(self, xyz, rpy, joints):
        self.log.append(("MovL", self.arm, [round(v, 1) for v in xyz]))
        self.queue.append(list(joints))

    def move_joint(self, xyz, rpy, joints):
        self.log.append(("JointMovJ", self.arm))
        self.queue.append(list(joints))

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

    def gripper_position(self):
        return self.grip

    def close(self):
        self.log.append(("close", self.arm))


class LiveWiring(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.calib = Calibration.synthetic()
        self.backend = LiveBackend(self.calib, profile={"arms": {}}, arm_factory=lambda arm: MockArm(arm, self.log), allow_live=True, log=lambda *_: None)
        self.tmp = tempfile.TemporaryDirectory()
        self.service = HarnessService(self.backend, self.calib, Limits(), Path(self.tmp.name), StubPerception(), log=lambda *_: None)

    def tearDown(self):
        self.tmp.cleanup()

    def test_requires_allow_live(self):
        with self.assertRaises(RuntimeError):
            LiveBackend(self.calib, profile={"arms": {}}, arm_factory=lambda arm: MockArm(arm, []), allow_live=False)

    def test_waypoints_are_queued_then_awaited_once(self):
        out = self.service.handle("move_waypoints", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN], [[-100, -480, 400], DOWN]],
                                                     "speed": 12, "blend": 20})
        self.assertTrue(out["ok"], out)
        self.assertEqual(self.log[0], ("open_session", "right", False))        # enabled lazily, never homed
        self.assertEqual(self.log[1], ("speed", 12, "linear"))
        self.assertEqual(self.log[2], ("CP", 20))
        self.assertEqual([e[0] for e in self.log[3:6]], ["MovL", "MovL", "wait"])
        self.assertEqual(self.log[-1], ("CP", 0))                               # blend always reset
        self.assertNotIn("open_session", [e[0] for e in self.log if e[1:2] == ("left",)])   # the other arm was never enabled
        self.assertLess(out["error_mm"], 0.5)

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
        self.service.stop_flag.clear()
        original = self.service._should_stop
        self.service._should_stop = lambda: True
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
        self.assertEqual(self.log, [("StopScript", "right")])

    def test_gripper_reports_blocked_jaws(self):
        out = self.service.handle("close_gripper", {"arm": "left", "code": 10})
        self.assertTrue(out["ok"])
        self.assertEqual(out["final_code"], 40)
        self.assertEqual(out["blocked_short_of_target"], 30)
        self.assertIn(("grip", 10, 5), self.log)


if __name__ == "__main__":
    unittest.main()
