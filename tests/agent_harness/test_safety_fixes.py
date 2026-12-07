"""Regression tests for the 2026-12 safety review (shutdown, failed queueing, stop race, mode gating, payload memory, wrist swings,
interruptible gripper, host binding)."""
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

import ah_fixtures as fx
from agent_harness import server
from agent_harness.backends import FakeBackend, LiveBackend, MotionAborted
from agent_harness.calib import Calibration
from agent_harness.limits import Limits
from agent_harness.perception_client import StubPerception
from agent_harness.server import HarnessService
from agent_harness.validator import Refused
from test_live_backend_wiring import DOWN, MockArm, _Driver


def live_service(modes=None):
    log = []
    calib = Calibration.synthetic()
    driver = _Driver(log)
    backend = LiveBackend(calib, profile={"arms": {}}, arm_factory=lambda arm: MockArm(arm, log, driver), allow_live=True, log=lambda *_: None)
    backend.driver, backend.GRIPPER_POLL_S, backend.STATIONARY_POLL_S = driver, 0.002, 0.001
    tmp = tempfile.TemporaryDirectory()
    service = HarnessService(backend, calib, Limits(), Path(tmp.name), StubPerception(), log=lambda *_: None)
    return log, driver, backend, service, tmp


class Shutdown(unittest.TestCase):
    def test_both_arms_stopped_and_disabled_then_driver_closed_once(self):
        log, driver, backend, service, tmp = live_service()
        for arm in ("right", "left"):
            backend._session(arm)
        log.clear()
        backend._arms["left"].stop_modes = [7, 7, 5]          # still running for two reads after StopScript
        backend.close()
        kinds = [e[:2] if len(e) > 1 else e for e in log]
        self.assertEqual([k for k in kinds if k[0] in ("disable", "driver_close")], [("disable", "left"), ("disable", "right"), ("driver_close",)])
        first_disable = min(log.index(("disable", "left")), log.index(("disable", "right")))
        self.assertLess(log.index(("StopScript", "left")), first_disable)       # both arms stopped before either is disabled
        self.assertLess(log.index(("StopScript", "right")), first_disable)
        self.assertEqual(driver.closes, 1)
        self.assertNotIn("arm_close", [e[0] for e in log])        # LiveArm.close() would close the shared driver under the other arm
        tmp.cleanup()

    def test_one_failing_disable_does_not_stop_the_other(self):
        log, driver, backend, service, tmp = live_service()
        for arm in ("right", "left"):
            backend._session(arm)
        backend._arms["left"].disable_error = "boom"
        backend.close()
        self.assertIn(("disable", "right"), log)
        self.assertEqual(driver.closes, 1)
        tmp.cleanup()


class QueueFailure(unittest.TestCase):
    def test_echo_failure_after_queued_legs_stops_the_arm(self):
        log, driver, backend, service, tmp = live_service()
        backend._session("right")
        backend._arms["right"].fail_on_move = 2                     # second MovL echo mismatches after the first was queued
        backend._arms["right"].stop_modes = [7, 5]
        out = service.handle("move_waypoints", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN], [[-100, -480, 400], DOWN], [[-100, -500, 400], DOWN]]})
        self.assertEqual((out["ok"], out["reason"], out["refused"]), (False, "execution_error", False))
        self.assertTrue(out["halt"]["stationary"])
        self.assertIn("StopScript sent", out["halt"]["stop"])
        self.assertEqual([e[0] for e in log if e[0] in ("MovL", "StopScript")], ["MovL", "StopScript"])
        self.assertFalse(driver._stop_requested)
        tmp.cleanup()

    def test_joint_move_failure_also_stops(self):
        log, driver, backend, service, tmp = live_service()
        backend._session("left")
        backend._arms["left"].fail_on_move = 1
        out = service.handle("move_joints", {"arm": "left", "joints": [88, 0, 90, 0, -90, -90]})
        self.assertEqual(out["reason"], "execution_error")
        self.assertIn(("StopScript", "left"), log)
        tmp.cleanup()

    def test_never_stationary_is_reported(self):
        log, driver, backend, service, tmp = live_service()
        backend.STATIONARY_TIMEOUT_S = 0.05
        backend._session("right")
        a = backend._arms["right"]
        a.fail_on_move, a.stop_modes = 1, [7]
        out = service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})
        self.assertFalse(out["halt"]["stationary"])
        tmp.cleanup()


class StopRace(unittest.TestCase):
    def test_request_queued_before_a_stop_never_moves(self):
        log, driver, backend, service, tmp = live_service()
        results = []
        service.hw_lock.acquire()                                      # a motion is "running": new requests wait behind the lock
        t = threading.Thread(target=lambda: results.append(service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})))
        t.start()
        time.sleep(0.3)
        service.handle("stop", {})
        service.hw_lock.release()
        t.join(5)
        self.assertEqual(results[0]["reason"], "stopped")
        self.assertNotIn("MovL", [e[0] for e in log])
        # a request that arrives AFTER the stop is executed normally
        self.assertTrue(service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})["ok"])
        tmp.cleanup()

    def test_running_motion_is_aborted_by_a_later_stop(self):
        calib, backend, scene, limits, v, run_root = fx.make_stack()
        service = HarnessService(backend, calib, limits, run_root, StubPerception(), log=lambda *_: None)
        seq0 = service.stop_seq
        service.handle("stop", {})
        self.assertTrue(service._should_stop(seq0))
        self.assertFalse(service._should_stop(service.stop_seq))


class StopRecovery(unittest.TestCase):
    """2026-12-07 rig finding: after StopScript the same connection no longer drives the arm. A stop must leave the arm
    disabled, its connections reopened and rig.configured reset, so the next motion runs the full enable sequence."""

    def test_after_a_stop_the_next_motion_opens_a_new_session_and_moves(self):
        log, driver, backend, service, tmp = live_service()
        self.assertTrue(service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})["ok"])
        log.clear()
        out = service.handle("stop", {})
        rep = out["arms"]["right"]
        self.assertTrue(rep["stationary"])
        self.assertTrue(rep["reconnect"].startswith("reconnected"))
        kinds = [e[0] for e in log]
        self.assertLess(kinds.index("StopScript"), kinds.index("disable"))      # stopped, then disabled at rest ...
        self.assertLess(kinds.index("disable"), kinds.index("dashboard_close"))  # ... then the old connection dropped ...
        self.assertLess(kinds.index("dashboard_close"), kinds.index("connect"))  # ... and a new one opened
        arm = backend._arms["right"]
        self.assertFalse(arm.session_open)
        self.assertFalse(arm.rig.configured)                                    # so EnableRobot is sent again
        log.clear()
        self.assertTrue(service.handle("goto_pose", {"arm": "right", "xyz": [-120, -450, 400], "rpy": DOWN})["ok"])
        self.assertIn(("open_session", "right", False, False), log)               # a fresh, unconfigured session
        self.assertIn("MovL", [e[0] for e in log])
        tmp.cleanup()

    def test_stop_does_not_reconnect_under_a_running_motion(self):
        log, driver, backend, service, tmp = live_service()
        service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})
        backend._lock.acquire()                     # a motion thread holds the backend lock
        done = []
        t = threading.Thread(target=lambda: done.append(backend.stop()))
        t.start()
        time.sleep(0.2)
        self.assertIn(("StopScript", "right"), log)                              # the stop itself is sent at once ...
        self.assertNotIn(("dashboard_close",), log)                              # ... but no reconnect while the lock is held
        backend._lock.release()
        t.join(5)
        self.assertIn(("dashboard_close",), log)
        tmp.cleanup()


class ObserveOnly(unittest.TestCase):
    def test_observe_only_refuses_motion_and_gripper_but_allows_planning(self):
        log, driver, backend, service, tmp = live_service()
        service.observe_only = True
        for name, params in (("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN}),
                             ("move_waypoints", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN]]}),
                             ("move_joints", {"arm": "right", "joints": [0, 0, 0, 0, 0, 0]}),
                             ("open_gripper", {"arm": "right"}), ("close_gripper", {"arm": "right", "code": 100})):
            out = service.handle(name, params)
            self.assertEqual(out.get("reason"), "observe_only", name)
        self.assertFalse([e for e in log if e[0] in ("MovL", "JointMovJ", "grip", "open_session")])
        self.assertTrue(service.handle("validate", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN]]})["ok"])
        self.assertTrue(service.handle("info", {})["observe_only"])
        tmp.cleanup()


class ModeGating(unittest.TestCase):
    def test_moving_arm_must_be_idle_enabled(self):
        log, driver, backend, service, tmp = live_service()
        backend._session("right")
        backend._arms["right"].mode = 7
        out = service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})
        self.assertEqual(out["reason"], "arm_not_ready")
        self.assertIn("RobotMode 7", out["detail"])
        backend._arms["right"].mode = 4                                 # disabled AFTER the session was opened: not allowed
        self.assertEqual(service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})["reason"], "arm_not_ready")
        tmp.cleanup()

    def test_disabled_before_first_enable_is_fine_other_arm_must_be_idle(self):
        log, driver, backend, service, tmp = live_service()
        backend._arms["right"].mode = 4                                 # not yet enabled: the lazy enable will do it
        self.assertTrue(service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN})["ok"])
        backend._arms["left"].mode = 10                                 # paused
        out = service.handle("goto_pose", {"arm": "right", "xyz": [-100, -440, 400], "rpy": DOWN})
        self.assertEqual(out["reason"], "arm_not_ready")
        self.assertIn("left", out["detail"])
        self.assertIn("10", out["detail"])
        tmp.cleanup()


class PayloadMemory(unittest.TestCase):
    def setUp(self):
        self.calib, self.backend, self.scene, self.limits, self.v, self.run_root = fx.make_stack()
        self.service = HarnessService(self.backend, self.calib, self.limits, self.run_root, StubPerception(), log=lambda *_: None)

    def test_remembered_until_gripper_opens_and_used_for_both_arms(self):
        pay = {"start_mm": 150, "end_mm": 230, "radius_mm": 30}      # beaker hanging below the fingertips
        self.assertTrue(self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN, "payload": pay})["ok"])
        low = {"arm": "right", "xyz": [-100, -450, 260], "rpy": DOWN}
        out = self.service.handle("goto_pose", low)                    # payload omitted: still checked with the beaker
        self.assertEqual(out["reason"], "below_table_clearance")
        # the other arm's capsules include the held beaker
        caps = [c[3] for c in self.service.validator._other_caps("left")]
        self.assertIn("payload", caps)
        self.assertNotIn("payload", [c[3] for c in self.service.validator._other_caps("right")])
        self.assertTrue(self.service.handle("open_gripper", {"arm": "right"})["ok"])
        self.assertTrue(self.service.handle("goto_pose", low)["ok"])   # beaker released: the pose is fine now

    def test_explicit_empty_payload_clears(self):
        pay = {"start_mm": 150, "end_mm": 230, "radius_mm": 30}
        self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 400], "rpy": DOWN, "payload": pay})
        self.assertTrue(self.service.handle("goto_pose", {"arm": "right", "xyz": [-100, -450, 380], "rpy": DOWN, "payload": {}})["ok"])
        self.assertNotIn("right", self.service.validator.held)


class WristSwing(unittest.TestCase):
    def _flipper(self, joint, deg):
        class Flip(FakeBackend):
            calls = 0

            def ik_base(self, arm, xyz, rpy, seed):
                j = super().ik_base(arm, xyz, rpy, seed)
                Flip.calls += 1
                if Flip.calls == 4:
                    j = list(j)
                    j[joint] += deg
                return j
        return Flip

    def test_wrist_jump_of_8_deg_refused_but_same_on_j1_allowed(self):
        calib, backend, scene, limits, v, _ = fx.make_stack()
        v.backend = self._flipper(5, 8.0)(calib, snap_dir=Path("/none"))
        with self.assertRaises(Refused) as ctx:
            v.plan_waypoints("right", [([-100, -450, 400], DOWN)])
        self.assertEqual(ctx.exception.reason, "ik_jump")
        v.backend = self._flipper(0, 8.0)(calib, snap_dir=Path("/none"))
        self.assertIsNotNone(v.plan_waypoints("right", [([-100, -450, 400], DOWN)]))

    def test_finer_sampling_near_the_wrist_singularity(self):
        calib, backend, scene, limits, v, _ = fx.make_stack()
        here = backend.read_state("right")["pose"]
        calm = v.plan_waypoints("right", [(here[:3], here[3:])], 10).samples            # zero-length leg: 1 sample
        self.assertEqual(calm, 1)
        backend.set_joints("right", [-90, 0, -90, 0, 10, 90])                           # J5 = 10 deg < 15: inside the fine zone
        here = backend.read_state("right")["pose"]
        fine = v.plan_waypoints("right", [(here[:3], here[3:])], 10).samples
        self.assertEqual(fine, 3)


class Gripper(unittest.TestCase):
    def test_wait_is_interruptible(self):
        log, driver, backend, service, tmp = live_service()
        backend._arms["left"].grip_moves = False                        # jaws never move: the wait would run to its 20 s timeout
        polls = []
        t0 = time.time()
        with self.assertRaises(MotionAborted):
            backend.set_gripper("left", 10, 5, lambda: polls.append(1) or len(polls) > 3)
        self.assertLess(time.time() - t0, 2.0)
        self.assertEqual(log[-1][0], "grip")                            # told the jaws to hold where they are
        tmp.cleanup()

    def test_stop_during_gripper_reports_stopped_and_errors_are_execution_errors(self):
        log, driver, backend, service, tmp = live_service()
        backend._arms["left"].grip_moves = False
        seq = service.stop_seq
        service._should_stop = lambda s: True
        out = service.handle("close_gripper", {"arm": "left", "code": 10})
        self.assertEqual((out["ok"], out["reason"], out["refused"]), (False, "stopped", False))
        service._should_stop = lambda s: False
        backend._arms["left"].grip_error = "serial port gone"
        out = service.handle("close_gripper", {"arm": "left", "code": 10})
        self.assertEqual((out["reason"], out["refused"]), ("execution_error", False))
        self.assertIn("serial port gone", out["detail"])
        tmp.cleanup()


class HostBinding(unittest.TestCase):
    def test_live_refuses_non_loopback_host(self):
        for host in ("0.0.0.0", "192.168.1.5"):
            with self.assertRaises(SystemExit) as ctx:
                server.main(["--backend", "live", "--allow-live", "--host", host])
            self.assertIn("loopback", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
