"""Offline checks for how run_pour groups the planned samples into controller motions."""

from __future__ import annotations

import unittest

from chem_demo.run_pour import segments, way_back


def _forward():
    names = [("lift", 2), ("transit", 3), ("pretilt", 4), ("pour", 2)]
    out, i = [], 0
    for name, n in names:
        steps = []
        for _ in range(n):
            i += 1
            steps.append({"index": i, "phase": name})
        out.append((name, steps))
    return out


class SegmentsTest(unittest.TestCase):
    def test_full_pour_is_one_blended_motion_in_plan_order(self):
        forward = _forward()
        groups = segments(forward, continuous=True)
        self.assertEqual(len(groups), 1)
        name, steps = groups[0]
        self.assertEqual(name, "lift+transit+pretilt+pour")
        self.assertEqual([s["index"] for s in steps], list(range(1, 12)))

    def test_rehearsals_stop_after_every_phase(self):
        forward = _forward()[:3]  # --until pretilt
        groups = segments(forward, continuous=False)
        self.assertEqual([g[0] for g in groups], ["lift", "transit", "pretilt"])

    def test_beaker_style_full_pour_is_one_motion_and_speeds_up_in_motion_at_110(self):
        """execute_pour's grouping with a recording fake arm: nothing reaches a controller."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from chem_demo import run_pour

        steps, i = [], 0
        for name, thetas in (("lift", [0, 0]), ("transit", [0, 0]), ("pretilt", [20, 45]), ("down", [45, 45]),
                             ("flow", [52, 60]), ("pour", [80, 100, 110, 115, 120])):
            for t in thetas:
                i += 1
                steps.append({"index": i, "phase": name, "theta_deg": t, "xyz": [0, 0, i], "rpy": [0, 0, 0],
                              "joints": [i] * 6})
        plan = SimpleNamespace(steps=[{"index": 0, "phase": "hold", "theta_deg": 0, "xyz": [0, 0, 0], "rpy": [0, 0, 0],
                                       "joints": [0] * 6}] + steps,
                               theta_max_deg=120.0, theta_pre_deg=45.0, flow_from_deg=60.0, pivot_above_mm=60.0,
                               lip_above_rim_mm=40.0, lip_xyz=[0, 0, 0], style="beaker")
        moved, speeds, at = [], [], [None]

        class Dash:
            def __getattr__(self, cmd):
                return lambda value: speeds.append((cmd, value, len(moved), at[0])) or "0,{},SpeedFactor();"

        class Arm:
            rig = SimpleNamespace(dashboard=Dash())
            reported = 0

            def move_joint(self, xyz, rpy, joints):
                moved.append(joints[0])

            def wait(self, xyz, rpy, joints, stop, progress=None, timeout_s=None):
                # the arm passes every queued sample in order and reports its joints while moving
                for j in moved[self.reported:]:
                    at[0] = j
                    if progress is not None:
                        progress({"joints": [j] * 6, "pose": [0, 0, j, 0, 0, 0], "mode": 7})
                self.reported = len(moved)

            def read(self):
                return {"pose": [0, 0, moved[-1], 0, 0, 0]}

            def gripper_position(self):
                return 180

        group_ends = []
        real_read = Arm.read
        with patch("chem_demo.run_handoff._joint_speed", lambda arm: speeds.append(("normal", 0, len(moved), at[0]))), \
                patch("chem_demo.run_neck_pick._stop_key", lambda: False), \
                patch("task_skills.chemistry.driver._reply_status", lambda reply: 0), \
                patch("task_skills.run_cartesian_jog._rotation_angle_deg", lambda a, b: 0.0), \
                patch.object(Arm, "read", lambda self: (group_ends.append(moved[-1]), real_read(self))[1]), \
                patch.object(run_pour, "lip_overlay", lambda *a: None), \
                patch("time.sleep", lambda s: None):
            sight = SimpleNamespace(top_frame=lambda: __import__("numpy").zeros((2, 2, 3), "uint8"))
            import cv2  # noqa: F401 - execute_pour writes the photos with cv2
            from tempfile import TemporaryDirectory
            with TemporaryDirectory() as tmp, patch("cv2.imwrite", lambda *a: True):
                ok = run_pour.execute_pour(Arm(), sight, plan, None, until=None, dwell_s=0.0, jaw=180,
                                           jaw_change_limit=8, directory=__import__("pathlib").Path(tmp),
                                           outcome={}, front=lambda name: None)
        self.assertTrue(ok)
        forward = list(range(1, len(steps) + 1))
        self.assertEqual(moved[:len(forward)], forward)                   # every planned sample, in order
        # ONE stop after lift+transit (4), then pretilt..120 deg as one queued motion (15), then back (0)
        self.assertEqual(group_ends, [4, 15, 0])
        slow_at = [(n, a) for cmd, v, n, a in speeds if cmd == "SpeedFactor" and v == run_pour.POUR_SLOW_FACTOR]
        fast_at = [(n, a) for cmd, v, n, a in speeds if cmd == "SpeedFactor" and v == run_pour.POUR_FAST_FACTOR]
        self.assertEqual(slow_at, [(4, 4)])       # slow before the whole tilt is queued
        self.assertEqual(fast_at, [(15, 13)])     # everything queued; sped up while passing 110 deg (sample 13)

    def test_way_back_retraces_every_sample_to_the_hold(self):
        forward = _forward()
        back = way_back(forward, {"index": 0, "phase": "hold"})
        self.assertEqual([s["index"] for s in back], list(range(10, -1, -1)))



class GraspOffsetTest(unittest.TestCase):
    """chem_demo.grasp_offset: the predicted mouth ring moves rigidly with the in-hand offset."""

    def _plan(self):
        return {"pour_dir": [1.0, 0.0, 0.0], "theta_pre_deg": 60.0, "lip_xyz": [0.0, -700.0, 280.0],
                "steps": [{"phase": "transit", "lip": [-80.0, -700.0, 300.0]}]}

    def test_upright_ring_shifts_by_the_offset(self):
        import numpy as np
        from chem_demo.grasp_offset import ring_points
        tool = np.array([0.0, -1.0, 0.0])
        a, _ = ring_points(self._plan(), tool, np.zeros(3))
        b, _ = ring_points(self._plan(), tool, np.array([10.0, 20.0, 5.0]))
        np.testing.assert_allclose(b.mean(axis=0) - a.mean(axis=0), [5.0, -10.0, 20.0], atol=1e-6)

    def test_tilted_ring_keeps_the_lip_on_its_rim(self):
        import numpy as np
        from chem_demo.grasp_offset import ring_points
        _, t = ring_points(self._plan(), np.array([0.0, -1.0, 0.0]), np.zeros(3))
        lip = np.array([0.0, -700.0, 280.0 + 180.0])   # ring points are in the fingertip convention
        self.assertLess(float(np.min(np.linalg.norm(t - lip, axis=1))), 1e-6)


if __name__ == "__main__":
    unittest.main()
