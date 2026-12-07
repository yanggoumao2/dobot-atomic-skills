"""Every refusal reason of the motion validator, plus the paths that must be accepted."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import ah_fixtures as fx
from agent_harness import frames as F
from agent_harness.backends import FakeBackend, IKError
from agent_harness.limits import Limits
from agent_harness.validator import Refused

DOWN = [180.0, 0.0, 90.0]            # right-arm tool pointing down (home orientation)


class Base(unittest.TestCase):
    def setUp(self):
        self.calib, self.backend, self.scene, self.limits, self.v, self.run_root = fx.make_stack()

    def refusal(self, fn, *args, **kw) -> Refused:
        with self.assertRaises(Refused) as ctx:
            fn(*args, **kw)
        return ctx.exception


class Accepts(Base):
    def test_clear_vertical_move_is_planned(self):
        plan = self.v.plan_waypoints("right", [([-100, -450, 400], DOWN)], speed=10)
        self.assertEqual(plan.speed, 10)
        self.assertGreater(plan.samples, 5)
        np.testing.assert_allclose(plan.legs[0]["world"]["xyz"], [-100, -450, 400], atol=1e-3)
        np.testing.assert_allclose(plan.legs[0]["joints"], self.backend.ik_base("right", plan.legs[0]["xyz"], plan.legs[0]["rpy"], plan.legs[0]["joints"]), atol=1e-6)

    def test_left_arm_world_pose_is_converted(self):
        plan = self.v.plan_waypoints("left", [([-250, -900, 420], DOWN)], speed=10)
        bx = plan.legs[0]["xyz"]                     # left-base coordinates: ~ (266, -162) = near the left photo pose
        expected = (np.linalg.inv(self.calib.T_world_left) @ np.array([-250, -900, 420, 1.0]))[:3]
        np.testing.assert_allclose(bx, expected, atol=1e-6)
        np.testing.assert_allclose(bx[:2], [266.0, -162.0], atol=10.0)
        self.assertAlmostEqual(bx[2], 423.0, delta=0.5)               # left base sits 3 mm below the right base plane
        wx, _ = F.pose_base_to_world(self.calib.T_world_left, bx, plan.legs[0]["rpy"])
        np.testing.assert_allclose(wx, [-250, -900, 420], atol=1e-6)

    def test_joint_move_ok(self):
        plan = self.v.plan_joints("right", [-80, 0, -90, 0, 90, 90], speed=10)
        self.assertEqual(plan.kind, "joints")

    def test_allow_links_lets_fingers_reach_a_registered_object(self):
        self.scene.set_dynamic([{"name": "beaker", "x": -100, "y": -450, "radius": 30, "z_bottom": 60, "z_top": 140}])
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 300], DOWN)], 10).reason, "collision_scene")
        self.scene.set_dynamic([{"name": "beaker", "x": -100, "y": -450, "radius": 30, "z_bottom": 60, "z_top": 140,
                                 "allow_links": ["fingers", "gripper"]}])
        self.assertIsNotNone(self.v.plan_waypoints("right", [([-100, -450, 300], DOWN)], 10))


class RefusalReasons(Base):
    def test_stop_file(self):
        (self.run_root / "STOP").write_text("x")
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 400], DOWN)]).reason, "stop_file")
        self.assertEqual(self.refusal(self.v.plan_joints, "right", [-90, 0, -90, 0, 90, 90]).reason, "stop_file")

    def test_unknown_arm_and_bad_input(self):
        self.assertEqual(self.refusal(self.v.plan_waypoints, "middle", [([0, 0, 0], DOWN)]).reason, "unknown_arm")
        for bad in ([([float("nan"), -450, 400], DOWN)], [([1, 2], DOWN)], [], "x", [([1, 2, 3],)]):
            self.assertEqual(self.refusal(self.v.plan_waypoints, "right", bad).reason, "bad_input", bad)
        self.assertEqual(self.refusal(self.v.plan_joints, "right", [1, 2, 3]).reason, "bad_input")
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 400], DOWN)], speed=0).reason, "bad_input")
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 400], DOWN)], speed=5, blend=99).reason, "blend_not_allowed")

    def test_too_fast(self):
        r = self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 400], DOWN)], speed=31)
        self.assertEqual(r.reason, "too_fast")
        self.assertIn("30", r.detail)
        self.assertEqual(self.refusal(self.v.plan_joints, "right", [-90, 0, -90, 0, 90, 90], speed=100).reason, "too_fast")

    def test_jump_and_waypoint_count(self):
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 1200], DOWN)]).reason, "outside_workspace")
        lim = Limits(max_jump_mm=100.0)
        _, _, _, _, v, _ = fx.make_stack(lim)
        self.assertEqual(self.refusal(v.plan_waypoints, "right", [([-100, -450, 400], DOWN)]).reason, "jump_too_large")
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-117, -345, 415], DOWN)] * 41).reason, "too_many_waypoints")
        self.assertEqual(self.refusal(self.v.plan_joints, "right", [-90, 0, -90, 0, 90, 291]).reason, "jump_too_large")

    def test_outside_workspace_box(self):
        r = self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 700], DOWN)])
        self.assertEqual((r.reason, r.index), ("outside_workspace", 0))
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -50, 400], DOWN)]).reason, "outside_workspace")

    def test_ik_unreachable(self):
        r = self.refusal(self.v.plan_waypoints, "right", [([-555, -110, 600], DOWN)])
        self.assertIn(r.reason, ("ik_unreachable", "ik_jump"))      # the wrist threshold may trip first on the way out
        self.assertTrue(self.v.solve_ik("right", [-555, -110, 600], DOWN)["reachable"] is False)

    def test_ik_branch_jump(self):
        class Flip(FakeBackend):
            calls = 0

            def ik_base(self, arm, xyz, rpy, seed):
                j = super().ik_base(arm, xyz, rpy, seed)
                Flip.calls += 1
                if Flip.calls == 4:
                    j = [j[0] + 40.0, *j[1:]]
                return j
        self.backend = Flip(self.calib, snap_dir=Path("/nonexistent"))
        self.v.backend = self.backend
        self.assertEqual(self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 400], DOWN)]).reason, "ik_jump")

    def test_joint_limits_and_wrist(self):
        _, _, _, _, tight, _ = fx.make_stack(Limits(joint_limits=((-355, 355), (-20, 20), (-150, 150), (-355, 355), (-355, 355), (-355, 355))))
        self.assertEqual(self.refusal(tight.plan_joints, "right", [-90, 30, -90, 0, 90, 90]).reason, "joint_limit")
        _, _, _, _, fold, _ = fx.make_stack(Limits(max_elbow_deg=100.0))
        r = self.refusal(fold.plan_joints, "right", [-90, 0, -110, 0, 90, 90])
        self.assertEqual(r.reason, "joint_limit")
        self.assertIn("elbow", r.detail)
        r = self.refusal(self.v.plan_joints, "right", [-90, 0, -90, 0, 2, 90])
        self.assertEqual(r.reason, "wrist_singularity")

    def test_below_table_clearance(self):
        r = self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 200], DOWN)])     # fingertips at z = 20 < table 60
        self.assertEqual(r.reason, "below_table_clearance")
        self.assertIn("table", r.detail)
        # a payload hanging below the fingers lowers the limit
        ok = self.v.plan_waypoints("right", [([-100, -450, 260], DOWN)], 10)
        self.assertIsNotNone(ok)
        r = self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 260], DOWN)], 10, 0, {"start_mm": 150, "end_mm": 230, "radius_mm": 30})
        self.assertEqual(r.reason, "below_table_clearance")

    def test_collision_with_furniture(self):
        r = self.refusal(self.v.plan_waypoints, "right", [([-327, -260, 280], DOWN)])      # tube rack
        self.assertEqual(r.reason, "collision_scene")
        self.assertIn("rack", r.detail)
        r = self.refusal(self.v.plan_waypoints, "right", [([-100, -300, 230], DOWN)])      # right balance pan + table
        self.assertIn(r.reason, ("collision_scene", "below_table_clearance"))

    def test_collision_other_arm(self):
        # left arm hovering where the right arm wants to go (world (-100, -560, 420), the middle of the table)
        fx.move_arm_to_world(self.calib, self.backend, "left", [-100, -560, 420], [180, 0, 90])
        r = self.refusal(self.v.plan_waypoints, "right", [([-100, -500, 420], DOWN)])
        self.assertEqual(r.reason, "collision_other_arm")

    def test_refusal_is_structured(self):
        d = self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 200], DOWN)]).to_dict()
        for key in ("ok", "refused", "reason", "detail", "waypoint_index", "pose_world", "hint"):
            self.assertIn(key, d)
        self.assertFalse(d["ok"])
        self.assertTrue(d["refused"])

    def test_refusal_does_not_move_anything(self):
        before = self.backend.read_state("right")["joints"]
        self.refusal(self.v.plan_waypoints, "right", [([-100, -450, 400], DOWN), ([-100, -450, 200], DOWN)])
        self.assertEqual(self.backend.read_state("right")["joints"], before)
        self.assertEqual(self.backend.history, [])


class SolveIk(Base):
    def test_reports_unsafe_pose(self):
        out = self.v.solve_ik("right", [-100, -450, 200], DOWN)
        self.assertTrue(out["reachable"])
        self.assertFalse(out["safe"])
        self.assertEqual(out["unsafe_reason"], "below_table_clearance")
        out = self.v.solve_ik("right", [-100, -450, 400], DOWN)
        self.assertTrue(out["safe"])


if __name__ == "__main__":
    unittest.main()
