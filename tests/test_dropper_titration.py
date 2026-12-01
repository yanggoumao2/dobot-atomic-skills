"""Titration geometry (run_dropper --titrate) and the to-photo route: offline, no robot."""
import math
import unittest
from types import SimpleNamespace

from chem_demo.run_dropper import (TABLE, TIP_ABOVE_TABLE_IN_TUBE, TUBE_MOUTH_ABOVE_TABLE, DropperPick,
                                   build_parser, pad_offset_xy)
from chem_demo.to_photo import plan_legs


def _plan(**overrides):
    args = build_parser().parse_args(["--preflight", "--titrate", *overrides.pop("argv", [])])
    for k, v in overrides.items():
        setattr(args, k, v)
    pick = DropperPick.__new__(DropperPick)
    pick.args = args
    return pick.titration_plan


class TitrationPlanTest(unittest.TestCase):
    def test_tip_clears_tube_mouth_and_rim_by_the_clearance(self):
        plan = _plan()(123.0, [180.0, 0.0, 90.0])
        # tip hangs (tips - 3) below the fingertips; flange Z = TABLE + fingertip height
        tip = plan["carry_z"] - TABLE - (123.0 - TIP_ABOVE_TABLE_IN_TUBE)
        self.assertAlmostEqual(tip, max(95.0, TUBE_MOUTH_ABOVE_TABLE) + 20.0, delta=0.1)
        self.assertGreater(tip, 95.0 + 15.0)

    def test_taller_beaker_raises_the_carry(self):
        low = _plan()(123.0, [180.0, 0.0, 90.0])
        high = _plan(beaker_rim=140.0)(123.0, [180.0, 0.0, 90.0])
        self.assertAlmostEqual(high["carry_z"] - low["carry_z"], 140.0 - TUBE_MOUTH_ABOVE_TABLE, delta=0.1)

    def test_drips_over_the_beaker_centre_by_default(self):
        plan = _plan()(123.0, [180.0, 0.0, 90.0])
        self.assertLess(math.dist(plan["drip_xy"], plan["beaker_xy"]), 0.01)

    def test_drip_height_only_clears_the_rim(self):
        plan = _plan()(123.0, [180.0, 0.0, 90.0])
        tip_at_drip = plan["drip_z"] - TABLE - (123.0 - TIP_ABOVE_TABLE_IN_TUBE)
        self.assertAlmostEqual(tip_at_drip, 95.0 + 20.0, delta=0.1)
        self.assertLess(plan["drip_z"], plan["carry_z"])   # lower over the beaker: the centre is reachable

    def test_offset_moves_the_drip_point_toward_the_base(self):
        plan = _plan(drip_offset=15.0)(123.0, [180.0, 0.0, 90.0])
        self.assertLess(math.hypot(*plan["drip_xy"]), math.hypot(*plan["beaker_xy"]))
        self.assertLessEqual(math.dist(plan["drip_xy"], plan["beaker_xy"]), 34.0 - 12.0 + 1e-6)

    def test_flange_compensates_the_pad_offset_at_any_yaw(self):
        for yaw in (90.0, 0.0, -45.0, 180.0):
            rpy = [180.0, 0.0, yaw]
            plan = _plan()(123.0, rpy)
            pad = pad_offset_xy(rpy)
            hang = [plan["flange_xy"][0] + pad[0], plan["flange_xy"][1] + pad[1]]
            self.assertLess(math.dist(hang, plan["drip_xy"]), 0.02)

    def test_titrate_needs_live_or_preflight(self):
        from chem_demo.run_dropper import main
        with self.assertRaises(SystemExit):
            main(["--put-back", "--titrate"])


class JawOpeningTest(unittest.TestCase):
    def test_pre_close_no_wider_than_bulb_plus_lean_plus_small_margin(self):
        args = build_parser().parse_args(["--live"])
        from chem_demo.run_dropper import MM_PER_CODE
        lean = 14.6
        code = round((args.bulb_width + 2 * args.jaw_margin + 2 * lean) / MM_PER_CODE)
        self.assertLessEqual(code * MM_PER_CODE, 50.0)     # 11-30 run opened to 64 mm and dragged the tube


class AxisGraspGeometryTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from chem_demo import run_dropper as rd
        self.np, self.rd = np, rd
        self.bulb = [-287.5, -325.2, TABLE + 166.0]
        self.centre = [-302.4, -324.5]

    def test_axis_runs_from_tube_bottom_to_bulb_top(self):
        u = self.rd.dropper_axis(self.bulb, self.centre)
        tilt = math.degrees(math.acos(u[2]))
        self.assertAlmostEqual(tilt, math.degrees(math.atan2(14.9, 163.0)), delta=0.2)
        self.assertGreater(u[0], 0)          # leans toward the bulb side (+x here)

    def test_tilted_tool_points_down_the_dropper_and_keeps_heading(self):
        np, rd = self.np, self.rd
        u = rd.dropper_axis(self.bulb, self.centre)
        down = [180.0, 0.0, 79.6]
        rpy = rd.tilted_rpy(down, u)
        R = rd.pose_matrix([0, 0, 0, *rpy])[:3, :3]
        self.assertLess(np.linalg.norm(R[:, 2] + u), 1e-6)
        R0 = rd.pose_matrix([0, 0, 0, *down])[:3, :3]
        self.assertGreater(float(R[:, 0] @ R0[:, 0]), math.cos(math.radians(6)))   # jaw heading barely changes

    def test_vertical_dropper_needs_no_tilt(self):
        rd = self.rd
        u = rd.dropper_axis([-300, -320, TABLE + 166], [-300, -320])
        self.assertEqual(rd.tilted_rpy([180.0, 0.0, 90.0], u), [180.0, 0.0, 90.0])

    def test_pad_point_round_trip(self):
        np, rd = self.np, self.rd
        rpy = rd.tilted_rpy([180.0, 0.0, 79.6], rd.dropper_axis(self.bulb, self.centre))
        pad = np.array([-290.0, -325.0, 380.0])
        self.assertLess(np.linalg.norm(rd.pad_point_of(rd.tcp_for_pad(pad, rpy), rpy) - pad), 1e-9)
        # vertical tool: pad 16 mm above the fingertip TCP
        tcp = rd.tcp_for_pad(pad, [180.0, 0.0, 90.0])
        self.assertAlmostEqual(pad[2] - tcp[2], 16.0, places=6)

    def test_tilt_moves_the_flange_not_the_pad(self):
        # 23:50: the flange was placed as if it were the fingertip; tilting 5 deg about the flange swung
        # the tips ~16 mm sideways and the bulb ended outside the jaws.
        np, rd = self.np, self.rd
        down = [180.0, 0.0, 79.6]
        rpy = rd.tilted_rpy(down, rd.dropper_axis(self.bulb, self.centre))
        pad = np.array([-299.0, -311.0, 383.0])
        a, b = np.array(rd.tcp_for_pad(pad, down)), np.array(rd.tcp_for_pad(pad, rpy))
        self.assertAlmostEqual(np.linalg.norm((b - a)[:2]), 164.0 * math.sin(math.radians(5.23)), delta=1.0)

    def test_upright_turn_keeps_the_pad_point(self):
        np, rd = self.np, self.rd
        down = [180.0, 0.0, 79.6]
        rpy = rd.tilted_rpy(down, rd.dropper_axis(self.bulb, self.centre))
        pad = np.array([-290.0, -325.0, 500.0])
        a, b = rd.tcp_for_pad(pad, rpy), rd.tcp_for_pad(pad, down)
        self.assertLess(np.linalg.norm(rd.pad_point_of(a, rpy) - rd.pad_point_of(b, down)), 1e-9)

    def test_jaw_split_is_orthogonal(self):
        np, rd = self.np, self.rd
        T = np.eye(4)
        T[:3, :3] = rd.pose_matrix([0, 0, 0, 10.0, -20.0, 35.0])[:3, :3]
        d = np.array([1.0, 2.0, 0.5])
        along, across = rd.split_in_jaws(d, T)
        horiz = T[:3, :3] @ d
        self.assertAlmostEqual(along ** 2 + across ** 2, horiz[0] ** 2 + horiz[1] ** 2, places=6)


class ToPhotoLegsTest(unittest.TestCase):
    def test_goes_up_before_moving_across(self):
        legs = plan_legs([-117.6, -344.8, 415.5], [-300.0, -160.0, 535.0])
        self.assertEqual(legs[0], [-117.6, -344.8, 535.0])
        self.assertEqual(legs[-1], [-300.0, -160.0, 535.0])
        self.assertEqual(len(legs), 2)

    def test_never_descends_while_moving_across(self):
        legs = plan_legs([-200.0, -200.0, 560.0], [-300.0, -160.0, 535.0])
        self.assertEqual(legs[0], [-300.0, -160.0, 560.0])
        self.assertEqual(legs[1], [-300.0, -160.0, 535.0])


if __name__ == "__main__":
    unittest.main()
