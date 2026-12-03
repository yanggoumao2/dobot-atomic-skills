"""Titration geometry (run_dropper --titrate) and the to-photo route: offline, no robot."""
import math
import unittest

import cv2
import numpy as np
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

    def test_held_object_lands_on_the_drip_point_with_the_pad_across_offset(self):
        # 12-02 21:48: the grasp shifted the nominal pad 8 mm so the real pad centre sat on the rod, but the
        # carry placed the nominal pad on the target, so the rod stirred 8 mm off centre and hit the wall
        from unittest.mock import patch
        import chem_demo.run_dropper as rd
        for yaw in (90.0, 12.8, -45.0):
            rpy = [180.0, 0.0, yaw]
            planner = _plan()
            planner.__self__.T_tool_camera = np.eye(4)
            with patch.object(rd, "stored_across_offset", return_value=8.0):
                plan = planner(123.0, rpy)
            across = rd.across_dir_base(rpy, np.eye(4))[:2]
            pad = pad_offset_xy(rpy)
            held = [plan["flange_xy"][0] + pad[0] - 8.0 * across[0], plan["flange_xy"][1] + pad[1] - 8.0 * across[1]]
            self.assertLess(math.dist(held, plan["drip_xy"]), 0.02)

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


class RelaxAfterDripTest(unittest.TestCase):
    """Kunyu 12-02 17:04: still squeezed at the last drop code, the dropper dripped on the way back."""

    def run_titrate(self, relax):
        from types import SimpleNamespace
        from chem_demo.run_dropper import DropperPick
        order = []
        pick = DropperPick.__new__(DropperPick)
        pick.args = SimpleNamespace(relax_after_drip=relax)
        pick.log = {"titration": {"flange_xy": [0.0, 0.0], "drip_z": 400.0, "exit_xy": [0.5, 1.0]}}
        pick.jog = SimpleNamespace(xyz=[1.0, 2.0, 450.0], rpy=[180.0, 0.0, 0.0])
        pick.correct_over_beaker = lambda carry: True
        pick.straight = lambda xyz, label: order.append(("move", label))
        pick.save = lambda: None
        pick.side_frames = lambda tag: None
        pick.drip = lambda: {"start_code": 28, "reached": [26, 24, 22, 20, 19]}
        pick.grip = lambda code, speed, label: (order.append(("grip", code)) or {"final": code})
        pick.put_back = lambda log: (order.append(("put_back", None)) or "已放回")
        pick.titrate()
        return order

    def test_relaxes_to_the_pre_drip_code_before_moving_back(self):
        order = self.run_titrate(True)
        i = order.index(("grip", 28))
        self.assertEqual(order[i + 1][0], "move")                 # released before the return leg
        self.assertEqual(order[-1], ("put_back", None))
        moves = [label for kind, label in order if kind == "move"]
        self.assertTrue(moves[0].startswith("水平移出试管架"))          # level out of the rack first
        self.assertTrue(moves[-2].startswith("斜向上移回试管架外"))     # back up outside the rack,
        self.assertTrue(moves[-1].startswith("水平移回试管正上方"))     # then level over the tube
        self.assertEqual(moves[1], "斜向下移到烧杯中心上方（滴加点）")

    def test_can_be_switched_off(self):
        self.assertNotIn(("grip", 28), self.run_titrate(False))


class StirPlanTest(unittest.TestCase):
    """Glass rod held like the dropper: down into the target beaker, small circles, back up."""

    def plan(self, tip_below, **kw):
        from types import SimpleNamespace
        from chem_demo.run_dropper import DropperPick
        a = dict(beaker_rim=95.0, carry_clear=20.0, beaker_radius=34.0, stir_tip=15.0, stir_radius=8.0,
                 stir_laps=3, stir_points=12)
        a.update(kw)
        pick = DropperPick.__new__(DropperPick)
        pick.args = SimpleNamespace(**a)
        carry = {"tip_below_tips_mm": tip_below, "flange_xy": [-300.0, -390.0], "drip_z": 474.0}
        return pick.stir_plan(carry)

    def test_goes_down_to_the_stir_depth_and_circles_at_it(self):
        sp = self.plan(160.0)
        self.assertAlmostEqual(sp["drop_mm"], 95 + 20 - 15)
        self.assertEqual(sp["down"], [-300.0, -390.0, 374.0])
        self.assertEqual(len(sp["circle"]), 1 + 2 * 3 * 12)     # 3 laps one way, then 3 the other way
        for q in sp["circle"]:
            self.assertAlmostEqual(math.hypot(q[0] + 300.0, q[1] + 390.0), 8.0, places=1)
            self.assertEqual(q[2], 374.0)

    def test_turns_back_the_other_way_after_the_forward_laps(self):
        sp = self.plan(160.0, stir_laps=2, stir_back_laps=2, stir_points=8)
        pts = [(q[0] + 300.0, q[1] + 390.0) for q in sp["circle"]]
        turn = [math.copysign(1, a[0] * b[1] - a[1] * b[0]) for a, b in zip(pts, pts[1:])]
        self.assertEqual(turn[:16], [1.0] * 16)                  # forward laps: counter-clockwise
        self.assertEqual(turn[16:], [-1.0] * 16)                 # then the same laps clockwise
        self.assertAlmostEqual(pts[16][0], 8.0, places=1)        # the turn-back happens at the start point
        self.assertAlmostEqual(pts[-1][0], 8.0, places=1)

    def test_short_rod_is_refused_before_the_fingers_reach_the_rim(self):
        with self.assertRaisesRegex(RuntimeError, "太短"):
            self.plan(80.0)            # fingertips would be 95 mm above the table = at the rim

    def test_radius_must_stay_off_the_wall(self):
        with self.assertRaisesRegex(RuntimeError, "半径"):
            self.plan(160.0, stir_radius=25.0)


class RackItemsTest(unittest.TestCase):
    """Dropper bulb / rod connector from one top RGB-D frame, no stored position (Kunyu 12-02)."""

    class Cam:
        # camera 1000 mm above the table plane z = TABLE, looking straight down (image x = base x,
        # image y = -base y), centred over (-320, -320)
        def __init__(self, table):
            self.K = np.array([[500.0, 0, 640], [0, 500.0, 360], [0, 0, 1]])
            self.c = np.array([-320.0, -320.0, table + 1000.0])
            self.T_base_camera = np.eye(4)
            self.T_base_camera[:3, :3] = np.diag([1.0, -1.0, -1.0])
            self.T_base_camera[:3, 3] = self.c

        def pixel(self, xyz):
            pc = self.T_base_camera[:3, :3].T @ (np.asarray(xyz, float) - self.c)
            uvw = self.K @ pc
            return uvw[:2] / uvw[2], pc[2]

        def ray_to_plane(self, px, z):
            ray = self.T_base_camera[:3, :3] @ (np.linalg.inv(self.K) @ np.array([px[0], px[1], 1.0]))
            t = (z - self.c[2]) / ray[2]
            return self.c + t * ray

    def scene(self, items, outside=None):
        from chem_demo.run_dropper import TABLE
        cam = self.Cam(TABLE)
        color = np.full((720, 1280, 3), 235, np.uint8)
        depth = np.full((720, 1280), 1000.0, np.float32)
        cv2.rectangle(color, (440, 260), (840, 460), (0, 110, 255), -1)       # orange rack (BGR)
        for xy, top in items + ([outside] if outside else []):
            (u, v), d = cam.pixel([xy[0], xy[1], TABLE + top])
            cv2.circle(color, (int(u), int(v)), 7, (200, 80, 20), -1)          # blue top
            cv2.circle(depth, (int(u), int(v)), 7, float(d), -1)
        return color, depth, cam

    def test_lower_blue_top_is_the_dropper_higher_is_the_rod(self):
        from chem_demo.run_dropper import top_rack_items
        color, depth, cam = self.scene([((-300.0, -320.0), 153.0), ((-360.0, -310.0), 202.0)],
                                       outside=((200.0, -320.0), 160.0))
        found = top_rack_items(color, depth, cam)
        self.assertTrue(found["ok"], found.get("reason"))
        np.testing.assert_allclose(found["dropper"]["xy"], [-300.0, -320.0], atol=2.0)
        np.testing.assert_allclose(found["rod"]["xy"], [-360.0, -310.0], atol=2.0)
        self.assertAlmostEqual(found["dropper"]["top_above_table"], 153.0, delta=2.0)

    def test_one_blue_top_is_not_guessed(self):
        from chem_demo.run_dropper import top_rack_items
        color, depth, cam = self.scene([((-300.0, -320.0), 153.0)])
        found = top_rack_items(color, depth, cam)
        self.assertFalse(found["ok"])


class RackExitTest(unittest.TestCase):
    """12-02 21:18: the rod was carried down and across in one straight leg and dragged the rack.
    The carried tip now leaves the rack zone at the carry height before it may descend."""
    ZONE = [[-420.0, -350.0], [-280.0, -350.0], [-280.0, -270.0], [-420.0, -270.0]]   # rack footprint

    def test_exit_is_the_first_point_clear_of_the_rack_by_the_margin(self):
        from chem_demo.run_dropper import RACK_EXIT_MARGIN_MM, exit_point, zone_distance
        start, end = [-385.0, -303.0], [-297.0, -420.0]          # rod tube -> beaker beside the rack
        ex = exit_point(start, end, self.ZONE)
        self.assertLessEqual(zone_distance(self.ZONE, ex), -RACK_EXIT_MARGIN_MM + 0.01)
        back = [ex[0] - (end[0] - start[0]) * 0.02, ex[1] - (end[1] - start[1]) * 0.02]
        self.assertGreater(zone_distance(self.ZONE, back), -RACK_EXIT_MARGIN_MM)   # not later than needed
        self.assertGreater(math.dist(ex, end), 1.0)              # still short of the beaker

    def test_beaker_inside_the_zone_means_level_all_the_way(self):
        from chem_demo.run_dropper import exit_point
        self.assertEqual(exit_point([-385.0, -303.0], [-300.0, -300.0], self.ZONE), [-300.0, -300.0])

    def test_no_rack_zone_refuses_to_carry(self):
        from chem_demo.run_dropper import DropperPick
        pick = DropperPick.__new__(DropperPick)
        pick.rack_zone = None
        with self.assertRaisesRegex(RuntimeError, "试管架范围"):
            pick.plan_exit({"flange_xy": [-297.0, -420.0]}, [-385.0, -303.0, 495.0], [180.0, 0.0, 90.0])


class BeakerRimFitTest(unittest.TestCase):
    def test_partly_hidden_rim_gives_centre_and_radius(self):
        from chem_demo.run_dropper import TABLE, tube_rim, BEAKER_RIM_RADII
        K = np.array([[420.0, 0, 424], [0, 420.0, 240], [0, 0, 1]])
        cam = np.array([-290.0, -370.0, TABLE + 300.0])
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])      # looking straight down
        T[:3, 3] = cam
        depth = np.zeros((480, 848), np.float32)
        centre, R, rim_z = np.array([-284.0, -362.0]), 35.0, TABLE + 95.0
        for t in np.radians(np.arange(-100, 100, 0.25)):    # 200 deg of the rim (the held rod hides the rest)
            for dr in (-0.6, 0.0, 0.6):
                p = np.array([centre[0] + (R + dr) * np.cos(t), centre[1] + (R + dr) * np.sin(t), rim_z])
                pc = T[:3, :3].T @ (p - cam)
                u, v = (K @ pc)[:2] / pc[2]
                depth[int(round(v)), int(round(u))] = pc[2]
        rim = tube_rim(depth, K, T, [-290.0, -370.0], rim_z, search_mm=60.0, radii=BEAKER_RIM_RADII, what="杯口")
        self.assertTrue(rim["ok"], rim.get("reason"))
        self.assertLess(math.dist(rim["centre"], centre), 1.5)
        self.assertAlmostEqual(rim["radius"], 35.0, delta=1.0)


class OverBeakerCentreTest(unittest.TestCase):
    """12-02 22:28: the wrist rim fit (270 deg, residual 0.6 mm, 740 points) put the rim centre 31 mm from
    the segmentation centre; the old 15 mm cap discarded it and the rod stirred against the wall."""

    FIT_2228 = {"ok": True, "centre": [-313.95, -394.23], "radius": 38.0, "inliers": 740, "points": 2050,
                "residual_mm": 0.59, "arc_deg": 270}

    def pick(self, fit, stir=False):
        import tempfile
        from pathlib import Path
        from unittest import mock
        import chem_demo.run_dropper as rd
        pick = rd.DropperPick.__new__(rd.DropperPick)
        pick.args = SimpleNamespace(beaker_rim=94.0, beaker_radius=43.5, carry_clear=10.0, stir_tip=15.0,
                                    stir_radius=10.0, stir_laps=5, stir_back_laps=5, stir_points=8)
        out = Path(tempfile.mkdtemp())
        (out / "frames").mkdir()
        pick.out_dir = out
        pick.camera = SimpleNamespace(grab=lambda **kw: {"color": np.zeros((4, 4, 3), np.uint8),
                                                         "depth": np.zeros((4, 4))}, K=np.eye(3))
        pick.T_tool_camera = np.eye(4)
        self.routes = []
        pick.jog = SimpleNamespace(xyz=[-284.8, -374.1, 495.3], rpy=[180.0, 0.0, 6.0],
                                   check_route=lambda legs: self.routes.append(list(legs)) or [])
        carry = {"beaker_xy": [-289.7, -374.9], "drip_xy": [-289.7, -374.9], "flange_xy": [-284.76, -374.12],
                 "drip_z": 474.3, "tip_below_tips_mm": 130.1, "beaker_rim_above_table": 94.0}
        pick.log = {"titration": carry}
        if stir:
            pick.log["stir"] = pick.stir_plan(carry)
        patch = mock.patch.object(rd, "tube_rim", lambda *a, **k: dict(fit))
        patch.start()
        self.addCleanup(patch.stop)
        return pick, carry

    def test_clean_fit_31_mm_away_moves_the_stirring_point_onto_the_rim_centre(self):
        pick, carry = self.pick(self.FIT_2228, stir=True)
        self.assertTrue(pick.correct_over_beaker(carry))
        self.assertLess(math.dist(carry["beaker_xy"], self.FIT_2228["centre"]), 0.05)
        self.assertLess(math.dist(carry["drip_xy"], self.FIT_2228["centre"]), 0.05)
        down = pick.log["stir"]["down"]
        self.assertLess(math.dist(down[:2], carry["flange_xy"]), 0.05)
        # every stirring point stays inside the measured rim: the circle is centred on it now
        for p in pick.log["stir"]["circle"]:
            off = math.dist([p[0] - carry["flange_xy"][0], p[1] - carry["flange_xy"][1]], [0, 0])
            self.assertLessEqual(off, pick.args.stir_radius + 0.05)
        self.assertEqual(len(self.routes), 1)          # the moved route was IK-checked before any move
        self.assertEqual(self.routes[0][0], [*carry["flange_xy"], carry["drip_z"]])   # one leg straight down onto it

    def test_weak_or_far_fit_leaves_the_point_and_says_so(self):
        for bad in ({"arc_deg": 120}, {"residual_mm": 3.0}, {"inliers": 80},
                    {"centre": [-340.0, -410.0]}):          # 58 mm away: another object
            pick, carry = self.pick({**self.FIT_2228, **bad}, stir=True)
            before = dict(carry)
            self.assertFalse(pick.correct_over_beaker(carry))
            self.assertEqual(carry, before)

    def test_unreachable_moved_route_restores_the_plan(self):
        pick, carry = self.pick(self.FIT_2228, stir=True)
        before, stir_before = dict(carry), pick.log["stir"]

        def refuse(legs):
            raise RuntimeError("unreachable")
        pick.jog.check_route = refuse
        self.assertFalse(pick.correct_over_beaker(carry))
        self.assertEqual(carry, before)
        self.assertIs(pick.log["stir"], stir_before)


class StirNeedsTrustedCentreTest(unittest.TestCase):
    def run_titrate(self, centred, stir=True):
        order = []
        pick = DropperPick.__new__(DropperPick)
        pick.args = SimpleNamespace(stir=stir, relax_after_drip=False)
        pick.log = {"titration": {"flange_xy": [0.0, 0.0], "drip_z": 400.0, "exit_xy": [0.5, 1.0]}}
        pick.jog = SimpleNamespace(xyz=[1.0, 2.0, 450.0], rpy=[180.0, 0.0, 0.0])
        pick.straight = lambda xyz, label: order.append(("move", label, list(xyz)))
        pick.save = lambda: None
        pick.correct_over_beaker = lambda carry: centred
        pick.stir = lambda lifted: order.append(("stir",)) or "stirred"
        pick.put_back = lambda log: (order.append(("put_back",)) or "已放回")
        pick.side_frames = lambda tag: None
        pick.drip = lambda: order.append(("drip",)) or {"start_code": 28, "reached": [26]}
        return pick.titrate(), order

    def test_no_trusted_centre_puts_the_rod_back_without_entering_the_beaker(self):
        result, order = self.run_titrate(False)
        self.assertNotIn(("stir",), order)
        self.assertEqual(order[-1], ("put_back",))
        self.assertTrue(all(step[2][2] >= 450.0 for step in order if step[0] == "move"))   # never lower
        self.assertIn("没搅拌", result)

    def test_no_trusted_centre_does_not_drip_either(self):
        result, order = self.run_titrate(False, stir=False)
        self.assertNotIn(("drip",), order)
        self.assertEqual(order[-1], ("put_back",))
        self.assertTrue(all(step[2][2] >= 450.0 for step in order if step[0] == "move"))
        self.assertIn("没滴", result)

    def test_trusted_centre_goes_down_onto_it(self):
        _, order = self.run_titrate(True)
        moves = [step for step in order if step[0] == "move"]
        self.assertEqual(moves[1][1], "斜向下移到烧杯中心上方")
        self.assertEqual(moves[1][2], [0.0, 0.0, 400.0])
        self.assertEqual(order[-1], ("stir",))
