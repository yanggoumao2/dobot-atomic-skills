"""Offline checks for the pour planner and the full-pose Nova 2 kinematics it relies on."""

from __future__ import annotations

import math
import unittest

import numpy as np

from chem_demo.handoff_plan import HandoffConfig, _rot
from chem_demo.nova2_model import flange_matrix, fk_pose, ik_numeric, link_points
from chem_demo.pour_plan import (
    BOTTLE_HEIGHT_MM,
    GRASP_ABOVE_BOTTOM_MM,
    PourConfig,
    PourGeometry,
    PourInfeasible,
    Vessel,
    plan_pour,
)

# Controller InverseSolution answers recorded in run-20261123_172644 (preflight_plan.json).
CONTROLLER = [
    ([-137.5107, -545.0587, 314.3079], [0.0, 90.0, -84.82899242444398],
     [-93.469742, -73.45905, -45.47673, 119.036304, 98.650448, 90.059541]),
    ([-153.7338, -365.7912, 314.3079], [0.0, 90.0, -84.82899242444398],
     [-98.740467, -50.169026, -107.791222, 158.066084, 103.932599, 90.066224]),
]
HOLD_XYZ = [-141.7327, -523.7518, 276.5405]          # right flange after the 17:30 handoff down-check
HOLD_RPY = [0.0, 90.0, -84.82899242444398]
WRIST_UP = [-94.18, -52.07, -37.67, -90.26, -99.35, -90.0]
WRIST_DOWN = [-94.18, -74.75, -53.9, 128.65, 99.35, 90.0]
L = 180.0
BEAKER = Vessel("left_beaker", 15.0, -691.7, 23.7, 339.73 - L, 420.73 - L)   # 11-21 top-camera fit
OBSTACLES = [Vessel("centre_beaker", -155.7, -520.0, 37.8, 240.18 - L, 329.39 - L),
             Vessel("right_beaker", 30.1, -325.9, 25.2, 339.73 - L, 419.97 - L),
             Vessel("right_balance", 30.1, -325.9, 110.0, 240.18 - L, 339.73 - L)]


def angle_between(R1, R2) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R1.T @ R2)) - 1.0) / 2.0))))


class KinematicsTest(unittest.TestCase):
    def test_fk_matches_controller(self):
        for xyz, rpy, joints in CONTROLLER:
            pose = fk_pose(joints)
            self.assertLess(max(abs(a - b) for a, b in zip(pose["xyz"], xyz)), 0.5)
            self.assertLess(angle_between(flange_matrix(joints), _rot(rpy)), 0.15)  # TOOL_AT_ZERO is rounded

    def test_ik_returns_the_controller_branch_from_a_nearby_seed(self):
        for xyz, rpy, joints in CONTROLLER:
            seed = [j + 4.0 for j in joints]
            q = ik_numeric(xyz, rpy, seed)
            self.assertLess(max(abs(math.remainder(a - b, 360.0)) for a, b in zip(q, joints)), 0.5)

    def test_ik_never_accepts_an_orientation_off_by_180_degrees(self):
        # The first version measured the orientation error with the skew part only, which is zero at
        # 180 deg, and "converged" onto flipped tools from random seeds.
        rng = np.random.default_rng(3)
        target = _rot(HOLD_RPY)
        for _ in range(25):
            try:
                q = ik_numeric(HOLD_XYZ, HOLD_RPY, rng.uniform(-180.0, 180.0, 6).tolist(), iterations=80)
            except RuntimeError:
                continue
            self.assertLess(angle_between(flange_matrix(q), target), 0.05)

    def test_both_wrist_branches_hold_the_same_pose(self):
        for seed in (WRIST_UP, WRIST_DOWN):
            q = ik_numeric(HOLD_XYZ, HOLD_RPY, seed)
            self.assertLess(angle_between(flange_matrix(q), _rot(HOLD_RPY)), 0.05)
        up = link_points(ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_UP))["wrist1"][2]
        down = link_points(ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_DOWN))["wrist1"][2]
        self.assertGreater(up, HOLD_XYZ[2] + 100.0)
        self.assertLess(down, HOLD_XYZ[2] - 100.0)


class GeometryTest(unittest.TestCase):
    def setUp(self):
        self.geo = PourGeometry(HOLD_XYZ, HOLD_RPY, BEAKER)

    def test_tilt_axis_is_the_tool_axis_and_pour_faces_the_beaker(self):
        self.assertGreater(abs(float(self.geo.k @ self.geo.n)), 0.999)
        to_beaker = np.array([BEAKER.x, BEAKER.y, 0.0]) - np.array([*self.geo.grasp[:2], 0.0])
        self.assertGreater(float(self.geo.d @ to_beaker), 0.0)

    def test_zero_tilt_at_the_hold_lip_is_the_hold_pose(self):
        p, rpy, _ = self.geo.pose(0.0, self.geo.lip_hold)
        np.testing.assert_allclose(p, HOLD_XYZ, atol=1e-6)
        self.assertLess(angle_between(_rot(rpy), _rot(HOLD_RPY)), 1e-6)

    def test_lip_stays_put_while_tilting(self):
        lip = np.array([10.0, -692.0, 270.0])
        for theta in (0.0, 45.0, 90.0, 120.0):
            p, rpy, _ = self.geo.pose(theta, lip)
            # the lip, carried rigidly with the flange, must land back on the same point
            R = _rot(rpy)
            lip_in_flange = _rot(HOLD_RPY).T @ (self.geo.lip_hold - np.asarray(HOLD_XYZ))
            np.testing.assert_allclose(p + R @ lip_in_flange, lip, atol=1e-6)
            # and the bottle mouth top ring stays around it (the lip is the lowest-reaching point of the neck)
            pts = self.geo.bottle_points(theta, lip)
            self.assertLess(float(np.min(np.linalg.norm(pts - lip, axis=1))), 1e-6)

    def test_bottle_is_upright_and_hangs_below_the_grasp_at_rest(self):
        pts = self.geo.bottle_points(0.0, self.geo.lip_hold)
        self.assertAlmostEqual(float(pts[:, 2].min()), self.geo.grasp[2] - GRASP_ABOVE_BOTTOM_MM, places=6)
        self.assertAlmostEqual(float(pts[:, 2].max()), self.geo.grasp[2] + BOTTLE_HEIGHT_MM - GRASP_ABOVE_BOTTOM_MM,
                               places=6)

    def test_yawed_hold_keeps_the_grasp_point(self):
        geo = PourGeometry(HOLD_XYZ, HOLD_RPY, BEAKER, yaw_deg=30.0)
        p, R = geo.upright(geo.grasp, 1.0)
        np.testing.assert_allclose(p, geo.v_p, atol=1e-9)
        np.testing.assert_allclose(R, geo.v_R, atol=1e-9)
        # turning about the vertical through the grasp keeps the grasp point where it is
        pad = np.asarray(geo.grasp) - geo.hold_p
        np.testing.assert_allclose(geo.v_p + geo.v_R @ (geo.hold_R.T @ pad), geo.grasp, atol=1e-9)


# the motion used until 12-03 (side hover, lip slides onto its pour point while tipping)
FAST = PourConfig(lip_heights_mm=(30.0,), pretilt_candidates_deg=(60.0,), yaw_candidates_deg=(0.0,), style="side")
# the default since 12-03: as the beaker pour (high pretilt, down, pivot to 60, lip down while tipping),
# with the measured bottle-in-hand offsets the live runs use (run_pour.MEASURED_GRASP_OFFSET_MM)
BEAKER_STYLE = PourConfig(lip_heights_mm=(40.0,), yaw_candidates_deg=(0.0,), grasp_along_tool_mm=16.4,
                          grasp_up_mm=25.3, grasp_along_pour_mm=19.5)
# 2026-12-03 22:47 run (handoff/run-20261203_224747-70d51abd39): executed hold after the handoff and the
# scene the run located. (The 11-21 scene above has the target 692 mm out: the lip can't reach above it.)
TODAY_HOLD = ([-48.2732, -465.6847, 249.5885], [0.0, 90.0, -95.8876],
              [-77.9508, -33.4738, -79.4621, -67.173, -72.0872, -89.9324])
TODAY_BEAKER = Vessel("left_beaker", 43.02, -589.69, 26.90, 159.73, 248.03)
TODAY_OBSTACLES = [Vessel("right_beaker", 69.66, -270.16, 28.64, 159.73, 240.73),
                   Vessel("right_beaker_balance", 69.66, -270.16, 110.00, 60.18, 159.73),
                   Vessel("centre_beaker", -290.17, -377.74, 42.37, 60.18, 93.01),
                   Vessel("centre_rod", -290.17, -377.74, 8.00, 93.01, 213.01),
                   Vessel("rack", -328.50, -253.90, 90.00, 60.18, 170.18)]


class PlanTest(unittest.TestCase):
    def test_wrist_up_branch_admits_a_pour(self):
        plan = plan_pour(HOLD_XYZ, HOLD_RPY, ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_UP), BEAKER, OBSTACLES,
                         ik_numeric, fk=fk_pose, cfg=FAST)
        self.assertEqual(plan.steps[0]["phase"], "hold")
        self.assertEqual(plan.steps[-1]["theta_deg"], FAST.theta_max_deg)
        lips = [s["lip"] for s in plan.steps[plan.pour_start_index:]]
        self.assertLess(max(math.dist(a, plan.lip_xyz) for a in lips), 1e-3)
        self.assertGreaterEqual(min(plan.min_clearance.values()), 0.0)
        for a, b in zip(plan.steps, plan.steps[1:]):
            self.assertLessEqual(max(abs(math.remainder(x - y, 360.0)) for x, y in zip(a["joints"], b["joints"])), 15.0)

    def test_wrist_down_branch_sweeps_the_forearm_over_the_balances(self):
        # The branch the 17:30 handoff ended in: J4 hangs 120 mm below the flange.
        with self.assertRaises(PourInfeasible) as ctx:
            plan_pour(HOLD_XYZ, HOLD_RPY, ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_DOWN), BEAKER, OBSTACLES,
                      ik_numeric, fk=fk_pose, cfg=FAST)
        self.assertTrue(any("forearm" in k or "wrist" in k or "elbow" in k for k in ctx.exception.rejected))

    def test_beaker_too_close_to_reach_round_is_rejected_not_hit(self):
        # Beaker right next to the hold: the bottle cannot get beside it, so the planner must refuse.
        near = Vessel("left_beaker", -100.0, -700.0, 23.7, BEAKER.bottom_z, BEAKER.top_z + 120.0)
        with self.assertRaises(PourInfeasible):
            plan_pour(HOLD_XYZ, HOLD_RPY, ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_UP), near, OBSTACLES,
                      ik_numeric, fk=fk_pose, cfg=FAST)


class BeakerStylePlanTest(unittest.TestCase):
    """Kunyu 12-03: the bottle pours the way the beaker does (run_beaker_lift.Planner.plan_pour)."""

    @classmethod
    def setUpClass(cls):
        cls.plan = plan_pour(*TODAY_HOLD, TODAY_BEAKER, TODAY_OBSTACLES, ik_numeric, fk=fk_pose, cfg=BEAKER_STYLE)
        cls.side = plan_pour(*TODAY_HOLD, TODAY_BEAKER, TODAY_OBSTACLES, ik_numeric, fk=fk_pose,
                             cfg=PourConfig(lip_heights_mm=(40.0,), pretilt_candidates_deg=(60.0,), yaw_candidates_deg=(0.0,),
                                            grasp_along_tool_mm=16.4, grasp_up_mm=25.3, grasp_along_pour_mm=19.5,
                                            style="side"))

    def by_phase(self, name):
        return [s for s in self.plan.steps if s["phase"] == name]

    def test_phase_order_mirrors_the_beaker_pour(self):
        order = []
        for s in self.plan.steps:
            if not order or order[-1] != s["phase"]:
                order.append(s["phase"])
        self.assertEqual(self.plan.style, "beaker")
        self.assertIn(order, (["hold", "lift", "transit", "pretilt", "down", "flow", "pour"],
                              ["hold", "lift", "transit", "pretilt", "flow", "pour"]))
        self.assertGreaterEqual(min(self.plan.min_clearance.values()), 0.0)
        for a, b in zip(self.plan.steps, self.plan.steps[1:]):
            self.assertLessEqual(max(abs(math.remainder(x - y, 360.0)) for x, y in zip(a["joints"], b["joints"])), 15.0)

    def test_pretilt_happens_high_above_the_pour_point_and_nothing_flows_before_60(self):
        plan = self.plan
        hi = np.asarray(plan.lip_xyz) + [0.0, 0.0, plan.pivot_above_mm]
        pre = self.by_phase("pretilt")
        self.assertAlmostEqual(pre[-1]["theta_deg"], plan.theta_pre_deg)
        self.assertLessEqual(plan.theta_pre_deg, 50.0)
        self.assertLess(max(math.dist(s["lip"], pre[0]["lip"]) for s in pre), 1e-3)     # about the lip
        self.assertGreaterEqual(pre[0]["lip"][2], hi[2] - 1e-6)                         # at or above lip_hi
        self.assertLess(math.dist(pre[0]["lip"][:2], hi[:2]), 1e-3)                    # straight above it
        flow = self.by_phase("flow")
        self.assertLess(max(math.dist(s["lip"], hi) for s in flow), 1e-3)
        self.assertAlmostEqual(flow[-1]["theta_deg"], BEAKER_STYLE.flow_from_deg)

    def test_lip_comes_down_onto_the_pour_point_and_stays_for_the_fast_end(self):
        plan = self.plan
        pour = self.by_phase("pour")
        z = [s["lip"][2] for s in pour]
        self.assertTrue(all(b <= a + 1e-6 for a, b in zip(z, z[1:])))                # only goes down
        fixed_from = plan.theta_max_deg - BEAKER_STYLE.lip_fixed_last_deg
        fast = [s for s in pour if s["theta_deg"] >= fixed_from - 1e-6]
        self.assertTrue(fast)
        self.assertLess(max(math.dist(s["lip"], plan.lip_xyz) for s in fast), 1e-3)
        self.assertAlmostEqual(pour[-1]["theta_deg"], plan.theta_max_deg)
        self.assertEqual(plan.steps[plan.pour_start_index]["phase"], "pour")

    def test_same_pour_point_and_the_bottle_keeps_further_from_the_target_than_the_side_slide(self):
        """Same lip target as the 22:47 side-style plan; that one's pretilt slide passed 3.2 mm (over the
        8 mm limit) from the target beaker, the beaker style keeps tens of mm."""
        self.assertEqual(self.plan.lip_xyz, self.side.lip_xyz)
        self.assertLess(self.side.min_clearance["bottle_target"], 10.0)
        self.assertGreater(self.plan.min_clearance["bottle_target"], 20.0)

    def test_rehearsal_pretilt_stops_before_liquid_flows(self):
        from chem_demo.run_pour import phases, way_back
        names = [n for n, _ in phases(self.plan, "pretilt")]
        self.assertEqual(names[-1], "flow")
        self.assertNotIn("pour", names)
        back = way_back(phases(self.plan, None), self.plan.steps[0])
        self.assertEqual(back[-1]["joints"], self.plan.steps[0]["joints"])


class TiltRaiseTest(unittest.TestCase):
    """12-03: the real lip sat ~55 mm higher than modelled at the pour pose; Kunyu: pour by that estimate."""

    def test_flange_goes_lower_by_the_raise_and_the_half_offset_case_is_checked(self):
        from dataclasses import replace
        from unittest.mock import patch

        from chem_demo import pour_plan as pp

        plain = plan_pour(*TODAY_HOLD, TODAY_BEAKER, TODAY_OBSTACLES, ik_numeric, fk=fk_pose, cfg=BEAKER_STYLE)
        raised_cfg = replace(BEAKER_STYLE, tilt_raise_mm=55.0, lip_heights_mm=(plain.lip_above_rim_mm,),
                             high_pretilt_candidates_deg=(plain.theta_pre_deg,),
                             pivot_above_candidates_mm=(plain.pivot_above_mm,))
        seen = []
        real = pp.PourGeometry.bottle_points

        def spy(self, theta, lip, shift=0.0, raise_frac=1.0):
            seen.append(raise_frac)
            return real(self, theta, lip, shift, raise_frac)

        with patch.object(pp.PourGeometry, "bottle_points", spy):
            raised = plan_pour(*TODAY_HOLD, TODAY_BEAKER, TODAY_OBSTACLES, ik_numeric, fk=fk_pose, cfg=raised_cfg)
        self.assertEqual(set(seen), {0.5, 1.0})
        self.assertEqual(raised.lip_xyz, plain.lip_xyz)              # the REAL lip still goes to the target
        end_plain, end_raised = plain.steps[-1], raised.steps[-1]
        self.assertAlmostEqual(end_raised["theta_deg"], end_plain["theta_deg"])
        np.testing.assert_allclose(np.subtract(end_raised["xyz"], end_plain["xyz"]), [0.0, 0.0, -55.0], atol=1e-3)
        # upright (transit) samples are unchanged: the raise grows with the tilt only
        np.testing.assert_allclose([s["xyz"] for s in raised.steps if s["phase"] == "transit"],
                                   [s["xyz"] for s in plain.steps if s["phase"] == "transit"], atol=1e-6)
        self.assertGreaterEqual(min(raised.min_clearance.values()), 0.0)


if __name__ == "__main__":
    unittest.main()


class RunPourHelpersTest(unittest.TestCase):
    """chem_demo.run_pour pure helpers (no hardware, no cv2)."""

    VESSELS = {  # shape of the vision worker's locate reply (cw heights, right base XY)
        "left_beaker": {"x": 15.0, "y": -691.7, "radius": 23.7, "base_z": 339.73, "rim_z": 420.73,
                        "support": "left_pan", "role": "beaker"},
        "right_beaker": {"x": 30.1, "y": -325.9, "radius": 25.2, "base_z": 339.73, "rim_z": 419.97,
                         "support": "right_pan", "role": "beaker"},
        "centre_beaker": {"x": -155.7, "y": -520.0, "radius": 37.8, "base_z": 240.18, "rim_z": 329.39,
                          "support": "table", "role": "beaker"},
        "bottle": {"x": -240.6, "y": -733.4, "radius": 33.5, "base_z": 240.18, "rim_z": 337.9,
                   "support": "table", "role": "bottle"},
    }

    def test_scene_converts_cw_heights_and_adds_hidden_obstacles(self):
        from chem_demo.run_pour import scene_from_locate
        beaker, obstacles = scene_from_locate(self.VESSELS, rack_xy=(-338.6, -310.7), fingertip_mm=180.0)
        self.assertAlmostEqual(beaker.top_z, 420.73 - 180.0)
        self.assertAlmostEqual(beaker.bottom_z, 339.73 - 180.0)
        names = {o.name for o in obstacles}
        self.assertEqual(names, {"right_beaker", "right_beaker_balance", "centre_beaker", "centre_rod", "rack"})
        rod = next(o for o in obstacles if o.name == "centre_rod")
        self.assertGreater(rod.top_z, next(o for o in obstacles if o.name == "centre_beaker").top_z)

    def test_scene_refuses_without_the_target(self):
        from chem_demo.run_pour import scene_from_locate
        with self.assertRaises(RuntimeError):
            scene_from_locate({k: v for k, v in self.VESSELS.items() if k != "left_beaker"})

    def test_hold_check_refuses_the_wrist_down_branch_and_an_empty_jaw(self):
        from chem_demo.run_pour import check_hold
        up = {"pose": [*HOLD_XYZ, *HOLD_RPY], "joints": ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_UP)}
        down = {"pose": [*HOLD_XYZ, *HOLD_RPY], "joints": ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_DOWN)}
        self.assertEqual(check_hold(up, 180, (150, 210)), [])
        self.assertEqual(len(check_hold(down, 180, (150, 210))), 1)
        self.assertEqual(len(check_hold(up, 254, (150, 210))), 1)

    def test_phases_stop_where_asked_and_the_way_back_ends_at_the_hold(self):
        from chem_demo.run_pour import phases, way_back
        plan = plan_pour(HOLD_XYZ, HOLD_RPY, ik_numeric(HOLD_XYZ, HOLD_RPY, WRIST_UP), BEAKER, OBSTACLES,
                         ik_numeric, fk=fk_pose, cfg=FAST)
        self.assertEqual([n for n, _ in phases(plan, "side")], ["lift", "transit"])
        self.assertEqual([n for n, _ in phases(plan, "pretilt")], ["lift", "transit", "pretilt"])
        full = phases(plan, None)
        self.assertEqual([n for n, _ in full], ["lift", "transit", "pretilt", "pour"])
        self.assertEqual(sum(len(s) for _, s in full), len(plan.steps) - 1)
        back = way_back(phases(plan, "pretilt"), plan.steps[0])
        self.assertEqual(back[-1]["joints"], plan.steps[0]["joints"])
        self.assertEqual(back[0]["phase"], "pretilt")
        for a, b in zip(back, back[1:]):
            self.assertLessEqual(max(abs(x - y) for x, y in zip(a["joints"], b["joints"])), 15.0)
