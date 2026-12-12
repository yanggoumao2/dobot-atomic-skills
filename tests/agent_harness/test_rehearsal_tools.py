"""Tools added after the 2026-12-07 stirring rehearsal: dry runs from assumed joints, replaceable static furniture,
and a smaller table clearance for a held object (a rod standing in its tube)."""
import unittest

import numpy as np

import ah_fixtures as fx
from agent_harness.limits import Limits
from agent_harness.perception_client import StubPerception
from agent_harness.scene import Scene
from agent_harness.server import HarnessService

DOWN = [180.0, 0.0, 90.0]


def cap(z_low, x=-327.0, y=-260.0, r=4.0, name="payload"):
    return (np.array([x, y, z_low + r]), np.array([x, y, z_low + 150.0]), r, name)


class PayloadTableClearance(unittest.TestCase):
    def test_held_object_may_come_closer_to_the_table_than_the_arm(self):
        scene = Scene(Limits())
        far = dict(x=-100.0, y=-450.0)                             # away from the rack
        self.assertIsNone(scene.check([cap(60.18 + 5, **far)]))                       # payload 5 mm above: fine
        self.assertEqual(scene.check([cap(60.18 + 1, **far)]).obstacle, "table")    # 1 mm: refused
        self.assertEqual(scene.check([cap(60.18 + 5, name="fingers", **far)]).obstacle, "table")   # the gripper still needs 15


class StaticOverride(unittest.TestCase):
    def test_rack_can_be_replaced_and_restored(self):
        scene = Scene(Limits())
        rod_in_rack = cap(80.0)                                    # a rod standing in a tube of the rack
        self.assertEqual(scene.check([rod_in_rack]).obstacle, "rack")
        scene.set_dynamic([{"name": "rack", "x": -327, "y": -260, "radius": 90, "z_bottom": -1000, "z_top": 230.18,
                            "allow_links": ["payload"]}])
        self.assertIsNone(scene.check([rod_in_rack]))              # pulling it out is allowed for the payload only ...
        self.assertEqual(scene.check([cap(80.0, name="fingers")]).obstacle, "rack")   # ... not for the fingers
        self.assertEqual(scene.describe()["replaced_static"], ["rack"])
        scene.set_dynamic([])
        self.assertEqual(scene.check([rod_in_rack]).obstacle, "rack")   # defaults back


class MeasuredObstacleClearance(unittest.TestCase):
    """2026-12-08 rehearsal: the default rack (solid to 170 above the table) blocks the grasp that worked live on 12-04
    (fingertips ~15 mm above the 117 mm tube mouths). A measured rack may carry its own, smaller clearance."""

    RACK = {"name": "rack", "x": -327, "y": -260, "radius": 90, "z_bottom": -1000, "z_top": 60.18 + 117}

    def test_measured_rack_with_its_own_clearance(self):
        scene = Scene(Limits())
        fingers = cap(60.18 + 117 + 8, name="fingers")             # capsule bottom 8 mm above the tube mouths
        scene.set_dynamic([self.RACK])
        self.assertEqual(scene.check([fingers]).obstacle, "rack")   # default clearance 12: refused
        scene.set_dynamic([self.RACK | {"clearance_mm": 5}])
        self.assertIsNone(scene.check([fingers]))                   # measured, 5 mm: allowed
        self.assertEqual(scene.check([cap(60.18 + 117 + 3, name="fingers")]).obstacle, "rack")   # 3 mm still refused
        self.assertEqual(scene.describe()["obstacles"][-1]["clearance_mm"], 5.0)

    def test_clearance_floor(self):
        scene = Scene(Limits())
        with self.assertRaises(ValueError):
            scene.set_dynamic([self.RACK | {"clearance_mm": 2}])
        with self.assertRaises(ValueError):
            scene.set_dynamic([self.RACK | {"clearance_mm": float("nan")}])
        self.assertEqual(scene.describe()["replaced_static"], [])  # a refused call changes nothing

    def test_defaults_keep_the_scene_clearance(self):
        scene = Scene(Limits())
        self.assertEqual(scene.check([cap(60.18 + 170 + 8, name="fingers")]).obstacle, "rack")


class PayloadInContainer(unittest.TestCase):
    def test_payload_resting_in_an_allowed_container_skips_the_table_check_there_only(self):
        scene = Scene(Limits())
        rod_on_tube_floor = cap(60.18 - 1)                          # capsule bottom 1 mm into the table plane, inside the rack
        scene.set_dynamic([{"name": "rack", "x": -327, "y": -260, "radius": 90, "z_bottom": -1000, "z_top": 177.18,
                            "allow_links": ["payload"]}])
        self.assertIsNone(scene.check([rod_on_tube_floor]))
        outside = cap(60.18 - 1, x=-100.0, y=-450.0)                 # same rod away from the rack: table refuses
        self.assertEqual(scene.check([outside]).obstacle, "table")
        self.assertEqual(scene.check([cap(60.18 + 5, name="fingers")]).obstacle, "table")   # fingers: never exempt
        scene.set_dynamic([])                                       # default rack does not allow the payload
        self.assertEqual(scene.check([rod_on_tube_floor]).obstacle, "table")


class DryRunFromAssumedStart(unittest.TestCase):
    def setUp(self):
        calib, backend, scene, limits, v, run_root = fx.make_stack()
        self.backend = backend
        self.service = HarnessService(backend, calib, limits, run_root, StubPerception(), log=lambda *_: None)

    def test_second_stage_is_checked_from_the_first_stage_end(self):
        first = self.service.handle("validate", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN]]})
        self.assertTrue(first["ok"], first)
        here = list(self.backend.read_state("right")["joints"])
        second = self.service.handle("validate", {"arm": "right", "waypoints": [[[-100, -450, 360], DOWN]],
                                                  "start_joints": first["end_joints"]})
        self.assertTrue(second["ok"], second)
        self.assertAlmostEqual(second["path_length_mm"], 40.0, delta=1.0)       # measured from the assumed start, not from here
        self.assertEqual(list(self.backend.read_state("right")["joints"]), here)  # nothing moved

    def test_illegal_assumed_start_is_refused(self):
        out = self.service.handle("validate", {"arm": "right", "waypoints": [[[-100, -450, 400], DOWN]],
                                               "start_joints": [0, 0, 0, 0, 0, 0]})   # J5 = 0: wrist singularity at the start
        self.assertFalse(out["ok"])
        self.assertTrue(out.get("refused"))


if __name__ == "__main__":
    unittest.main()
