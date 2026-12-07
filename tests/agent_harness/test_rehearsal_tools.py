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
