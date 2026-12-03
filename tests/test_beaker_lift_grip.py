"""Grip acceptance for the left-arm beaker pour (12-01 18:30: jaws reached the target without squeezing)."""
import unittest

from chem_demo.run_beaker_lift import GRIP_BLOCKED_MIN, MM_PER_CODE, SQUEEZE_MM, NotHeld, close_on_beaker


class FakeMover:
    def __init__(self, final):
        self.final, self.calls = final, []

    def grip(self, code, speed, label):
        self.calls.append(code)
        return {"start": 255, "target": code, "final": self.final(code) if callable(self.final) else self.final}


class CloseOnBeakerTest(unittest.TestCase):
    def test_target_from_known_diameter(self):
        m = FakeMover(lambda t: t + 8)
        close_on_beaker(m, 55.0, {})
        self.assertEqual(m.calls, [round((55.0 - SQUEEZE_MM) / MM_PER_CODE)])

    def test_stopped_by_glass_is_held(self):
        record = {}
        mm = close_on_beaker(FakeMover(lambda t: t + 8), 55.0, record)   # 16:21 griptest: 139 -> 147
        self.assertAlmostEqual(mm, (round(50 / MM_PER_CODE) + 8) * MM_PER_CODE)
        self.assertEqual(record["grip"]["short_of_target"], 8)

    def test_reaching_the_target_is_not_held(self):
        # 18:30: target 152, final 152 -> barely touching, the beaker hung tilted
        for extra in range(GRIP_BLOCKED_MIN):
            with self.assertRaises(NotHeld):
                close_on_beaker(FakeMover(lambda t, e=extra: t + e), 55.0, {})

    def test_closed_on_nothing(self):
        with self.assertRaises(NotHeld):
            close_on_beaker(FakeMover(20), 55.0, {})
        with self.assertRaises(NotHeld):
            close_on_beaker(FakeMover(None), 55.0, {})


class TaughtGraspHeightTest(unittest.TestCase):
    def test_pinned_rim_reproduces_the_taught_grasp(self):
        import math
        from chem_demo.run_beaker_lift import (FINGERTIP_FROM_FLANGE_MM, GRIP_BELOW_RIM, PAD_BACK, TAUGHT_GRASP_Z,
                                               TAUGHT_PITCH, rim_for_taught_grasp)
        for jaw in (0.0, 30.0, 50.0):
            rim = rim_for_taught_grasp(jaw)
            # plan_pour: grasp z = rim - GRIP_BELOW_RIM - FINGERTIP - jaw - PAD_BACK * a_z, a_z = -sin(pitch)
            z = rim - GRIP_BELOW_RIM - FINGERTIP_FROM_FLANGE_MM - jaw + PAD_BACK * math.sin(math.radians(TAUGHT_PITCH))
            self.assertAlmostEqual(z, TAUGHT_GRASP_Z)
        # 12-01 18:30: measured rim 423.7 with jaw 50 gave the executed grasp Z 227.8 (taught 227.5)
        self.assertAlmostEqual(rim_for_taught_grasp(50.0), 423.4, delta=0.2)


if __name__ == "__main__":
    unittest.main()


class ViaCandidatesTest(unittest.TestCase):
    """--resume fallback (Kunyu 12-03): points part way to the photo pose before the photo pose itself."""

    def setUp(self):
        # the left photo pose as the arm reads it (poses.json stores rpy (180, 0, 90) for it)
        self.photo_xyz, self.photo_rpy = [300.0, -160.0, 535.0], [180.0, 0.0, -90.0]

    def arm(self, fail_at=()):
        photo = self.photo_xyz

        class Arm:
            def forward(self, joints):
                return {"xyz": list(photo), "rpy": [180.0, 0.0, -90.0]}

            def plan(self, xyz, rpy, seed):
                if any(abs(xyz[0] - f) < 1e-6 for f in fail_at):
                    raise RuntimeError("no IK")
                return [xyz[0], xyz[1], xyz[2], 0.0, 90.0, 0.0]
        return Arm()

    def test_points_lie_on_the_line_to_the_photo_pose_with_the_same_tool(self):
        from chem_demo.run_beaker_lift import via_candidates
        start = [258.6, -345.6, 485.0]
        state = {"pose": start + list(self.photo_rpy), "joints": [111.0, 18.0, 50.3, 21.6, -90.0, -68.9]}
        got = list(via_candidates(self.arm(), state, [0.0] * 6, (0.35, 0.6)))
        self.assertEqual([f for f, _ in got], [0.35, 0.6])
        for frac, via in got:
            want = [s + (p - s) * frac for s, p in zip(start, self.photo_xyz)]
            for a, b in zip(via["xyz"], want):
                self.assertAlmostEqual(a, b, places=1)
            self.assertEqual(via["rpy"], list(self.photo_rpy))

    def test_a_turned_tool_gets_no_via_and_an_unreachable_point_is_skipped(self):
        from chem_demo.run_beaker_lift import via_candidates
        start = [258.6, -345.6, 485.0]
        turned = {"pose": start + [180.0, 0.0, -45.0], "joints": [0.0] * 6}
        self.assertEqual(list(via_candidates(self.arm(), turned, [0.0] * 6)), [])
        x35 = start[0] + (self.photo_xyz[0] - start[0]) * 0.35
        state = {"pose": start + list(self.photo_rpy), "joints": [0.0] * 6}
        got = list(via_candidates(self.arm(fail_at=(x35,)), state, [0.0] * 6, (0.35, 0.6)))
        self.assertEqual([f for f, _ in got], [0.6])
