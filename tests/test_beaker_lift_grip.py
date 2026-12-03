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
