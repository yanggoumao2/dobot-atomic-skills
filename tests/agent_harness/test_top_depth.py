"""Top-camera depth rescale to the table plane (the top D405 reads 1-3 % short at ~1 m)."""
import unittest

import numpy as np

from agent_harness.backends import FakeBackend
from agent_harness.calib import Calibration
from agent_harness.depth_check import fit_scale, world_z


class TopDepthScale(unittest.TestCase):
    def setUp(self):
        self.calib = Calibration.synthetic()
        self.true = FakeBackend(self.calib).top_depth().astype(np.float64)      # empty table plane, exact

    def test_short_depth_is_rescaled_to_the_table(self):
        measured = self.true * 0.97
        # an object standing 100 mm proud of the table must not drag the fit
        measured[300:420, 600:700] *= 0.88
        fit = fit_scale(self.calib, measured, model="scale")
        self.assertAlmostEqual(fit["coef"][0], 1 / 0.97, places=3)
        self.assertAlmostEqual(fit["table_z_corrected_median"], 60.18, delta=0.5)
        self.assertGreater(fit["table_z_raw_median"], 70)                  # what the uncorrected depth would have said
        z = world_z(self.calib, measured * fit["coef"][0])
        self.assertGreater(np.median(z[300:420, 600:700]), 80)              # the raised patch still reads as above the table

    def test_exact_depth_is_left_alone(self):
        fit = fit_scale(self.calib, self.true.copy(), model="scale")
        self.assertAlmostEqual(fit["coef"][0], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
