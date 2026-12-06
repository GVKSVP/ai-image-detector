import unittest

import numpy as np

from src.calibrate import CAUTIOUS_REALS_FLAGGED, SENSITIVE_REALS_FLAGGED, fit_modes
from src.predictor import _valid_modes, mode_reason, pixel_decision, with_mode


def scores(seed=0, n=20000):
    """Calibrated-looking scores: reals mostly low, AI mostly high, with overlap."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(int)
    p = 1 / (1 + np.exp(-(rng.normal(0, 1.5, n) + np.where(y == 1, 2.5, -2.5))))
    return p, y


class TestModes(unittest.TestCase):
    def setUp(self):
        self.p, self.y = scores()
        self.band = [0.3, 0.7]
        self.modes = fit_modes(self.p, self.y, self.band)

    def test_targets_hold_on_the_fitting_data(self):
        v = {m: self.modes[m]["val"] for m in self.modes}
        self.assertLessEqual(v["cautious"]["real_flagged_ai"], CAUTIOUS_REALS_FLAGGED + 0.001)
        self.assertAlmostEqual(v["sensitive"]["real_flagged_ai"], SENSITIVE_REALS_FLAGGED, delta=0.002)

    def test_order_of_the_levels(self):
        v = {m: self.modes[m]["val"] for m in self.modes}
        self.assertLess(v["cautious"]["real_flagged_ai"], v["balanced"]["real_flagged_ai"])
        self.assertLess(v["balanced"]["real_flagged_ai"], v["sensitive"]["real_flagged_ai"])
        self.assertLess(v["cautious"]["ai_caught"], v["balanced"]["ai_caught"])
        self.assertLess(v["balanced"]["ai_caught"], v["sensitive"]["ai_caught"])
        # cautious never says AI below balanced's cut, sensitive never says Real above balanced's
        self.assertGreaterEqual(self.modes["cautious"]["threshold"], self.band[1])
        self.assertLessEqual(self.modes["sensitive"]["uncertain_band"][0], self.band[0])
        self.assertEqual(self.modes["balanced"]["uncertain_band"], self.band)

    def test_never_less_cautious_than_balanced(self):
        # a near-perfect model: the 0.25% cut-off is low, but cautious still needs the balanced band's top
        y = np.r_[np.zeros(1000, int), np.ones(1000, int)]
        p = np.r_[np.full(1000, 0.01), np.full(1000, 0.99)]
        m = fit_modes(p, y, [0.4, 0.6])
        self.assertGreaterEqual(m["cautious"]["threshold"], 0.6)
        self.assertLessEqual(m["sensitive"]["threshold"], 0.6)

    def test_with_mode_applies_the_cut_offs(self):
        calib = {"threshold": 0.5, "uncertain_band": self.band, "modes": self.modes}
        gens = {"real": 0.1, "stable_diffusion": 0.9}
        p = (self.band[1] + self.modes["cautious"]["threshold"]) / 2  # AI at balanced, Uncertain at cautious
        self.assertEqual(pixel_decision(p, gens, calib)["verdict"], "AI-generated")
        c, used = with_mode(calib, "cautious")
        self.assertEqual(used, "cautious")
        self.assertEqual(pixel_decision(p, gens, c)["verdict"], "Uncertain")
        self.assertIn("cautious", mode_reason(used, c))
        low = (self.modes["sensitive"]["threshold"] + self.band[1]) / 2  # Uncertain at balanced, AI at sensitive
        self.assertEqual(pixel_decision(low, gens, calib)["verdict"], "Uncertain")
        c, used = with_mode(calib, "sensitive")
        self.assertEqual(pixel_decision(low, gens, c)["verdict"], "AI-generated")

    def test_falls_back_to_balanced(self):
        calib = {"threshold": 0.5, "uncertain_band": self.band}
        for c in (None, calib):
            out, used = with_mode(c, "cautious")
            self.assertIs(out, c)
            self.assertEqual(used, "balanced")
        self.assertIsNone(mode_reason("balanced", calib))

    def test_valid_modes(self):
        self.assertTrue(_valid_modes(self.modes))
        self.assertFalse(_valid_modes({"cautious": {"threshold": 1.5, "uncertain_band": [0, 1]}}))
        self.assertFalse(_valid_modes({"cautious": {"threshold": 0.9, "uncertain_band": [0.8, 0.2]}}))
        self.assertFalse(_valid_modes({"cautious": {}}))
        self.assertFalse(_valid_modes([1, 2]))


if __name__ == "__main__":
    unittest.main()
