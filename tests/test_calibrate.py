import unittest

import numpy as np

from src.calibrate import (MAX_BAND_COVERAGE, THRESHOLD, ai_attribution, choose_band, choose_unknown, ece,
                           fit_temperature, nll_binary, sigmoid, softmax)


class TestCalibrate(unittest.TestCase):
    def test_fit_temperature_binary(self):
        rng = np.random.default_rng(0)
        true_t = 2.0
        s = rng.normal(0, 2.0, 20000)                 # true logits
        y = (rng.random(s.size) < sigmoid(s)).astype(float)
        z = s * true_t                                  # an overconfident model: logits too large by true_t
        t = fit_temperature(lambda t: nll_binary(sigmoid(z / t), y))
        self.assertLess(abs(t - true_t) / true_t, 0.1, t)

    def test_fit_temperature_already_calibrated(self):
        rng = np.random.default_rng(1)
        s = rng.normal(0, 2.0, 20000)
        y = (rng.random(s.size) < sigmoid(s)).astype(float)
        t = fit_temperature(lambda t: nll_binary(sigmoid(s / t), y))
        self.assertLess(abs(t - 1.0), 0.1, t)

    def test_ece_perfectly_calibrated(self):
        rng = np.random.default_rng(2)
        conf = rng.uniform(0.5, 1.0, 200000)
        correct = rng.random(conf.size) < conf
        self.assertLess(ece(conf, correct), 0.01)

    def test_ece_detects_overconfidence(self):
        conf = np.full(10000, 0.99)
        correct = np.arange(10000) % 2 == 0           # really 50% right
        self.assertGreater(ece(conf, correct), 0.4)

    def test_choose_band(self):
        rng = np.random.default_rng(3)
        p = rng.uniform(0, 1, 20000)
        y = (rng.random(p.size) < p).astype(float)      # calibrated, so accuracy near 0.5 is ~50-60%
        (lo, hi), st = choose_band(p, y)
        self.assertLess(lo, THRESHOLD)
        self.assertGreater(hi, THRESHOLD)
        self.assertAlmostEqual(THRESHOLD - lo, hi - THRESHOLD, places=3)
        self.assertLessEqual(st["coverage"], MAX_BAND_COVERAGE)
        inside = ((p >= lo) & (p <= hi)).mean()
        self.assertLessEqual(inside, MAX_BAND_COVERAGE + 0.005)

    def test_choose_band_perfect_model_gives_empty_band(self):
        p = np.r_[np.full(500, 0.02), np.full(500, 0.98)]
        y = np.r_[np.zeros(500), np.ones(500)]
        (lo, hi), st = choose_band(p, y)
        self.assertEqual((lo, hi), (THRESHOLD, THRESHOLD))

    def test_ai_attribution_ignores_real_class(self):
        logits = np.array([[9.0, 1.0, 5.0, 0, 0, 0, 0, 0]])  # "real" is by far the largest
        pred, top = ai_attribution(logits, 1.0)
        self.assertEqual(int(pred[0]), 2)
        self.assertTrue(0 < top[0] <= 1)

    def test_choose_unknown_keeps_95_percent_of_correct(self):
        rng = np.random.default_rng(4)
        n, k = 6000, 8
        gen = rng.integers(1, k, n)
        logits = rng.normal(0, 1.5, (n, k))
        margin = rng.uniform(0, 5, n)                   # the true class gets a random boost
        logits[np.arange(n), gen] += margin
        y_bin = np.ones(n)
        u, st = choose_unknown(logits, y_bin, gen, 1.0)
        pred, top = ai_attribution(logits, 1.0)
        right = pred == gen
        self.assertTrue(0 < u < 1)
        self.assertAlmostEqual(float((top[right] >= u).mean()), 0.95, delta=0.01)
        self.assertAlmostEqual(st["correct_kept"], 0.95, delta=0.01)
        self.assertEqual(st["n_attributed"], n)

    def test_choose_unknown_ignores_unlabelled(self):
        logits = np.zeros((4, 8))
        u, st = choose_unknown(logits, np.ones(4), np.full(4, -100), 1.0)
        self.assertEqual((u, st), (0.0, {}))

    def test_softmax_rows_sum_to_one(self):
        s = softmax(np.random.default_rng(5).normal(size=(5, 8)) * 50)
        np.testing.assert_allclose(s.sum(1), 1.0)


if __name__ == "__main__":
    unittest.main()
