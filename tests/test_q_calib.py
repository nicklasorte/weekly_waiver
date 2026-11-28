"""Improvement #1: Questionable calibration helpers."""

import unittest

import pandas as pd

from src.q_calib import calibration_bins, shrunk_team_rate


class TestQCalib(unittest.TestCase):
    def test_shrunk_team_rate(self):
        r = shrunk_team_rate(pd.Series([1, 1, 0, 1]), prior=0.5, k=4)
        self.assertAlmostEqual(r, (3 + 0.5 * 4) / (4 + 4))

    def test_calibration_bins(self):
        p = pd.Series([0.05, 0.05, 0.95, 0.95])
        y = pd.Series([0, 0, 1, 0])
        b = calibration_bins(p, y, min_n=1).set_index("bin")
        self.assertAlmostEqual(b.loc[0.0, "gap"], 0.05)
        self.assertAlmostEqual(b.loc[0.9, "gap"], 0.45)


if __name__ == "__main__":
    unittest.main()
