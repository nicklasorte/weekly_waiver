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


class TestApplyLive(unittest.TestCase):
    def test_only_questionable_rows_change(self):
        import numpy as np
        from src.q_calib import apply_questionable, fit_live
        rng = np.random.default_rng(0)
        n = 400
        rows = pd.DataFrame(dict(report_status="Questionable", p_model=rng.uniform(0.5, 0.99, n),
                                 team=rng.choice(["AAA", "BBB"], n), pr_Did=0, pr_Limited=1, pr_Full=0))
        rows["played"] = (rng.uniform(0, 1, n) < rows["p_model"] - 0.1).astype(int)  # model runs about 0.1 too high
        live = fit_live(rows)
        f = pd.DataFrame(dict(report_status=["Questionable", None, "Out"], p_play=[0.9, 0.9, 0.0], team="AAA",
                              pr_Did=0, pr_Limited=1, pr_Full=0))
        g = apply_questionable(f, live)
        # hand check: the Questionable row should move down toward the ~0.8 observed rate; others unchanged
        self.assertLess(g["p_play"].iloc[0], 0.9)
        self.assertEqual(g["p_play"].iloc[1], 0.9)
        self.assertEqual(g["p_play"].iloc[2], 0.0)


if __name__ == "__main__":
    unittest.main()
