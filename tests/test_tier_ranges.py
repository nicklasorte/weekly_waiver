"""Improvement #2: tier-aware ranges."""

import unittest

import pandas as pd

from src.points_lab import projection_tier


class TestTier(unittest.TestCase):
    def test_tiers_by_weekly_rank(self):
        d = pd.DataFrame(dict(season=2030, week=1, position=["TE"] * 14, pred=list(range(14, 0, -1))))
        t = projection_tier(d, d["pred"])
        # TE starters: 12 a week; top half = ranks 1-6
        self.assertEqual(t.iloc[0], "top")
        self.assertEqual(t.iloc[6], "starter")
        self.assertEqual(t.iloc[11], "starter")
        self.assertEqual(t.iloc[12], "fringe")


if __name__ == "__main__":
    unittest.main()
