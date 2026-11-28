"""Manager profiles (source #1): lineup metrics."""

import unittest

import pandas as pd

from src.profiles import best_points, week_metrics


class TestProfiles(unittest.TestCase):
    def test_best_points_full_lineup(self):
        r = pd.DataFrame(dict(pos=["QB", "QB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "K", "DST"],
                              pts=[20, 30, 10, 12, 8, 9, 7, 6, 11, 5, 4, 3]))
        # hand check: QB 30; RB 12+10; WR 11+9+7; TE 5; FLEX best left of RB 8 / WR 6 / TE none -> 8; K 4; DST 3
        self.assertEqual(best_points(r, "pts"), 30 + 22 + 27 + 5 + 8 + 4 + 3)

    def test_week_metrics(self):
        r = pd.DataFrame(dict(pos=["QB", "QB", "RB", "RB", "WR", "WR", "WR", "TE", "K", "DST"],
                              pts=[20, 30, 10, 12, 9, 7, 6, 5, 4, 0], proj=[25, 18, 11, 10, 9, 8, 7, 6, 5, 6],
                              started=[True, False, True, True, True, True, True, True, True, True]))
        m = week_metrics(r)
        # hand check: actual starters = 20+10+12+9+7+6+5+4+0 = 73 (no FLEX filled); best = 30+22+22+5+0(flex none)+4+0 = 83
        self.assertEqual(m["bench_loss"], 10)
        # ESPN order: QB 25 (scored 20), same others -> 73; actual - espn = 0
        self.assertEqual(m["espn_gap"], 0)
        self.assertEqual(m["zero_starts"], 1)  # the D/ST scored 0


if __name__ == "__main__":
    unittest.main()
