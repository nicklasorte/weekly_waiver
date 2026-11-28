"""RotoWire (Sleeper) projections must be rescored in league scoring (review finding, Nov 28, 2026)."""

import unittest

from src.sources import league_from_sleeper


class TestSleeperScoring(unittest.TestCase):
    def test_qb_interceptions_cost_two(self):
        st = dict(pass_yd=250, pass_td=2, pass_int=1, rush_yd=20, rush_td=0, fum_lost=0)
        self.assertAlmostEqual(league_from_sleeper(st, "QB"), 10 + 8 - 2 + 2)

    def test_te_full_ppr_and_wr_half(self):
        st = dict(rec=5, rec_yd=60, rec_td=1)
        self.assertAlmostEqual(league_from_sleeper(st, "TE"), 5 + 6 + 6)
        self.assertAlmostEqual(league_from_sleeper(st, "WR"), 2.5 + 6 + 6)


if __name__ == "__main__":
    unittest.main()
