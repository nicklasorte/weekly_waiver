"""Tests for X1-X4 helpers (src/xfp.py), committed before the code."""

from __future__ import annotations

import unittest

import pandas as pd

from src.xfp import aggregate_xfp, flips, hvt_shares, marginal_value, scrape_to_week


class AggregateTest(unittest.TestCase):
    def test_te_bonus_and_rushing(self) -> None:
        plays = pd.DataFrame({
            "season": [2030] * 3, "week": [1] * 3, "player_id": ["w", "t", "r"], "kind": ["rec", "rec", "rush"],
            "p_catch": [0.5, 0.5, 0.0], "e_yds": [10.0, 10.0, 5.0], "p_td": [0.1, 0.1, 0.2], "td": [0, 1, 0],
        })
        pos = {"w": "WR", "t": "TE", "r": "RB"}
        out = aggregate_xfp(plays, pos).set_index("player_id")
        self.assertAlmostEqual(out.loc["w", "xfp"], 0.25 + 1.0 + 0.6)
        self.assertAlmostEqual(out.loc["t", "xfp"], 0.5 + 1.0 + 0.6)
        self.assertAlmostEqual(out.loc["r", "xfp"], 0.5 + 1.2)
        self.assertAlmostEqual(out.loc["t", "tdoe"], 0.9)


class HvtTest(unittest.TestCase):
    def test_inside_ten_share(self) -> None:
        plays = pd.DataFrame({"season": [2030] * 4, "week": [1] * 4, "posteam": ["A"] * 4,
                              "player_id": ["x", "x", "y", "y"], "yardline_100": [5, 40, 8, 9]})
        s = hvt_shares(plays).set_index("player_id")["hvt_share"]
        self.assertAlmostEqual(s["x"], 1 / 3)
        self.assertAlmostEqual(s["y"], 2 / 3)


class WeekMapTest(unittest.TestCase):
    def test_friday_scrape_maps_to_following_sunday_week(self) -> None:
        games = pd.DataFrame({"season": [2030, 2030], "game_type": ["REG", "REG"], "week": [1, 2],
                              "gameday": ["2030-09-08", "2030-09-15"]})
        self.assertEqual(scrape_to_week(pd.Timestamp("2030-09-12"), games), (2030, 2))
        self.assertEqual(scrape_to_week(pd.Timestamp("2030-09-05"), games), (2030, 1))


class BlockingTest(unittest.TestCase):
    def test_marginal_value_vs_bench(self) -> None:
        week = pd.DataFrame({"espn_player_id": [1, 2, 3], "pos": ["WR", "WR", "RB"],
                             "lineup_slot_id": [4, 20, 20], "pts": [15.0, 6.0, 9.0]})
        self.assertAlmostEqual(marginal_value(week, 1), 9.0)  # beats benched WR (6), not the RB

    def test_flip_rule(self) -> None:
        self.assertTrue(flips(margin=8.0, winner_marginal=9.0))
        self.assertFalse(flips(margin=8.0, winner_marginal=8.0))


if __name__ == "__main__":
    unittest.main()


class TestGoalLine(unittest.TestCase):
    def test_gl_shares(self):
        from src.xfp import gl_shares
        p = pd.DataFrame(dict(season=2030, week=1, posteam="AAA", player_id=["a", "a", "b", "b"],
                              yardline_100=[3, 5, 2, 8]))
        g = gl_shares(p).set_index("player_id")["gl_share"]
        self.assertAlmostEqual(g["a"], 2 / 3)
        self.assertAlmostEqual(g["b"], 1 / 3)


class TestHvtDefinition(unittest.TestCase):
    def test_every_target_counts_carries_only_inside_10(self):
        p = pd.DataFrame(dict(season=2030, week=1, posteam="AAA", player_id=["a", "a", "b"],
                              kind=["rec", "rush", "rush"], yardline_100=[40, 30, 5]))
        h = hvt_shares(p).set_index("player_id")
        # a: target at the 40 counts, carry at the 30 doesn't -> 1; b: carry at the 5 -> 1
        self.assertEqual(int(h.loc["a", "hvt"]), 1)
        self.assertEqual(int(h.loc["b", "hvt"]), 1)
