"""Tests for round-3 helpers (src/round3.py), committed before the code."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.round3 import (
    best_lineup,
    conformal_widen,
    next_team_week,
    rb_teammate_vacated,
    two_ahead,
)


class NextTeamWeekTest(unittest.TestCase):
    def test_skips_bye_and_stays_in_season(self) -> None:
        games = pd.DataFrame({"season": [2030] * 3, "game_type": ["REG"] * 3, "week": [1, 3, 4],
                              "home_team": ["AAA", "AAA", "BBB"], "away_team": ["BBB", "CCC", "AAA"]})
        nt = next_team_week(games)
        self.assertEqual(nt[(2030, "AAA", 1)], 3)  # week 2 bye
        self.assertEqual(nt[(2030, "AAA", 3)], 4)
        self.assertNotIn((2030, "AAA", 4), nt)


class ConformalTest(unittest.TestCase):
    def test_widen_by_score_quantile(self) -> None:
        # scores max(q10 - y, y - q90) = [-1, 2, 0, 5]. Split-conformal takes the
        # ceil((n + 1) * level)-th smallest: ceil(5 * 0.75) = 4th -> 5.
        cal = pd.DataFrame({"q10": [0, 0, 0, 0.0], "q90": [10, 10, 10, 10.0], "y": [9, 12, 10, 15.0]})
        self.assertAlmostEqual(conformal_widen(cal, level=0.75), 5.0)
        # with level 0.5: ceil(5 * 0.5) = 3rd smallest -> 2
        self.assertAlmostEqual(conformal_widen(cal, level=0.5), 2.0)


class TwoAheadTest(unittest.TestCase):
    def test_second_next_appearance(self) -> None:
        d = pd.DataFrame({"player_id": ["a"] * 4, "season": [2030] * 4, "week": [1, 2, 4, 5],
                          "pts": [1.0, 2.0, 3.0, 4.0]})
        out = two_ahead(d)
        self.assertEqual(list(out.iloc[:2]), [5.0, 7.0])
        self.assertTrue(np.isnan(out.iloc[2]))


class BestLineupTest(unittest.TestCase):
    def test_slots_with_k_and_dst(self) -> None:
        r = pd.DataFrame({
            "pos": ["QB", "QB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "K", "DST"],
            "score": [20, 25, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1.0],
            "pts": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12.0],
        })
        # picks by score: QB 25 (pts 2), RB 10,9 (3,4), WR 7,6,5 (6,7,8), TE (10), FLEX best leftover RB 8 (5), K 11, DST 12
        self.assertAlmostEqual(best_lineup(r, "score", "pts"), 2 + 3 + 4 + 6 + 7 + 8 + 10 + 5 + 11 + 12)


class TeammateTest(unittest.TestCase):
    def test_vacated_share_from_report(self) -> None:
        rb = pd.DataFrame({"player_id": ["a", "b", "c"], "season": [2030] * 3, "week": [5] * 3,
                           "team": ["XXX", "XXX", "XXX"], "g": [5, 5, 1],
                           "us_carry_share": [0.6, 0.3, 0.9], "next_status": ["Out", "", ""]})
        v = rb_teammate_vacated(rb)
        self.assertAlmostEqual(v.loc[1], 0.6)   # b's top teammate a is Out
        self.assertAlmostEqual(v.loc[0], 0.0)   # a's top teammate b plays (c has < 2 games)


if __name__ == "__main__":
    unittest.main()
