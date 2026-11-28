"""Tests for K and D/ST streaming helpers (src/streamers.py), committed before the code."""

from __future__ import annotations

import unittest

import pandas as pd

from src.streamers import dst_team, kicker_team, opponents, team_ppg_before


def _games() -> pd.DataFrame:
    return pd.DataFrame({
        "season": [2030] * 3, "game_type": ["REG"] * 3, "week": [1, 2, 3],
        "home_team": ["DET", "GB", "DET"], "away_team": ["GB", "DET", "CHI"],
        "home_score": [30, 10, None], "away_score": [20, 24, None],
    })


class DstTeamTest(unittest.TestCase):
    def test_nicknames(self) -> None:
        self.assertEqual(dst_team("Lions D/ST"), "DET")
        self.assertEqual(dst_team("49ers D/ST"), "SF")
        self.assertEqual(dst_team("Commanders D/ST"), "WAS")
        self.assertIsNone(dst_team("Nobody D/ST"))


class OpponentsTest(unittest.TestCase):
    def test_both_sides_and_bye(self) -> None:
        o = opponents(_games())
        self.assertEqual(o[(2030, 1, "DET")], "GB")
        self.assertEqual(o[(2030, 1, "GB")], "DET")
        self.assertNotIn((2030, 3, "GB"), o)  # bye


class TeamPpgTest(unittest.TestCase):
    def test_only_earlier_weeks(self) -> None:
        p = team_ppg_before(_games())
        self.assertAlmostEqual(p[(2030, 3, "DET")], 27.0)  # 30 and 24 before week 3
        self.assertAlmostEqual(p[(2030, 2, "DET")], 30.0)  # only week 1 counts
        self.assertNotIn((2030, 1, "DET"), p)


class KickerTeamTest(unittest.TestCase):
    def test_latest_team_up_to_week(self) -> None:
        k = pd.DataFrame({"player_display_name": ["K One", "K One"], "season": [2030, 2030],
                          "week": [1, 3], "team": ["AAA", "BBB"], "position": ["K", "K"]})
        f = kicker_team(k)
        self.assertEqual(f("K One", 2030, 2), "AAA")
        self.assertEqual(f("K One", 2030, 4), "BBB")
        self.assertIsNone(f("K Two", 2030, 2))


if __name__ == "__main__":
    unittest.main()
