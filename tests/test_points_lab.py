"""Tests for the points-prediction lab (src/points_lab.py).

The lab exists to make bad ideas fail fast, so the one thing it must never do is
let an idea see the future. These tests pin the three places that could leak:
the target, the history features, and the walk-forward split.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.points_lab import (
    add_history,
    add_target,
    add_vacated,
    blend_with_espn,
    sort_quantiles,
    two_game_range,
    implied_totals,
    walk_forward,
)


def _toy() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": ["a"] * 4 + ["a"] + ["b"] * 2,
            "player_display_name": ["A"] * 5 + ["B"] * 2,
            "position": ["WR"] * 7,
            "team": ["XXX"] * 7,
            "season": [2030, 2030, 2030, 2030, 2031, 2030, 2030],
            "week": [1, 2, 4, 5, 1, 1, 2],
            "pts": [10.0, 20.0, 30.0, 40.0, 5.0, 1.0, 2.0],
            "snap": [0.5] * 7,
            "targets": [5] * 7,
            "carries": [0] * 7,
            "receptions": [3] * 7,
            "tgt_share": [0.2] * 7,
            "carry_share": [0.0] * 7,
            "air_yards_share": [0.2] * 7,
            "wopr_opp": [5.0] * 7,
        }
    )


class TargetTest(unittest.TestCase):
    def test_next_appearance_same_season(self) -> None:
        d = add_target(_toy()).set_index(["player_id", "season", "week"])
        self.assertEqual(d.loc[("a", 2030, 1), "y"], 20.0)
        self.assertEqual(d.loc[("a", 2030, 2), "y"], 30.0)  # skips the missing week 3
        self.assertEqual(d.loc[("a", 2030, 2), "y_week"], 4)
        self.assertTrue(np.isnan(d.loc[("a", 2030, 5), "y"]))  # never crosses seasons
        self.assertEqual(d.loc[("b", 2030, 1), "y"], 2.0)


class HistoryTest(unittest.TestCase):
    def test_values(self) -> None:
        d = add_history(_toy()).set_index(["player_id", "season", "week"])
        self.assertEqual(d.loc[("a", 2030, 4), "g"], 3)
        self.assertAlmostEqual(d.loc[("a", 2030, 4), "mean"], 20.0)
        self.assertAlmostEqual(d.loc[("a", 2030, 5), "roll3"], 30.0)
        self.assertAlmostEqual(d.loc[("a", 2030, 5), "last"], 40.0)
        # prior-season average is the whole 2030 season, available in 2031
        self.assertAlmostEqual(d.loc[("a", 2031, 1), "prev_ppg"], 25.0)
        self.assertTrue(np.isnan(d.loc[("a", 2030, 1), "prev_ppg"]))

    def test_no_future_leak(self) -> None:
        base = add_history(_toy())
        bumped = _toy()
        bumped.loc[3, "pts"] = 999.0  # player a, 2030 week 5
        after = add_history(bumped)
        cols = [c for c in base.columns if c not in ("pts",)]
        early = (base["season"] == 2030) & (base["week"] < 5)
        pd.testing.assert_frame_equal(base.loc[early, cols], after.loc[early, cols])


class ImpliedTest(unittest.TestCase):
    def test_home_away_split(self) -> None:
        games = pd.DataFrame(
            {"season": [2030], "week": [1], "game_type": ["REG"], "home_team": ["HHH"],
             "away_team": ["AAA"], "spread_line": [3.0], "total_line": [45.0]}
        )
        it = implied_totals(games).set_index(["season", "week", "team"])["implied"]
        self.assertAlmostEqual(it[(2030, 1, "HHH")], 24.0)
        self.assertAlmostEqual(it[(2030, 1, "AAA")], 21.0)


class WalkForwardTest(unittest.TestCase):
    def test_train_strictly_before_test(self) -> None:
        frame = pd.DataFrame({"season": [2022, 2023, 2024, 2025] * 3, "y": np.arange(12.0)})
        seen = []

        def spy(train, test):
            seen.append((set(train["season"]), set(test["season"])))
            return np.zeros(len(test))

        pred = walk_forward(frame, spy, test_seasons=(2023, 2024, 2025))
        for tr, te in seen:
            self.assertLess(max(tr), min(te))
        self.assertEqual(int(pred.notna().sum()), 9)  # 2022 rows are never predicted


class QuantileHelpersTest(unittest.TestCase):
    def test_sort_fixes_crossing(self) -> None:
        q = sort_quantiles(np.array([[5.0, 3.0, 9.0], [1.0, 2.0, 0.5]]))
        np.testing.assert_allclose(q, [[3.0, 5.0, 9.0], [0.5, 1.0, 2.0]])

    def test_two_game_range(self) -> None:
        # q10 = 2, q50 = 10, q90 = 18 -> sd = 16 / 2.5631; two games: median 20, sd * sqrt(2)
        lo, mid, hi = two_game_range(2.0, 10.0, 18.0)
        self.assertAlmostEqual(mid, 20.0)
        self.assertAlmostEqual(hi - mid, 8.0 * np.sqrt(2), places=6)
        self.assertAlmostEqual(mid - lo, 8.0 * np.sqrt(2), places=6)


class VacatedTest(unittest.TestCase):
    def test_backup_gets_starters_share_when_reported_out(self) -> None:
        d = pd.DataFrame({"player_id": ["s", "b"], "season": [2030, 2030], "week": [5, 5], "team": ["XXX", "XXX"],
                          "position": ["RB", "RB"], "g": [5, 5], "us_carry_share": [0.7, 0.2]})
        games = pd.DataFrame({"season": [2030, 2030], "game_type": ["REG", "REG"], "week": [5, 6],
                              "home_team": ["XXX", "XXX"], "away_team": ["YYY", "ZZZ"]})
        inj = pd.DataFrame({"player_id": ["s"], "season": [2030], "week": [6], "report_status": ["Out"],
                            "practice_status": [""]})
        out = add_vacated(d, games, inj).set_index("player_id")["vacated_report"]
        self.assertAlmostEqual(out["b"], 0.7)
        self.assertAlmostEqual(out["s"], 0.0)

    def test_non_rb_is_zero(self) -> None:
        d = pd.DataFrame({"player_id": ["w"], "season": [2030], "week": [5], "team": ["XXX"], "position": ["WR"],
                          "g": [5], "us_carry_share": [0.0]})
        games = pd.DataFrame({"season": [2030], "game_type": ["REG"], "week": [6], "home_team": ["XXX"], "away_team": ["YYY"]})
        inj = pd.DataFrame(columns=["player_id", "season", "week", "report_status", "practice_status"])
        self.assertEqual(add_vacated(d, games, inj)["vacated_report"].iloc[0], 0.0)


class BlendTest(unittest.TestCase):
    def test_average_by_name_and_missing(self) -> None:
        t = pd.DataFrame({"name": ["Kyle Pitts", "Ja'Marr Chase", "Nobody"], "q50": [8.0, 14.0, 5.0]})
        espn = pd.DataFrame({"name": ["Kyle Pitts Sr.", "Ja'Marr Chase"], "proj": [10.0, 18.0]})
        out = blend_with_espn(t, espn)
        self.assertEqual(list(out["espn_proj"].iloc[:2]), [10.0, 18.0])
        self.assertEqual(list(out["blend"].iloc[:2]), [9.0, 16.0])
        self.assertTrue(np.isnan(out["blend"].iloc[2]))

    def test_espn_zero_means_no_blend(self) -> None:
        t = pd.DataFrame({"name": ["Brock Purdy"], "q50": [17.0]})
        out = blend_with_espn(t, pd.DataFrame({"name": ["Brock Purdy"], "proj": [0.0]}))
        self.assertEqual(out["espn_proj"].iloc[0], 0.0)
        self.assertTrue(np.isnan(out["blend"].iloc[0]))


if __name__ == "__main__":
    unittest.main()
