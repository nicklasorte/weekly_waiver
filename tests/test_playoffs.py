"""Tests for the playoff-window scorer (src/playoffs.py).

The playoff question is different from the weekly one. A waiver add only helps
in the fantasy playoffs if (a) his NFL team plays in those weeks and (b) he
would actually start over someone on the roster. These tests pin both pieces
with small synthetic frames, so they need no downloaded data.

Run:  python -m unittest discover -s tests
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.playoffs import (
    SLOTS,
    best_lineup_points,
    games_by_week,
    attach_model,
    lineup_gain,
    name_key,
    window_actual,
)


def _games() -> pd.DataFrame:
    # Week 14: AAA plays, BBB on bye. Week 15: both play.
    return pd.DataFrame(
        {
            "season": [2030, 2030, 2030],
            "game_type": ["REG", "REG", "REG"],
            "week": [14, 15, 15],
            "home_team": ["AAA", "AAA", "CCC"],
            "away_team": ["DDD", "EEE", "BBB"],
        }
    )


def _roster() -> pd.DataFrame:
    rows = [
        ("QB1", "QB", "AAA", 20.0),
        ("RB1", "RB", "AAA", 15.0),
        ("RB2", "RB", "AAA", 12.0),
        ("RB3", "RB", "AAA", 5.0),
        ("WR1", "WR", "AAA", 14.0),
        ("WR2", "WR", "AAA", 11.0),
        ("WR3", "WR", "AAA", 9.0),
        ("WR4", "WR", "AAA", 8.0),
        ("TE1", "TE", "AAA", 7.0),
    ]
    return pd.DataFrame(rows, columns=["name", "position", "team", "ppg"])


class GamesByWeekTest(unittest.TestCase):
    def test_bye_counts_zero(self) -> None:
        g = games_by_week(_games(), 2030, [14, 15])
        self.assertEqual(g[("AAA", 14)], 1)
        self.assertEqual(g.get(("BBB", 14), 0), 0)
        self.assertEqual(g[("BBB", 15)], 1)
        self.assertEqual(g[("DDD", 14)], 1)

    def test_ignores_postseason(self) -> None:
        games = pd.concat(
            [_games(), pd.DataFrame({"season": [2030], "game_type": ["WC"], "week": [14],
                                     "home_team": ["BBB"], "away_team": ["ZZZ"]})]
        )
        self.assertEqual(games_by_week(games, 2030, [14]).get(("BBB", 14), 0), 0)


class BestLineupTest(unittest.TestCase):
    def test_slots(self) -> None:
        self.assertEqual(SLOTS, {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1})

    def test_fills_flex_with_best_leftover(self) -> None:
        # QB 20 + RB 15+12 + WR 14+11+9 + TE 7 + FLEX max(RB3 5, WR4 8) = 96
        self.assertAlmostEqual(best_lineup_points(_roster()), 96.0)

    def test_empty_slot_scores_zero(self) -> None:
        r = _roster()
        r = r[r.position != "TE"]
        self.assertAlmostEqual(best_lineup_points(r), 89.0)


class LineupGainTest(unittest.TestCase):
    def test_upgrade_over_flex(self) -> None:
        cand = pd.Series({"name": "NEW", "position": "WR", "team": "AAA", "ppg": 10.0})
        gain, drop = lineup_gain(_roster(), cand, _games(), 2030, [14, 15])
        # NEW (10) replaces WR3 (9) in the WR slots; WR3 bumps WR4 (8) from FLEX.
        # Gain is 10 - 8 = 2 per week, two weeks.
        self.assertAlmostEqual(gain, 4.0)
        self.assertEqual(drop, "RB3")

    def test_bench_player_adds_nothing(self) -> None:
        cand = pd.Series({"name": "NEW", "position": "RB", "team": "AAA", "ppg": 4.0})
        gain, _ = lineup_gain(_roster(), cand, _games(), 2030, [14, 15])
        self.assertAlmostEqual(gain, 0.0)

    def test_bye_week_halves_value(self) -> None:
        # Same player on BBB: bye in week 14, plays week 15 only.
        cand = pd.Series({"name": "NEW", "position": "WR", "team": "BBB", "ppg": 10.0})
        gain, _ = lineup_gain(_roster(), cand, _games(), 2030, [14, 15])
        self.assertAlmostEqual(gain, 2.0)

    def test_roster_bye_raises_value(self) -> None:
        # If the starting QB is on bye in week 14, a QB add is worth his full
        # points that week and the gap to the starter the next.
        roster = _roster()
        roster.loc[roster.name == "QB1", "team"] = "BBB"
        cand = pd.Series({"name": "NEWQB", "position": "QB", "team": "AAA", "ppg": 15.0})
        gain, _ = lineup_gain(roster, cand, _games(), 2030, [14, 15])
        self.assertAlmostEqual(gain, 15.0)


class NameKeyTest(unittest.TestCase):
    def test_strips_suffix_and_punctuation(self) -> None:
        got = list(name_key(["Michael Pittman Jr.", "Kyle Pitts Sr.", "Ja'Marr Chase", "Ted Hurst III"]))
        self.assertEqual(got, ["michael pittman", "kyle pitts", "jamarr chase", "ted hurst"])


class AttachModelTest(unittest.TestCase):
    def test_maps_by_week_and_falls_back(self) -> None:
        rates = pd.DataFrame({"shrunk_ppg": [5.0, 6.0]}, index=pd.Index(["a", "b"], name="player_id"))
        preds = pd.DataFrame({"player_id": ["a", "a", "b"], "season": [2030, 2030, 2031],
                              "week": [10, 11, 10], "pred": [9.0, 99.0, 7.0]})
        out = attach_model(rates, preds, 2030, 10)
        self.assertAlmostEqual(out.loc["a", "model_ppg"], 9.0)
        self.assertAlmostEqual(out.loc["b", "model_ppg"], 6.0)  # no 2030 week 10 prediction


class WindowActualTest(unittest.TestCase):
    def test_missing_week_counts_zero(self) -> None:
        panel = pd.DataFrame(
            {
                "player_id": ["a", "a", "b"],
                "season": [2030, 2030, 2030],
                "week": [14, 16, 15],
                "pts": [10.0, 6.0, 3.0],
            }
        )
        out = window_actual(panel, 2030, [14, 15, 16, 17])
        self.assertAlmostEqual(out["a"], 16.0)
        self.assertAlmostEqual(out["b"], 3.0)


if __name__ == "__main__":
    unittest.main()
