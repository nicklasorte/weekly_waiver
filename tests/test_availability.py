"""Tests for live availability features (src/availability.py).

The live features must be built exactly the way the validated round-3 model
(E2, src/round3.availability_rows) saw them in training, or the probabilities
it serves mean something different from what was tested.
"""

from __future__ import annotations

import unittest

import pandas as pd

from src.availability import features_for
from src.points_lab import add_history, add_target
from src.round3 import AV_F, availability_rows


def _setup():
    games = pd.DataFrame({"season": [2030] * 4, "game_type": ["REG"] * 4, "week": [1, 2, 3, 4],
                          "home_team": ["AAA"] * 4, "away_team": ["BBB", "CCC", "DDD", "EEE"]})
    panel = pd.DataFrame({
        "player_id": ["p"] * 3, "player_display_name": ["P"] * 3, "position": ["WR"] * 3, "team": ["AAA"] * 3,
        "season": [2030] * 3, "week": [1, 2, 4], "pts": [5.0, 6.0, 7.0], "snap": [0.6, 0.7, 0.8],
        "targets": [5] * 3, "carries": [0] * 3, "receptions": [3] * 3, "tgt_share": [0.2] * 3,
        "carry_share": [0.0] * 3, "air_yards_share": [0.2] * 3, "wopr_opp": [5.0] * 3,
    })
    d = add_history(add_target(panel))
    inj = pd.DataFrame({"player_id": ["p"], "season": [2030], "week": [3],
                        "report_status": ["Out"], "practice_status": ["Did Not Participate In Practice"]})
    return d, games, inj


class FeaturesForTest(unittest.TestCase):
    def test_matches_training_rows(self) -> None:
        d, games, inj = _setup()
        train = availability_rows(d, games, inj).set_index(["player_id", "season", "t"])
        live = features_for(d, games, inj, 2030, 3, ["p"]).set_index(["player_id", "season", "t"])
        pd.testing.assert_series_equal(live.loc[("p", 2030, 3), AV_F].astype(float),
                                       train.loc[("p", 2030, 3), AV_F].astype(float), check_names=False)
        self.assertEqual(live.loc[("p", 2030, 3), "st_Out"], 1)
        self.assertEqual(live.loc[("p", 2030, 3), "gap"], 0)

    def test_gap_counts_missed_team_games(self) -> None:
        d, games, inj = _setup()
        d = d[d["week"] < 4]  # as of week 3, he last played week 2 and missed week 3
        # Review 5: features_for now needs to know week 3 is complete; final scores say so.
        games = games.assign(home_score=[20.0, 20.0, 20.0, None])
        # Red team RT-18: the frame must also reach week 3; another player's week-3 row says it does.
        d = pd.concat([d, d.iloc[[-1]].assign(player_id="other", week=3)], ignore_index=True)
        live = features_for(d, games, inj, 2030, 4, ["p"]).iloc[0]
        self.assertEqual(live["week"], 2)
        self.assertEqual(live["gap"], 1)

    def test_unknown_player_is_skipped(self) -> None:
        d, games, inj = _setup()
        self.assertTrue(features_for(d, games, inj, 2030, 3, ["nobody"]).empty)


if __name__ == "__main__":
    unittest.main()


class TestStatusOverride(unittest.TestCase):
    """Red-team finding (Nov 28, 2026): the classifier gave Doubtful players about 0.45; 0.6% played."""

    def test_doubtful_and_out_capped(self):
        import pandas as pd
        from src.availability import apply_status_overrides
        f = pd.DataFrame(dict(p_play=[0.45, 0.9, 0.8, 0.95], report_status=["Doubtful", "Out", "Questionable", None]))
        g = apply_status_overrides(f)
        self.assertLessEqual(g["p_play"].iloc[0], 0.02)
        self.assertEqual(g["p_play"].iloc[1], 0.0)
        self.assertAlmostEqual(g["p_play"].iloc[2], 0.8)
        self.assertAlmostEqual(g["p_play"].iloc[3], 0.95)
