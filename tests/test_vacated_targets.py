"""Tests for the WR/TE vacated-targets feature (docs/rules/vacated_targets.md), committed before the code."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.round3 import teammate_vacated_targets


def fixture() -> pd.DataFrame:
    # Team XXX week 5 has a full final report for its next game; YYY week 5 too.
    # XXX week 6 is the partly-finished live state: its next game's report isn't out yet (NaN status).
    return pd.DataFrame({
        "player_id": ["w1", "w2", "t1", "r1", "w3", "q1", "y1", "y2", "w2", "t1"],
        "position": ["WR", "WR", "TE", "RB", "WR", "QB", "WR", "TE", "WR", "TE"],
        "season": [2030] * 10,
        "week": [5, 5, 5, 5, 5, 5, 5, 5, 6, 6],
        "team": ["XXX"] * 6 + ["YYY", "YYY"] + ["XXX", "XXX"],
        "g": [5, 5, 5, 5, 1, 5, 5, 5, 6, 6],
        "us_tgt_share": [0.25, 0.20, 0.15, 0.10, 0.40, np.nan, 0.30, 0.10, 0.21, 0.15],
        "next_status": ["Out", "", "Doubtful", "Out", "Out", "Out", "Out", "", np.nan, np.nan],
    })


class VacatedTargetsTest(unittest.TestCase):
    def test_hand_fixture(self) -> None:
        v = teammate_vacated_targets(fixture())
        self.assertAlmostEqual(v.loc[1], 0.35)  # w2: w1 Out 0.25 + r1 Out 0.10; t1 Doubtful no; w3 has 1 game; QB share NaN -> 0
        self.assertAlmostEqual(v.loc[2], 0.35)  # t1 (Doubtful himself): same teammates as w2 -> 0.35
        self.assertAlmostEqual(v.loc[0], 0.10)  # w1 is Out himself: own 0.25 excluded, r1 0.10
        self.assertAlmostEqual(v.loc[3], 0.25)  # r1: w1 0.25 (own 0.10 excluded)
        self.assertAlmostEqual(v.loc[4], 0.35)  # w3: w1 0.25 + r1 0.10 (his own 0.40 never counts: 1 game)
        self.assertAlmostEqual(v.loc[5], 0.35)  # q1: w1 + r1
        self.assertAlmostEqual(v.loc[6], 0.00)  # y1 Out, no other YYY player out
        self.assertAlmostEqual(v.loc[7], 0.30)  # y2: y1 0.30; XXX players never count for YYY
        self.assertAlmostEqual(v.loc[8], 0.00)  # week 6: no report for the next game yet -> 0
        self.assertAlmostEqual(v.loc[9], 0.00)

    def test_doubtful_when_asked(self) -> None:
        v = teammate_vacated_targets(fixture(), out_values=("Out", "Doubtful"))
        self.assertAlmostEqual(v.loc[1], 0.50)  # w2: 0.25 + 0.15 + 0.10

    def test_index_preserved(self) -> None:
        d = fixture().set_axis(range(100, 110))
        v = teammate_vacated_targets(d)
        self.assertEqual(list(v.index), list(range(100, 110)))
        self.assertAlmostEqual(v.loc[101], 0.35)  # same as w2 above


class IdeaRegisteredTest(unittest.TestCase):
    def test_idea_exists(self) -> None:
        from src.points_lab import _registry
        self.assertIn("hgb_all_vegas_rbv_vt", _registry())


if __name__ == "__main__":
    unittest.main()
