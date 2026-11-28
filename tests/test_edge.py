"""Tests for the weekly edge checklist (src/edge.py), committed before the code."""

from __future__ import annotations

import unittest
from datetime import date

import pandas as pd

from src.edge import checklist


def _ranges() -> pd.DataFrame:
    return pd.DataFrame({
        "name": ["Brock Purdy", "Ja'Marr Chase", "Joe Burrow", "Kirk Cousins"],
        "position": ["QB", "WR", "QB", "QB"],
        "team": ["SF", "CIN", "CIN", "MIN"],
        "p_play": [0.19, 0.99, 0.95, 0.96],
        "practice_status": ["Did Not Participate In Practice", None, None, None],
    })


def _streamers() -> pd.DataFrame:
    return pd.DataFrame({
        "pos": ["DST", "DST", "DST", "K", "K"],
        "name": ["Bills D/ST", "Eagles D/ST", "Lions D/ST", "Jason Myers", "Jake Bates"],
        "opp": ["NE", "ARI", "ATL", "LV", "GB"],
        "projection": [10.2, 9.4, 5.7, 9.6, 9.1],
        "method": ["vegas"] * 5,
        "available": [True, True, False, True, False],
    })


class ChecklistTest(unittest.TestCase):
    def setUp(self) -> None:
        self.md = checklist(_ranges(), _streamers(), None, my_dst="Lions D/ST", my_k="Jake Bates",
                            week=12, today=date(2026, 11, 27), trade_deadline=date(2027, 1, 6))

    def test_flags_low_availability(self) -> None:
        self.assertIn("Brock Purdy", self.md)
        self.assertIn("0.19", self.md)
        self.assertNotIn("Kirk Cousins (0.96", self.md)

    def test_dst_gap(self) -> None:
        self.assertIn("Bills D/ST", self.md)
        self.assertIn("+4.5", self.md)

    def test_kicker_not_worth_priority(self) -> None:
        self.assertIn("never spend waiver priority", self.md.lower())

    def test_stack_detected(self) -> None:
        self.assertIn("CIN", self.md)  # Burrow + Chase

    def test_trade_deadline_countdown(self) -> None:
        self.assertIn("40 days", self.md)

    def test_locked_when_my_dst_already_played(self) -> None:
        st = _streamers().assign(gameday=["2026-11-29", "2026-11-29", "2026-11-26", "2026-11-29", "2026-11-26"])
        md = checklist(_ranges(), st, None, my_dst="Lions D/ST", my_k="Jake Bates", week=12,
                       today=date(2026, 11, 27), trade_deadline=date(2027, 1, 6))
        self.assertIn("already played", md)
        self.assertNotIn("Worth a move", md)

    def test_all_six_edges_present(self) -> None:
        for h in ("Lineup discipline", "Stream D/ST", "Act before Friday", "Deny your opponent",
                  "Play the favorite", "Trade window"):
            self.assertIn(h, self.md)


if __name__ == "__main__":
    unittest.main()
