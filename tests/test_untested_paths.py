"""Regression tests for code paths that had none: the insurance board and its risk order (src/playoffs.py
insurance_board, risk_weighted) and the edge checklist's D/ST lines (src/edge.py, checklist item 2).

They pin current behavior with hand-worked values; they don't change it.

Run:  python -m unittest discover -s tests
"""

from __future__ import annotations

import unittest
from datetime import date

import numpy as np
import pandas as pd

from src.edge import checklist
from src.playoffs import insurance_board, risk_weighted


def _games() -> pd.DataFrame:
    # team AAA plays one game in each of Weeks 14 and 15
    return pd.DataFrame({"season": [2030, 2030], "game_type": ["REG", "REG"], "week": [14, 15],
                         "home_team": ["AAA", "AAA"], "away_team": ["DDD", "EEE"]})


def _lineup() -> pd.DataFrame:
    rows = [("QB1", "QB", 20.0), ("RB1", "RB", 15.0), ("RB2", "RB", 12.0), ("RB3", "RB", 5.0), ("WR1", "WR", 14.0),
            ("WR2", "WR", 11.0), ("WR3", "WR", 9.0), ("WR4", "WR", 8.0), ("TE1", "TE", 7.0)]
    return pd.DataFrame([(n, p, "AAA", v) for n, p, v in rows], columns=["name", "position", "team", "ppg"])


def _cand() -> pd.DataFrame:
    return pd.DataFrame([dict(name="NEWQB", position="QB", team="AAA", ppg=15.0),
                         dict(name="NEWWR", position="WR", team="AAA", ppg=10.0)])


WEIGHTS = {14: 1.0, 15: 0.5}


class InsuranceBoardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.ins = insurance_board(None, _lineup(), _games(), 2030, [14, 15], WEIGHTS, _cand())
        self.by = self.ins.set_index("starter")

    def test_weighted_loss_per_starter(self) -> None:
        # base lineup each week: QB 20 + RB 15+12 + WR 14+11+9 + TE 7 + FLEX WR4 8 = 96; weight 1 + 0.5 = 1.5
        # zero QB1: no other QB, -20/wk -> 30.0; RB1: RB 12+5, FLEX 8 -> -10/wk -> 15.0; RB2: -7 -> 10.5
        # WR1: WR 11+9+8, FLEX RB3 5 -> -9 -> 13.5; WR2: -6 -> 9.0; WR3: -4 -> 6.0; WR4 (FLEX): RB3 5 in -> -3 -> 4.5
        # TE1: no other TE -> -7 -> 10.5. RB3 is on the bench: zeroing him costs 0, so he isn't on the board.
        exp = {"QB1": 30.0, "RB1": 15.0, "WR1": 13.5, "RB2": 10.5, "TE1": 10.5, "WR2": 9.0, "WR3": 6.0, "WR4": 4.5}
        self.assertEqual(set(self.by.index), set(exp))
        for k, v in exp.items():
            self.assertAlmostEqual(self.by.loc[k, "weighted_loss"], v)
        self.assertEqual(list(self.ins["weighted_loss"]), sorted(self.ins["weighted_loss"], reverse=True))

    def test_best_fix_for_qb(self) -> None:
        r = self.by.loc["QB1"]
        # NEWQB fills the empty QB slot: +15/wk x 1.5 = 22.5. NEWWR would add 3.0 (WR 14+11+10, FLEX 9: +2/wk).
        # Drop: QB1 (now 0) and RB3 (bench) both cost 0; the tie goes to the lower projection -> QB1
        self.assertEqual(r["best_add"], "NEWQB")
        self.assertAlmostEqual(r["recovered"], 22.5)
        self.assertAlmostEqual(r["recovered_share"], 0.75)  # 22.5 / 30
        self.assertEqual(r["drop"], "QB1")

    def test_best_fix_for_wr(self) -> None:
        r = self.by.loc["WR1"]
        # without WR1: WR 11+9+8 + FLEX 5 = 33; with NEWWR: WR 11+10+9 + FLEX WR4 8 = 38 -> +5/wk x 1.5 = 7.5
        self.assertEqual(r["best_add"], "NEWWR")
        self.assertAlmostEqual(r["recovered"], 7.5)
        self.assertAlmostEqual(r["recovered_share"], 0.56)  # 7.5 / 13.5 = 0.556 -> 0.56
        self.assertEqual(r["drop"], "WR1")

    def test_no_fix_when_nothing_helps(self) -> None:
        r = self.by.loc["TE1"]
        # neither candidate is a TE; NEWWR in FLEX: WR 14+11+10, FLEX WR3 9 -> +1 WR and +1 FLEX = +2/wk -> 3.0
        self.assertEqual(r["best_add"], "NEWWR")
        self.assertAlmostEqual(r["recovered"], 3.0)
        empty = insurance_board(None, _lineup(), _games(), 2030, [14, 15], WEIGHTS, _cand().iloc[:0])
        e = empty.set_index("starter").loc["TE1"]
        self.assertIsNone(e["best_add"])  # no candidates -> no fix, recovered 0
        self.assertAlmostEqual(e["recovered"], 0.0)


class RiskWeightedTest(unittest.TestCase):
    def test_order_and_values(self) -> None:
        ins = pd.DataFrame(dict(starter=["A", "B", "C", "D"], weighted_loss=[30.0, 10.0, 20.0, 8.0],
                                p_play_next=[0.9, 0.5, np.nan, 0.0], team_plays=[True, True, True, True]))
        out = risk_weighted(ins)
        # A (1-0.9) x 30 = 3.0; B 0.5 x 10 = 5.0; C no chance -> NaN, last; D 1.0 x 8 = 8.0 -> D, B, A, C
        self.assertEqual(out["starter"].tolist(), ["D", "B", "A", "C"])
        self.assertEqual(out["risk_weighted_loss"].tolist()[:3], [8.0, 5.0, 3.0])
        self.assertTrue(np.isnan(out["risk_weighted_loss"].iloc[3]))
        # weighted loss alone would name A first; the checklist names the risk order's top: D
        md = checklist(None, None, out, None, None, 14, today=date(2026, 12, 8))
        self.assertIn("Biggest insurance risk: D (risk-weighted loss 8.0).", md)

    def test_rounding(self) -> None:
        out = risk_weighted(pd.DataFrame(dict(starter=["A"], weighted_loss=[13.37], p_play_next=[0.87])))
        self.assertAlmostEqual(out["risk_weighted_loss"].iloc[0], 1.74)  # 0.13 x 13.37 = 1.7381 -> 1.74


def _dst(best=9.5, other=8.0, mine=6.0, method="vegas", gameday=None) -> pd.DataFrame:
    d = pd.DataFrame(dict(pos=["DST", "DST", "DST", "K", "K"],
                          name=["Mine D/ST", "Best D/ST", "Other D/ST", "My K", "Best K"],
                          opp=["X", "Y", "Z", "P", "Q"], projection=[mine, best, other, 8.0, 9.6],
                          method=method, available=[False, True, True, False, True]))
    if gameday is not None:
        d["gameday"] = gameday
    return d


def _md(st, week=14, clinched=False, nxt=None) -> str:
    return checklist(None, st, None, "Mine D/ST", "My K", week, today=date(2026, 12, 8), clinched=clinched,
                     streamers_next=nxt)


class DstChecklistTest(unittest.TestCase):
    def test_mine_vs_best_line(self) -> None:
        md = _md(_dst())
        # gap 9.5 - 6.0 = +3.5, Vegas method, 3-point rule met
        self.assertIn("- Mine: Mine D/ST 6.0 vs X. Best available: Best D/ST 9.5 vs Y (+3.5). Method: vegas.", md)
        self.assertIn("- Worth a move: a waiver claim meets the 3-point rule.", md)

    def test_three_point_boundary(self) -> None:
        self.assertIn("Worth a move", _md(_dst(best=9.0)))  # gap exactly 3.0 -> meets the rule (>= 3)
        md = _md(_dst(best=8.9))  # gap 2.9; Other 8.0 is lower
        self.assertNotIn("Worth a move", md)
        self.assertIn("- Single-week gap under 3 points: not worth a waiver claim.", md)

    def test_clinched_blocks_the_claim(self) -> None:
        md = _md(_dst(), clinched=True)
        self.assertIn("- Seed clinched: don't claim for this week.", md)
        self.assertNotIn("Worth a move", md)

    def test_pre_lines_method(self) -> None:
        md = _md(_dst(method="opp_avg"))
        self.assertIn("- Lines aren't posted yet, so this gap isn't reliable. Recheck when they post.", md)
        self.assertNotIn("Worth a move", md)
        self.assertNotIn("Single-week gap", md)

    def test_played_free_agents_are_skipped(self) -> None:
        # Best D/ST already played (Dec 7, before today Dec 8): best available is Other 8.0 -> +2.0, under 3
        md = _md(_dst(gameday=["2026-12-13", "2026-12-07", "2026-12-13", "2026-12-13", "2026-12-13"]))
        self.assertIn("Best available: Other D/ST 8.0 vs Z (+2.0)", md)
        self.assertIn("Single-week gap under 3 points", md)

    def test_two_week_meets_and_holds(self) -> None:
        nxt = _dst(best=7.5, mine=7.0)
        md = _md(_dst(), nxt=nxt)
        # (9.5 + 7.5) - (6.0 + 7.0) = +4.0 -> meets the 2-point two-week rule
        self.assertIn("- Two-week gap +4.0 (Weeks 14-15). Meets the two-week rule: switch if Best D/ST is a free agent "
                      "(no waiver priority spent).", md)
        md = _md(_dst(best=7.0, other=5.0), nxt=_dst(best=6.5, mine=6.6))
        # one week +1.0 (under 3); two weeks (7.0 + 6.5) - (6.0 + 6.6) = +0.9 -> under 2: hold
        self.assertIn("- Two-week gap +0.9 (Weeks 14-15). Under 2 points: hold.", md)

    def test_two_week_needs_vegas_both_weeks(self) -> None:
        md = _md(_dst(), nxt=_dst(method="opp_avg"))
        self.assertNotIn("Two-week gap", md)  # next week's lines aren't posted -> no two-week line

    def test_kicker_line(self) -> None:
        self.assertIn("- Kicker: My K 8.0, best available Best K 9.6. Kicker signal is weak: never spend waiver "
                      "priority on one.", _md(_dst()))

    def test_no_dst_on_roster(self) -> None:
        md = checklist(None, _dst(), None, None, "My K", 14, today=date(2026, 12, 8))
        self.assertNotIn("- Mine:", md)  # no D/ST named -> no comparison line
        self.assertIn("**2. Stream D/ST by matchup.**", md)


if __name__ == "__main__":
    unittest.main()
