"""Tests for the edge tools in src/edge.py: lock advice for every slot and bracket-opponent holes.
Written before the code (docs/rules/edge_tools.md). Every expected value is worked by hand in the comment beside it."""

from __future__ import annotations

import math
import unittest

import pandas as pd

SUN = "2026-12-13"


def _locks() -> pd.DataFrame:
    """A Week 14 that looks like mine. Hill has no projection (blank, as in the live file): he counts as 0."""
    rows = [
        # name, position, proj, gameday, gametime, team, game, status
        ("QB Starter", "QB", 20.0, SUN, "16:25", "SF", "LA@SF", "ACTIVE"),
        ("QB Backup", "QB", 15.0, "2026-12-10", "20:15", "MIN", "MIN@NE", "ACTIVE"),
        ("Kenneth Walker III", "RB", 21.0, SUN, "16:25", "KC", "KC@CIN", "OUT"),
        ("Tony Pollard", "RB", 14.0, SUN, "13:00", "TEN", "TEN@DET", "ACTIVE"),
        ("Breece Hall", "RB", 12.0, "2026-12-14", "20:15", "NYJ", "DEN@NYJ", "ACTIVE"),
        ("Emmett Johnson", "RB", 7.0, SUN, "16:25", "KC", "KC@CIN", "ACTIVE"),
        ("Ja'Marr Chase", "WR", 19.0, SUN, "16:25", "CIN", "KC@CIN", "ACTIVE"),
        ("Matthew Golden", "WR", 14.0, SUN, "20:20", "GB", "BUF@GB", "ACTIVE"),
        ("Nico Collins", "WR", 12.0, SUN, "13:00", "HOU", "HOU@WAS", "ACTIVE"),
        ("Rashee Rice", "WR", 9.0, SUN, "16:25", "KC", "KC@CIN", "ACTIVE"),
        ("Tyreek Hill", "WR", float("nan"), SUN, "13:00", "MIA", "MIA@X", "QUESTIONABLE"),
        ("T.J. Hockenson", "TE", 11.0, "2026-12-10", "20:15", "MIN", "MIN@NE", "ACTIVE"),
        ("Kyle Pitts", "TE", 8.0, SUN, "13:00", "ATL", "ATL@CLE", "ACTIVE"),
    ]
    return pd.DataFrame(rows, columns=["name", "position", "proj", "gameday", "gametime", "team", "game", "status"])


class BestLineup(unittest.TestCase):
    def test_slots_and_flex(self):
        from src.edge import best_lineup
        s = best_lineup(_locks())
        got = dict(zip(s["slot"], s["name"]))
        # hand check: QB 20 > 15; RB 21, 14; WR 19, 14, 12; TE 11; FLEX = best left of Hall 12, Rice 9, Pitts 8, Johnson 7 = Hall
        self.assertEqual(got, {"QB": "QB Starter", "RB1": "Kenneth Walker III", "RB2": "Tony Pollard",
                               "WR1": "Ja'Marr Chase", "WR2": "Matthew Golden", "WR3": "Nico Collins",
                               "TE": "T.J. Hockenson", "FLEX": "Breece Hall"})

    def test_ties_go_to_earlier_name_and_zero_never_starts(self):
        from src.edge import best_lineup
        d = pd.DataFrame(dict(name=["Zed", "Abe", "Bye Guy"], position="QB", proj=[10.0, 10.0, 0.0]))
        s = best_lineup(d)
        # hand check: 10 = 10, Abe before Zed alphabetically; the 0 QB never starts; no RB/WR/TE -> those slots absent
        self.assertEqual(s["name"].tolist(), ["Abe"])


class LockAdviceAllSlots(unittest.TestCase):
    def setUp(self):
        from src.edge import lock_advice
        self.lines = lock_advice(_locks())

    def test_count_and_order(self):
        # hand check, one per starter in lineup order QB, RB1, RB2, WR1, WR2, WR3, TE, FLEX:
        #   QB: backup Thursday locks first -> break-even;  RB1 Walker: best bench RB Johnson, both KC -> same game
        #   RB2 Pollard 13:00: Johnson 16:25 later -> none;  WR1 Chase (CIN) vs Rice (KC), KC@CIN -> same game
        #   WR2 Golden 20:20: Rice 16:25 earlier -> break-even;  WR3 Collins 13:00: Rice later -> none
        #   TE Hockenson Thursday: Pitts Sunday later -> none;  FLEX Hall Monday: Rice (9) beats Pitts 8, Johnson 7 -> earlier
        self.assertEqual(len(self.lines), 5)
        self.assertTrue(self.lines[0].startswith("- QB"))
        self.assertTrue(self.lines[-1].startswith("- FLEX"))

    def test_qb_break_even(self):
        # hand check: 15.0 / 20.0 = 0.75
        self.assertIn("QB Backup", self.lines[0])
        self.assertIn("0.75", self.lines[0])

    def test_same_game_rb_names_status(self):
        l = self.lines[1]
        # hand check: Walker and Johnson are both KC; Walker's ESPN status OUT is named; no break-even printed
        self.assertTrue(l.startswith("- RB1"))
        self.assertIn("Emmett Johnson", l)
        self.assertIn("same game", l)
        self.assertIn("OUT", l)
        self.assertNotIn("chance to play is at least", l)

    def test_same_game_different_teams(self):
        l = self.lines[2]
        # hand check: Chase (CIN) and Rice (KC) play each other, KC@CIN -> same game
        self.assertTrue(l.startswith("- WR1"))
        self.assertIn("Rashee Rice", l)
        self.assertIn("same game", l)

    def test_wr_break_even(self):
        l = self.lines[3]
        # hand check: 9.0 / 14.0 = 0.643 -> "0.64"
        self.assertTrue(l.startswith("- WR2"))
        self.assertIn("0.64", l)

    def test_flex_backup_can_be_another_position(self):
        l = self.lines[4]
        # hand check: FLEX Hall (RB) Monday; best FLEX-eligible bench is Rice (WR, 9.0), Sunday -> 9 / 12 = 0.75
        self.assertIn("Breece Hall", l)
        self.assertIn("Rashee Rice", l)
        self.assertIn("0.75", l)

    def test_same_kickoff_other_game_gives_nothing(self):
        from src.edge import lock_advice
        d = pd.DataFrame(dict(name=["A", "B"], position="TE", proj=[10.0, 8.0], gameday=SUN, gametime="13:00",
                              team=["ATL", "HOU"], game=["ATL@CLE", "HOU@WAS"]))
        # hand check: same kickoff in different games -> neither locks first, no same game -> no line
        self.assertEqual(lock_advice(d), [])


class LockJoin(unittest.TestCase):
    def _espn(self):
        return pd.DataFrame(dict(team=[7, 7, 3], player=["Kyle Pitts Sr.", "T.J. Hockenson", "Kyle Pitts Sr."], pos="TE",
                                 espn_status="ACTIVE", espn_w14=[8.0, 11.0, 99.0]))

    def _locks(self, names):
        return pd.DataFrame(dict(name=names, team=["ATL", "MIN"][:len(names)], gameday=["2026-12-13", "2026-12-10"][:len(names)],
                                 weekday=["Sunday", "Thursday"][:len(names)], gametime=["13:00", "20:15"][:len(names)],
                                 game=["ATL@CLE", "MIN@NE"][:len(names)]))

    def test_suffix_matches_and_team_filter(self):
        from src.edge import lock_lines_for
        pos = pd.DataFrame(dict(name=["Kyle Pitts", "T.J. Hockenson"], position="TE"))
        lines = lock_lines_for(self._locks(["Kyle Pitts", "T.J. Hockenson"]), pos, self._espn(), 7, 14)
        # hand check: "Kyle Pitts" = "Kyle Pitts Sr." by name key; team 3's 99.0 is ignored. TE starter Hockenson 11 (Thursday),
        # backup Pitts 8 (Sunday, later) -> no line, and no skipped message
        self.assertEqual(lines, [])

    def test_unmatched_stops_the_advice(self):
        from src.edge import lock_lines_for
        pos = pd.DataFrame(dict(name=["Kyle Pitts", "Nobody Here"], position="TE"))
        lines = lock_lines_for(self._locks(["Kyle Pitts", "Nobody Here"]), pos, self._espn(), 7, 14)
        # hand check: 1 of 2 unmatched = 50% > 1% -> one line naming him, no advice
        self.assertEqual(len(lines), 1)
        self.assertIn("Nobody Here", lines[0])
        self.assertIn("1 of 2", lines[0])


class KickoffGame(unittest.TestCase):
    def test_game_column(self):
        from src.edge import kickoff_table
        games = pd.DataFrame(dict(season=2026, game_type="REG", week=14, gameday=["2026-12-13", "2026-12-10"],
                                  weekday=["Sunday", "Thursday"], gametime=["16:25", "20:15"],
                                  home_team=["CIN", "NE"], away_team=["KC", "MIN"]))
        t = kickoff_table(games, 2026, 14, pd.DataFrame(dict(name=["Chase", "Rice", "Cousins"], team=["CIN", "KC", "MIN"])))
        # hand check: Chase (home CIN) and Rice (away KC) share game KC@CIN; Cousins MIN@NE
        self.assertEqual(dict(zip(t["name"], t["game"])), {"Chase": "KC@CIN", "Rice": "KC@CIN", "Cousins": "MIN@NE"})


# ---------------------------------------------------------------- opponent holes

def _league() -> pd.DataFrame:
    rows = [
        # team, player, pos, w14, w15   (team 1 = opponent; team 2 = the rest of a 2-team league)
        (1, "Q1", "QB", 18.0, 0.0),  # bye in Week 15: his team's only QB
        (1, "R1", "RB", 15.0, 15.0), (1, "R2", "RB", 6.0, 6.0),
        (1, "W1", "WR", 14.0, 14.0), (1, "W2", "WR", 12.0, 12.0), (1, "W3", "WR", 5.0, 5.0),
        (1, "W4", "WR", float("nan"), float("nan")),  # blank projection, counts as 0
        (1, "T1", "TE", 9.0, 9.0),
        (2, "Q2", "QB", 20.0, 20.0), (2, "Q3", "QB", 16.0, 16.0),
        (2, "R3", "RB", 14.0, 14.0), (2, "R4", "RB", 12.0, 12.0), (2, "R5", "RB", 10.0, 10.0),
        (2, "W5", "WR", 13.0, 13.0), (2, "W6", "WR", 11.0, 11.0), (2, "W7", "WR", 10.0, 10.0), (2, "W8", "WR", 9.0, 9.0),
        (2, "T2", "TE", 10.0, 10.0), (2, "T3", "TE", 8.0, 8.0),
    ]
    d = pd.DataFrame(rows, columns=["team", "player", "pos", "espn_w14", "espn_w15"])
    d["espn_status"] = "ACTIVE"
    return d


def _fa() -> pd.DataFrame:
    return pd.DataFrame([
        ("FQ1", "QB", 15.0, 15.0), ("FQ2", "QB", 13.0, 14.0),  # sums 30 and 27 -> lead 3.0 exactly
        ("FR1", "RB", 8.0, 8.0), ("FR2", "RB", 7.0, 7.0),      # 16 and 14 -> lead 2.0
        ("FW1", "WR", 9.0, 9.0),                               # 18, the only WR
        ("FT1", "TE", 5.0, 5.0),                               # 10
    ], columns=["player", "pos", "espn_w14", "espn_w15"])


class OpponentHoles(unittest.TestCase):
    def _h(self, fa=None):
        from src.edge import opponent_holes
        return opponent_holes(_league(), 1, (14, 15), free_agents=fa, teams=2)

    def test_holes_and_bars(self):
        h = self._h()
        got = {(r.week, r.slot): (r.player, r.proj, r.bar, r.status) for r in h.itertuples()}
        # hand check, 2-team league so bar ranks are 2 x slots:
        #   Week 14 QB bar = 2nd of 20, 18, 16 = 18; Q1 18 is not strictly below -> OK (not listed)
        #   RB bar = 4th of 15, 14, 12, 10, 6 = 10 -> R2 6 below.  WR bar = 6th of 14,13,12,11,10,9,5,0 = 9 -> W3 5 below
        #   TE bar = 2nd of 10, 9, 8 = 9 -> T1 9 OK (tie)
        #   FLEX: drop top 4 RB, top 6 WR, top 2 TE -> left R2 6, W3 5, W4 0, T3 8 -> bar = 2nd = 6; opponent has no one left -> empty
        #   Week 15: QB bar = 2nd of 20, 16, 0 = 16, Q1 0 -> QB empty; the rest as Week 14
        self.assertEqual(got, {
            (14, "RB2"): ("R2", 6.0, 10.0, "below bar"), (14, "WR3"): ("W3", 5.0, 9.0, "below bar"),
            (14, "FLEX"): (None, 0.0, 6.0, "empty"),
            (15, "QB"): (None, 0.0, 16.0, "empty"), (15, "RB2"): ("R2", 6.0, 10.0, "below bar"),
            (15, "WR3"): ("W3", 5.0, 9.0, "below bar"), (15, "FLEX"): (None, 0.0, 6.0, "empty"),
        })

    def test_no_free_agent_file(self):
        h = self._h()
        # hand check: no free-agent file -> verdict column all missing
        self.assertTrue(h["fa_verdict"].isna().all())

    def test_free_agents_and_block_rule(self):
        h = self._h(_fa()).drop_duplicates("slot").set_index("slot")
        # hand check: QB FQ1 30 vs FQ2 27 -> lead 3.0 >= 3 -> block candidate
        self.assertEqual((h.loc["QB", "fa_best"], h.loc["QB", "fa_next"]), ("FQ1", "FQ2"))
        self.assertAlmostEqual(h.loc["QB", "fa_lead"], 3.0)
        self.assertEqual(h.loc["QB", "fa_verdict"], "block candidate")
        # hand check: RB FR1 16 vs FR2 14 -> lead 2.0 -> no block
        self.assertEqual(h.loc["RB2", "fa_best"], "FR1")
        self.assertAlmostEqual(h.loc["RB2", "fa_lead"], 2.0)
        self.assertEqual(h.loc["RB2", "fa_verdict"], "no block")
        # hand check: WR has only FW1 -> no comparison, lead missing
        self.assertEqual(h.loc["WR3", "fa_best"], "FW1")
        self.assertTrue(math.isnan(h.loc["WR3", "fa_lead"]))
        self.assertEqual(h.loc["WR3", "fa_verdict"], "no comparison")
        # hand check: FLEX pool FW1 18, FR1 16, FR2 14, FT1 10 -> FW1 leads FR1 by 2.0 -> no block
        self.assertEqual((h.loc["FLEX", "fa_best"], h.loc["FLEX", "fa_next"]), ("FW1", "FR1"))
        self.assertAlmostEqual(h.loc["FLEX", "fa_lead"], 2.0)
        self.assertEqual(h.loc["FLEX", "fa_verdict"], "no block")

    def test_lines(self):
        from src.edge import opponent_lines
        lines = opponent_lines(self._h(), 1, (14, 15))
        text = "\n".join(lines)
        # hand check: header names team 1 and Weeks 14-15; the QB hole shows Week 15 empty against bar 16.0;
        # no free-agent file -> says the block check can't run
        self.assertIn("team 1", lines[0])
        self.assertIn("Weeks 14–15", lines[0])
        self.assertIn("Week 15 QB: empty (bar 16.0)", text)
        self.assertIn("Week 14 RB2: R2 6.0 (bar 10.0)", text)
        self.assertIn("can't run", lines[-1])

    def test_unknown_team(self):
        from src.edge import opponent_holes, opponent_lines
        h = opponent_holes(_league(), 99, (14, 15), teams=2)
        # hand check: team 99 has no rows -> every slot empty in both weeks (8 slots x 2 weeks = 16 rows),
        # and the lines say no players were found rather than listing 16 holes
        self.assertEqual(len(h), 16)
        self.assertIn("no players", opponent_lines(h, 99, (14, 15))[0])


class ChecklistItem4(unittest.TestCase):
    def test_opponent_lines_go_in_item_4(self):
        from src.edge import checklist
        md = checklist(None, None, None, None, None, 14, opponent_lines=["- OPP LINE"])
        body = md.split("**4. Deny")[1].split("**5.")[0]
        # hand check: the line sits inside item 4, not item 5
        self.assertIn("- OPP LINE", body)


if __name__ == "__main__":
    unittest.main()
