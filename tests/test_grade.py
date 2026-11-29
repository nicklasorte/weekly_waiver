"""Tests for the decision grader (src/grade.py), committed before the code.

Every expected value is worked by hand in the comment beside it. The fixtures are small synthetic
league files; one of them has a week still in progress (a game with no final score) and one player
with no ESPN projection, the two states the live files can be in.

Run:  python -m unittest discover -s tests
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.grade import (
    LeagueData,
    claim_grades,
    completed_through,
    grade_week,
    lineup_grade,
    season_summary,
)

# ESPN codes: pos_id 1 QB, 2 RB, 3 WR, 4 TE, 5 K, 16 D/ST. Slots: 0 QB, 2 RB, 4 WR, 6 TE, 23 FLEX,
# 17 K, 16 D/ST, 20 bench, 21 IR.
NAN = np.nan


def _team_week(season=2030, week=1, team=7) -> pd.DataFrame:
    rows = [  # name, espn id, pos_id, slot, proj, pts
        ("QB A", 1, 1, 0, 20.0, 15.0),
        ("QB B", 2, 1, 20, 16.0, 25.0),
        ("RB C", 3, 2, 2, 15.0, 10.0),
        ("RB D", 4, 2, 2, 12.0, 6.0),
        ("RB E", 5, 2, 20, 14.0, 20.0),
        ("WR F", 6, 3, 4, 18.0, 12.0),
        ("WR G", 7, 3, 4, 14.0, 9.0),
        ("WR H", 8, 3, 4, 10.0, 7.0),
        ("WR I", 9, 3, 20, 9.0, 2.0),
        ("TE J", 10, 4, 6, 8.0, 5.0),
        ("TE L", 11, 4, 20, NAN, 11.0),  # no ESPN projection
        ("WR M", 12, 3, 23, 7.0, 4.0),
        ("K N", 13, 5, 17, 8.0, 10.0),
        ("DST O", 14, 16, 16, 6.0, 3.0),
        ("DST P", 15, 16, 20, 7.0, NAN),  # no game: no points recorded
    ]
    df = pd.DataFrame(rows, columns=["name", "espn_player_id", "pos_id", "lineup_slot_id", "proj", "pts"])
    df["season"], df["scoring_period"], df["team_id"] = season, week, team
    df["injury_status"] = "ACTIVE"
    return df


class LineupGradeTest(unittest.TestCase):
    def setUp(self) -> None:
        self.g = lineup_grade(_team_week())

    def test_totals(self) -> None:
        # actual starters: A15 + C10 + D6 + F12 + G9 + H7 + J5 + M4 + N10 + O3 = 81
        self.assertAlmostEqual(self.g["actual"], 81.0)
        # ESPN order: QB A15; RB C(15) E(14) = 30; WR F G H = 28; TE J(8) over L(no proj) = 5;
        # FLEX best remaining projection D(12) = 6; K N 10; D/ST P(7) over O(6), no game = 0 -> 94
        self.assertAlmostEqual(self.g["espn"], 94.0)
        # hindsight: QB B25; RB E20 C10; WR F G H 28; TE L11; FLEX D6 (over J5, M4, I2); K10; D/ST O3 -> 113
        self.assertAlmostEqual(self.g["best"], 113.0)
        self.assertAlmostEqual(self.g["actual_minus_espn"], -13.0)  # 81 - 94
        self.assertAlmostEqual(self.g["best_minus_actual"], 32.0)  # 113 - 81

    def test_slot_attribution_sums_to_total(self) -> None:
        s = self.g["slots"]
        # actual by slot: QB15 RB16 WR28 TE5 FLEX4 K10 DST3; ESPN: QB15 RB30 WR28 TE5 FLEX6 K10 DST0
        self.assertAlmostEqual(s["RB"]["vs_espn"], -14.0)  # 16 - 30
        self.assertAlmostEqual(s["FLEX"]["vs_espn"], -2.0)  # 4 - 6
        self.assertAlmostEqual(s["DST"]["vs_espn"], 3.0)  # 3 - 0
        self.assertAlmostEqual(s["QB"]["vs_espn"], 0.0)
        self.assertAlmostEqual(sum(v["vs_espn"] for v in s.values()), -13.0)
        # vs hindsight: QB 25-15=10, RB 30-16=14, TE 11-5=6, FLEX 6-4=2; others 0 -> 32
        self.assertAlmostEqual(s["QB"]["vs_best"], -10.0)
        self.assertAlmostEqual(s["TE"]["vs_best"], -6.0)
        self.assertAlmostEqual(sum(v["vs_best"] for v in s.values()), -32.0)

    def test_costs_name_the_players(self) -> None:
        costs = {c["slot"]: c for c in self.g["costs"]}
        # only slots that lost points to the ESPN order are listed: RB (-14) and FLEX (-2), worst first
        self.assertEqual([c["slot"] for c in self.g["costs"]], ["RB", "FLEX"])
        self.assertIn("RB D", costs["RB"]["started"])
        self.assertIn("RB E", costs["RB"]["espn"])

    def test_missing_projection_counted(self) -> None:
        # TE L has no projection: ranked below every projected player, counted, still eligible in hindsight
        self.assertEqual(self.g["n_missing_proj"], 1)
        self.assertEqual(self.g["missing_proj"], ["TE L"])

    def test_deviated(self) -> None:
        self.assertTrue(self.g["deviated"])  # the starters differ from ESPN's (D/E, M/D, O/P)

    def test_rb_in_flex_slot_is_not_a_slot_loss(self) -> None:
        df = _team_week()
        df.loc[df.name == "RB C", "lineup_slot_id"] = 23  # C (proj 15) in FLEX; D and E in the RB slots
        df.loc[df.name == "RB E", "lineup_slot_id"] = 2
        df.loc[df.name == "WR M", "lineup_slot_id"] = 20
        df.loc[df.name == "DST P", "proj"] = 5.0  # ESPN order now starts O (6)
        g = lineup_grade(df)
        # starters A C D E F G H J N O = ESPN's set. By raw slot, RB would be D6 + E20 = 26 vs ESPN's C10 + E20 = 30
        # (-4) and FLEX C10 vs D6 (+4); arranged by projection (RB C15, E14; FLEX D12) every slot matches -> 0
        self.assertFalse(g["deviated"])
        self.assertAlmostEqual(g["actual"], 97.0)  # A15 C10 D6 E20 F12 G9 H7 J5 N10 O3
        self.assertAlmostEqual(g["espn"], 97.0)
        for v in g["slots"].values():
            self.assertAlmostEqual(v["vs_espn"], 0.0)

    def test_week_without_projections_is_not_compared_to_espn(self) -> None:
        df = _team_week()
        df.loc[~df["lineup_slot_id"].isin([20, 21]), "proj"] = 0.0  # 2023 Week 1: ESPN's file has 0 for most starters
        g = lineup_grade(df)
        # 10 of 10 starters projected 0 (more than half) -> the ESPN order is a tie-break, not a projection
        self.assertFalse(g["espn_valid"])
        self.assertTrue(lineup_grade(_team_week())["espn_valid"])  # base fixture: 0 of 10 starters at 0

    def test_tie_goes_to_the_starter(self) -> None:
        df = _team_week()
        # make the ESPN order match the actual lineup except RB: D and E both projected 13, D started
        df.loc[df.name == "RB E", "proj"] = 13.0
        df.loc[df.name == "RB D", "proj"] = 13.0
        df.loc[df.name == "DST P", "proj"] = 5.0
        df.loc[df.name == "WR H", "proj"] = 14.5  # WR order F 18, H 14.5, G 14 -> the three started WRs
        df.loc[df.name == "WR M", "proj"] = 13.5  # M takes FLEX on projection
        g = lineup_grade(df)
        # RB: C15 then a tie at 13 between D (started) and E (bench) -> D; FLEX: M 13.5 over E 13 -> same as actual
        self.assertFalse(g["deviated"])
        self.assertAlmostEqual(g["actual_minus_espn"], 0.0)


def _games(season=2030, final_through=3, weeks=4) -> pd.DataFrame:
    rows = []
    for w in range(1, weeks + 1):
        for h, a in (("AAA", "BBB"), ("CCC", "DDD")):
            rows.append(dict(season=season, game_type="REG", week=w, home_team=h, away_team=a,
                             home_score=21.0 if w <= final_through else NAN, away_score=17.0 if w <= final_through else NAN))
    g = pd.DataFrame(rows)
    # week final_through + 1 is in progress: one game final, one not
    g.loc[(g.week == final_through + 1) & (g.home_team == "AAA"), ["home_score", "away_score"]] = [24.0, 10.0]
    return g


def _data() -> LeagueData:
    tw1 = _team_week(week=1)
    tw2 = _team_week(week=2)
    tw3 = _team_week(week=3)
    # add/drop fixture: team 7 adds RB 101 in week 1 (drops RB 102); adds K 501 in week 2 (drops K 502)
    extra = pd.DataFrame([
        dict(name="Add Guy", espn_player_id=101, pos_id=2, lineup_slot_id=2, proj=9.0, pts=8.0, scoring_period=1),
        dict(name="Add Guy", espn_player_id=101, pos_id=2, lineup_slot_id=20, proj=9.0, pts=12.0, scoring_period=2),
        dict(name="Add Guy", espn_player_id=101, pos_id=2, lineup_slot_id=20, proj=9.0, pts=NAN, scoring_period=3),
        dict(name="K Add", espn_player_id=501, pos_id=5, lineup_slot_id=20, proj=7.0, pts=7.0, scoring_period=2),
    ]).assign(season=2030, team_id=7, injury_status="ACTIVE")
    rp = pd.concat([tw1, tw2, tw3, extra], ignore_index=True)
    # Add Guy starts at RB in week 1 for the claim test (so week 1 has three RB starters and isn't used for
    # lineup grades); he's on the bench in weeks 2 and 3
    tx = pd.DataFrame([
        dict(season=2030, scoring_period=1, tx_type="WAIVER", status="EXECUTED", team_id=7, item_type="ADD", espn_player_id=101, tx_id="t1"),
        dict(season=2030, scoring_period=1, tx_type="WAIVER", status="EXECUTED", team_id=7, item_type="DROP", espn_player_id=102, tx_id="t1"),
        dict(season=2030, scoring_period=1, tx_type="WAIVER", status="FAILED_ROSTERLIMIT", team_id=7, item_type="ADD", espn_player_id=999, tx_id="t9"),
        dict(season=2030, scoring_period=1, tx_type="FREEAGENT", status="EXECUTED", team_id=3, item_type="ADD", espn_player_id=301, tx_id="t3"),
        dict(season=2030, scoring_period=2, tx_type="FREEAGENT", status="EXECUTED", team_id=7, item_type="ADD", espn_player_id=501, tx_id="t5"),
        dict(season=2030, scoring_period=2, tx_type="FREEAGENT", status="EXECUTED", team_id=7, item_type="DROP", espn_player_id=502, tx_id="t5"),
    ])
    # rosters by week (who is rostered anywhere): team 3 holds 301; team 7 holds 101 from week 1
    rw = pd.DataFrame([dict(season=2030, scoring_period=w, team_id=t, espn_player_id=i, lineup_slot_id=20)
                       for w in (1, 2, 3) for t, i in ((3, 301), (7, 101))])
    # nflverse points (league scoring) for skill players: G102 dropped RB scores 5 in week 1, nothing after;
    # G201 unrostered RB scores 9 and 9; G301 (rostered by team 3) scores 30s; G401 is a WR (other position)
    panel = pd.DataFrame([
        dict(player_id="G101", position="RB", season=2030, week=1, pts=8.0),
        dict(player_id="G101", position="RB", season=2030, week=2, pts=12.0),
        dict(player_id="G102", position="RB", season=2030, week=1, pts=5.0),
        dict(player_id="G201", position="RB", season=2030, week=1, pts=9.0),
        dict(player_id="G201", position="RB", season=2030, week=2, pts=9.0),
        dict(player_id="G301", position="RB", season=2030, week=1, pts=30.0),
        dict(player_id="G301", position="RB", season=2030, week=2, pts=30.0),
        dict(player_id="G401", position="WR", season=2030, week=1, pts=40.0),
    ])
    idmap = pd.DataFrame(dict(espn_player_id=[101, 102, 201, 301, 401], player_id=["G101", "G102", "G201", "G301", "G401"],
                              name=["Add Guy", "Drop Guy", "FA Guy", "Team3 Guy", "WR Guy"],
                              position=["RB", "RB", "RB", "RB", "WR"]))
    return LeagueData(roster_points=rp, transactions=tx, rosters_weekly=rw, panel=panel, idmap=idmap)


class CompletedThroughTest(unittest.TestCase):
    def test_week_in_progress_is_not_complete(self) -> None:
        panel = pd.DataFrame(dict(season=2030, week=[1, 2, 3, 4]))  # stats already have a week-4 row
        # week 4 has one game without a final score -> last completed week is 3
        self.assertEqual(completed_through(panel, _games(), 2030), 3)


class ClaimGradeTest(unittest.TestCase):
    def test_add_vs_drop_vs_best_free_agent(self) -> None:
        c = claim_grades(_data(), 2030, 1, 7, last_complete=2, horizon=4)
        self.assertEqual(len(c), 1)  # the failed claim and team 3's add are ignored
        r = c.iloc[0]
        self.assertEqual(r["added"], "Add Guy")
        self.assertEqual(r["dropped"], "Drop Guy")
        self.assertEqual((r["first_week"], r["last_week"], r["n_weeks"]), (1, 2, 2))  # weeks 1-2; week 3 not complete
        self.assertTrue(r["partial"])  # 2 of 4 horizon weeks complete
        self.assertAlmostEqual(r["add_pts"], 20.0)  # 8 + 12
        self.assertAlmostEqual(r["add_started_pts"], 8.0)  # started in week 1 only
        self.assertAlmostEqual(r["drop_pts"], 5.0)  # 5 in week 1, no row in week 2 -> 0
        self.assertAlmostEqual(r["add_minus_drop"], 15.0)
        # best unrostered RB over weeks 1-2: G201 9 + 9 = 18 (G301 is rostered, G401 is a WR)
        self.assertEqual(r["best_fa"], "FA Guy")
        self.assertAlmostEqual(r["best_fa_pts"], 18.0)
        self.assertAlmostEqual(r["add_minus_best_fa"], 2.0)  # 20 - 18

    def test_kicker_has_no_free_agent_data(self) -> None:
        c = claim_grades(_data(), 2030, 2, 7, last_complete=2, horizon=4)
        r = c.iloc[0]
        self.assertAlmostEqual(r["add_pts"], 7.0)
        self.assertTrue(np.isnan(r["drop_pts"]))  # the dropped K isn't on any roster afterward: no points on file
        self.assertTrue(np.isnan(r["best_fa_pts"]))
        self.assertIn("no free-agent data", r["note"])

    def test_no_adds(self) -> None:
        self.assertEqual(len(claim_grades(_data(), 2030, 3, 7, last_complete=3)), 0)


class GradeWeekTest(unittest.TestCase):
    def test_in_progress_week_is_not_graded(self) -> None:
        g = grade_week(_data(), 2030, 3, 7, last_complete=2)
        self.assertEqual(g["status"], "in_progress")
        self.assertIsNone(g["lineup"])

    def test_week_not_on_file(self) -> None:
        g = grade_week(_data(), 2030, 9, 7, last_complete=9)
        self.assertEqual(g["status"], "no_data")

    def test_complete_week(self) -> None:
        g = grade_week(_data(), 2030, 2, 7, last_complete=3)
        self.assertEqual(g["status"], "graded")
        # week 2 = the base team-week plus two bench players: Add Guy (RB, projected 9, scored 12) and K Add
        # (projected 7, scored 7). Actual starters unchanged -> 81. ESPN: Add Guy's 9 is under D's 12 for FLEX
        # and K Add's 7 under N's 8 -> 94 unchanged
        self.assertAlmostEqual(g["lineup"]["actual"], 81.0)
        self.assertAlmostEqual(g["lineup"]["espn"], 94.0)
        self.assertEqual(len(g["claims"]), 1)  # the K add


class SeasonSummaryTest(unittest.TestCase):
    def test_summary(self) -> None:
        w = pd.DataFrame(dict(week=[1, 2, 3], status=["graded", "graded", "in_progress"],
                              actual=[100.0, 90.0, NAN], espn=[104.0, 90.0, NAN], best=[120.0, 95.0, NAN],
                              deviated=[True, False, NAN], n_adds=[1, 0, 0], add_minus_drop=[6.0, 0.0, 0.0]))
        s = season_summary(w)
        self.assertEqual(s["weeks_graded"], 2)  # the in-progress week is left out
        w2 = w.assign(espn_valid=[True, False, NAN])
        # week 2 has no usable projections: left out of the ESPN numbers (-4 over 1 week), kept for hindsight
        self.assertAlmostEqual(season_summary(w2)["actual_minus_espn_per_week"], -4.0)
        self.assertAlmostEqual(season_summary(w2)["best_minus_actual_per_week"], 12.5)
        self.assertEqual(season_summary(w2)["weeks_espn"], 1)
        self.assertAlmostEqual(s["actual_minus_espn_total"], -4.0)  # (100-104) + (90-90)
        self.assertAlmostEqual(s["actual_minus_espn_per_week"], -2.0)
        self.assertAlmostEqual(s["best_minus_actual_per_week"], 12.5)  # (20 + 5) / 2
        self.assertEqual(s["weeks_deviated"], 1)
        self.assertAlmostEqual(s["deviated_actual_minus_espn_per_week"], -4.0)
        self.assertEqual(s["adds"], 1)
        self.assertAlmostEqual(s["add_minus_drop_total"], 6.0)


if __name__ == "__main__":
    unittest.main()
