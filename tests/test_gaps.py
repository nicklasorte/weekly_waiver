"""Gap review fixes (reviews/red-team/2026-11-28-gaps.md): failing tests written before the code."""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _games(weeks, teams=("T1",)):
    return pd.DataFrame([dict(season=2026, game_type="REG", week=w, home_team=t, away_team="OPP")
                         for w in weeks for t in teams])


# ---------------------------------------------------------------- RT-31: Out players

class NeverDropOut(unittest.TestCase):
    def test_protected_player_is_not_the_drop(self):
        from src.playoffs import lineup_gain
        roster = pd.DataFrame(dict(name=["Q", "W", "R2", "X1", "X2", "X3", "TE", "K"],
                                   position=["QB", "RB", "RB", "WR", "WR", "WR", "TE", "RB"],
                                   team="T1", ppg=[20, 0, 10, 10, 10, 10, 5, 4]))
        cand = pd.Series(dict(name="C", position="RB", team="T1", ppg=9))
        g = _games([14])
        # hand check, W (Out) at 0: base = 20 + RB 10+4 + WR 30 + TE 5 + FLEX W 0 = 69.
        # Unprotected: drop W, add C 9: 20 + RB 10+9 + 30 + 5 + FLEX K 4 = 78 -> (+9, W).
        self.assertEqual(lineup_gain(roster, cand, g, 2026, [14]), (9.0, "W"))
        # Protected W: next cheapest is K: 20 + 19 + 30 + 5 + FLEX W 0 = 74 -> (+5, K).
        self.assertEqual(lineup_gain(roster, cand, g, 2026, [14], protected={"W"}), (5.0, "K"))


class ReturnWeights(unittest.TestCase):
    def test_weekly_multipliers(self):
        from src.playoffs import return_weights
        status = pd.Series(["OUT", "INJURY_RESERVE", "ACTIVE"], index=["W", "IR", "A"])
        w = return_weights(status, {1: 0.5, 2: 0.6}, tagged_week=13, weeks=[13, 14, 15])
        # hand check: Out W -> 0 in the tagged week, then the k = 1, 2 rates; IR -> 0; active -> 1
        self.assertEqual(w.loc["W"].tolist(), [0.0, 0.5, 0.6])
        self.assertEqual(w.loc["IR"].tolist(), [0.0, 0.0, 0.0])
        self.assertEqual(w.loc["A"].tolist(), [1.0, 1.0, 1.0])

    def test_multipliers_change_lineup_points(self):
        from src.playoffs import lineup_points_by_week
        from src.playoffs import games_by_week
        roster = pd.DataFrame(dict(name=["Q", "W"], position=["QB", "RB"], team="T1", ppg=[20, 20],
                                   avail_14=[1.0, 0.5]))
        # hand check: Week 14, W counts 20 x 0.5 = 10 -> QB 20 + RB 10 = 30
        pts = lineup_points_by_week(roster, games_by_week(_games([14]), 2026, [14]), [14])
        self.assertAlmostEqual(pts[14], 30.0)


class ReturnRateFit(unittest.TestCase):
    def test_rates_by_k(self):
        from src.gaps import return_rates
        inj = pd.DataFrame(dict(gsis_id=["a", "b"], season=2020, week=1, team="T1", position="WR",
                                report_status="Out", game_type="REG"))
        played = pd.DataFrame(dict(player_id=["a", "b", "b"], season=2020, week=[2, 3, 2]))
        games = _games([1, 2, 3]).assign(season=2020)
        r = return_rates(inj, played, games, ks=(1, 2))
        # hand check: k = 1 (week 2): a and b both played -> 1.0; k = 2 (week 3): only b -> 0.5
        self.assertEqual(r[1]["rate"], 1.0)
        self.assertEqual(r[2]["rate"], 0.5)
        self.assertEqual(r[2]["n"], 2)


# ---------------------------------------------------------------- RT-34: RB cap

class RbCapOnBoard(unittest.TestCase):
    def test_sixth_rb_forces_an_rb_drop(self):
        from src.playoffs import lineup_gain
        roster = pd.DataFrame(dict(name=["Q", "a", "b", "c", "d", "e", "x1", "x2", "x3", "t1", "t2"],
                                   position=["QB", "RB", "RB", "RB", "RB", "RB", "WR", "WR", "WR", "TE", "TE"],
                                   team="T1", ppg=[20, 10, 9, 8, 7, 6, 10, 10, 10, 3, 2]))
        cand = pd.Series(dict(name="C", position="RB", team="T1", ppg=12))
        g = _games([14])
        # hand check: base 20 + RB 10+9 + WR 30 + TE 3 + FLEX c 8 = 80. Add C 12: RB 12+10, FLEX 9 -> 84 (+4).
        # No cap: cheapest drop t2 (TE 2). Cap 5: must drop an RB; e (6) and d (7) both give +4, tie -> lower ppg e.
        self.assertEqual(lineup_gain(roster, cand, g, 2026, [14]), (4.0, "t2"))
        self.assertEqual(lineup_gain(roster, cand, g, 2026, [14], rb_cap=5), (4.0, "e"))


# ---------------------------------------------------------------- RT-33: waiver priority

class PriorityRule(unittest.TestCase):
    def test_clinched_holds_priority(self):
        from src.report import priority_rule
        # hand check: once the seed is clinched, the standing rule says hold, not "Claim now"
        self.assertIn("Hold waiver priority", priority_rule(True))
        self.assertNotIn("Claim now", priority_rule(True))
        self.assertIn("Claim now", priority_rule(False))


# ---------------------------------------------------------------- RT-39: stale inputs

class FreshFiles(unittest.TestCase):
    def test_free_agent_file_must_match_the_target_week(self):
        from src.playoffs import check_fresh
        # hand check: last completed week 12 -> target 13 -> a wk12 file is stale, a wk13 file is fresh
        with self.assertRaises(SystemExit):
            check_fresh("data/history/league/free_agents_2026_wk12.csv", 12)
        check_fresh("data/history/league/free_agents_2026_wk13.csv", 12)
        check_fresh("data/history/league/free_agents_2026_wk12.csv", 11)


# ---------------------------------------------------------------- RT-32: Sunday early/late locks

class LockAdvice(unittest.TestCase):
    def _t(self, cousins_day, cousins_time, purdy_day, purdy_time):
        return pd.DataFrame(dict(name=["Brock Purdy", "Kirk Cousins"], position="QB", proj=[18.79, 16.5],
                                 gameday=[purdy_day, cousins_day], gametime=[purdy_time, cousins_time]))

    def test_backup_locks_first(self):
        from src.edge import lock_advice
        lines = lock_advice(self._t("2026-12-10", "20:15", "2026-12-13", "16:25"))
        # hand check: Cousins (backup) locks Thursday before Purdy (starter) Sunday; break-even 16.5 / 18.79 = 0.878
        self.assertEqual(len(lines), 1)
        self.assertIn("Kirk Cousins", lines[0])
        self.assertIn("0.88", lines[0])

    def test_same_day_earlier_kickoff_counts(self):
        from src.edge import lock_advice
        # hand check: both Sunday; Cousins 13:00 locks before Purdy 16:25 -> advice; Purdy first -> none
        self.assertEqual(len(lock_advice(self._t("2026-12-27", "13:00", "2026-12-27", "16:25"))), 1)
        self.assertEqual(len(lock_advice(self._t("2026-12-27", "16:25", "2026-12-27", "13:00"))), 0)


# ---------------------------------------------------------------- #13: first game back flag

class FirstGameBack(unittest.TestCase):
    def test_flags_two_missed_team_games(self):
        from src.gaps import first_game_back
        d = pd.DataFrame(dict(season=2026, team="T1", week=[1, 4], y_week=[4, 5]))
        # hand check: row 1 -> target week 4 after team weeks 2 and 3 missed (2) -> True; row 2 -> next week -> False
        self.assertEqual(first_game_back(d, _games([1, 2, 3, 4, 5])).tolist(), [True, False])

    def test_bye_is_not_a_missed_game(self):
        from src.gaps import first_game_back
        d = pd.DataFrame(dict(season=2026, team="T1", week=[1], y_week=[4]))
        # hand check: team off in week 3 (bye) -> only week 2 missed (1) -> False
        self.assertEqual(first_game_back(d, _games([1, 2, 4])).tolist(), [False])


# ---------------------------------------------------------------- RT-36: block rule text

class BlockRule(unittest.TestCase):
    def test_item_four_states_the_block_rule(self):
        from src.edge import checklist
        md = checklist(None, None, None, None, None, 14)
        # hand check: the block rule needs a 3-point lead over the next-best option and a dead-weight drop
        self.assertIn("3 points or more", md)
        self.assertIn("dead-weight drop", md)


if __name__ == "__main__":
    unittest.main()


class ApplyFirstGameBack(unittest.TestCase):
    def test_shifts_returning_players_only(self):
        from src.gaps import apply_first_game_back
        r = pd.DataFrame(dict(name=["Purdy", "Chase"], position=["QB", "WR"], team="T1", as_of_week=[10, 13],
                              target_week=14, p_play=[0.8, 1.0], q10=[8.0, 9.0], q50=[18.0, 15.0], q90=[28.0, 25.0],
                              exp_next=[14.4, 15.0]))
        out = apply_first_game_back(r, _games(range(10, 15)), {"QB": -3.0, "other": -0.7})
        # hand check: Purdy last played Week 10, target 14 -> missed 11, 12, 13 (3) -> QB offset -3:
        # q10 5, q50 15, q90 25, exp_next 0.8 x 15 = 12.0. Chase played Week 13 -> unchanged.
        self.assertEqual(out.loc[0, ["q10", "q50", "q90"]].tolist(), [5.0, 15.0, 25.0])
        self.assertAlmostEqual(out.loc[0, "exp_next"], 12.0)
        self.assertEqual(out.loc[1, ["q10", "q50", "q90", "exp_next"]].tolist(), [9.0, 15.0, 25.0, 15.0])
        self.assertTrue(bool(out.loc[0, "first_game_back"]))
