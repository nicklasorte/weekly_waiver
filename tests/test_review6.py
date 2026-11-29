"""Red team review 2026-11-28 (reviews/red-team/2026-11-28-framework.md): failing tests for its findings.

The first six classes are the reviewer's tests (RT-18, RT-30, RT-27, RT-22, RT-30), moved into the repo.
The rest cover mutants the suite missed (RT-26) and the other fixes (RT-17, RT-19, RT-20, RT-21, RT-23).
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.availability import features_for  # noqa: E402
from src.trades import effective_proj, search  # noqa: E402


def two_teams(me=1):
    a = dict(team=[me] * 9, player=["q1", "r1", "r2", "w1", "w2", "w3", "w4", "t1", "rx"],
             pos=["QB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "RB"], proj=[20, 15, 14, 14, 13, 12, 11, 2, 5])
    b = dict(team=[2] * 9, player=["q2", "s1", "s2", "v1", "v2", "v3", "u1", "u2", "s3"],
             pos=["QB", "RB", "RB", "WR", "WR", "WR", "TE", "TE", "RB"], proj=[20, 15, 14, 8, 7, 6, 12, 11, 10])
    r = pd.concat([pd.DataFrame(a), pd.DataFrame(b)], ignore_index=True)
    r["spread"] = 0.1
    return r
# Reference values for two_teams (worked by hand, see tests/test_review5.py):
#   my base lineup 101 = QB 20 + RB 15+14 + WR 14+13+12 + TE 2 + FLEX w4 11
#   trade w3 -> u1 (one week): me 104 (+3), them 93 -> 97 (+4)


def _inj():
    return pd.DataFrame(columns=["player_id", "season", "week", "report_status", "practice_status"])


# ---------------------------------------------------------------- reviewer tests

class GamesAheadOfFrame(unittest.TestCase):
    def test_gap_zero_when_stats_lag_scores(self):
        # Week 12 has final scores, but the stats frame stops at Week 11. Target 13.
        # Hand check: nothing says he missed Week 12 -> gap 0, or the call raises.
        games = pd.DataFrame(dict(game_type="REG", season=2026, week=[10, 11, 12, 13], home_team="AAA",
                                  away_team="BBB", home_score=[20.0, 20.0, 20.0, None]))
        d = pd.DataFrame(dict(season=2026, week=[10, 11], player_id="p", position="WR", team="AAA",
                              g=[10, 11], snap=0.8, u3_snap=0.8, us_snap=0.8))
        try:
            f = features_for(d, games, _inj(), 2026, 13, ["p"])
        except ValueError:
            return
        self.assertEqual(int(f["gap"].iloc[0]), 0)

    def test_gap_zero_in_partial_week(self):
        # 1 of 2 Week 12 games final; this player's team (CCC) plays later. Hand check: gap 0, or raise.
        games = pd.DataFrame(dict(game_type="REG", season=2026, week=[11, 11, 12, 12, 13, 13],
                                  home_team=["AAA", "CCC", "AAA", "CCC", "AAA", "CCC"],
                                  away_team=["BBB", "DDD", "BBB", "DDD", "BBB", "DDD"],
                                  home_score=[20.0, 20.0, 20.0, None, None, None]))
        d = pd.DataFrame(dict(season=2026, week=[11], player_id="p", position="WR", team="CCC",
                              g=[11], snap=0.8, u3_snap=0.8, us_snap=0.8))
        try:
            f = features_for(d, games, _inj(), 2026, 13, ["p"])
        except ValueError:
            return
        self.assertEqual(int(f["gap"].iloc[0]), 0)


class StatusSpellings(unittest.TestCase):
    def test_other_spellings_zero(self):
        r = pd.DataFrame(dict(proj=[10.0] * 6, injury_status=["IR", "Injured Reserve", "Suspended", " OUT", "out",
                                                               "SUSPENSION"]))
        # hand check: all six mean the player can't play -> all 0
        self.assertEqual(effective_proj(r).tolist(), [0.0] * 6)


class CaseTypo(unittest.TestCase):
    def test_unknown_case_name_is_an_error(self):
        # "W3" is not a player (w3 is); a silent no-op would pass "every case".
        with self.assertRaises((KeyError, ValueError)):
            search(two_teams(), me=1, weeks=1, max_size=1, scenarios=[{}, {"W3": 30.0}])


class ByeWeek(unittest.TestCase):
    def test_bye_in_window_reduces_gain(self):
        r = two_teams()
        r["bye_weeks"] = [()] * len(r)
        r.at[int(r.index[r["player"] == "u1"][0]), "bye_weeks"] = (14,)
        t = search(r, me=1, weeks=[14, 15, 16, 17], max_size=1)
        row = t[(t["give"] == "w3") & (t["get"] == "u1")]
        # hand check: +3 a week in Weeks 15-17 = +9. Week 14 (u1 on bye): WR 14+13+11, TE t1 2, FLEX rx 5
        # -> 20+29+38+2+5 = 94 against 101 -> -7. Total +2.
        self.assertTrue(row.empty or abs(float(row["my_gain"].iloc[0]) - 2.0) < 0.05, row)


class KeepersPath(unittest.TestCase):
    def test_keeper_flag_from_other_cwd(self):
        r = two_teams(me=7)
        r.loc[r["player"] == "w3", "player"] = "Emmett Johnson"
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r.csv"
            r.to_csv(p, index=False)
            env = dict(os.environ, PYTHONPATH=str(ROOT))
            out = subprocess.run([sys.executable, "-m", "src.trades", "--rosters", str(p), "--me", "7", "--weeks", "1"],
                                 cwd=tmp, env=env, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if "Emmett Johnson" in l and "u1" in l]
        # hand check: keepers_v2.json keeps Emmett Johnson -> gives_keeper True on that row
        self.assertTrue(line and "True" in line[0].split()[-1], out.stdout + out.stderr)


# ---------------------------------------------------------------- missed mutants (RT-26)

class PartnerEveryCase(unittest.TestCase):
    def test_partner_must_not_lose_in_any_case(self):
        # Hand check, case {u2: 0}: their base = 20 + 29 + 21 + TE u1 12 + FLEX s3 10 = 92;
        # after w3 -> u1: WR 12+8+7, TE u2 0, FLEX s3 10 = 86 -> -6. So the trade isn't listed.
        t = search(two_teams(), me=1, weeks=1, max_size=1, scenarios=[{}, {"u2": 0.0}])
        self.assertFalse(((t["give"] == "w3") & (t["get"] == "u1")).any())


class StrictNoise(unittest.TestCase):
    def test_gain_equal_to_noise_is_not_listed(self):
        r = two_teams()
        r.loc[r["player"] == "w3", "spread"] = 3.0
        r.loc[r["player"] == "u1", "spread"] = 0.0
        # hand check: gain +3.0 exactly; noise sqrt(9 + 0) x 1 week = 3.0 -> not strictly greater -> not listed
        t = search(r, me=1, weeks=1, max_size=1)
        self.assertFalse(((t["give"] == "w3") & (t["get"] == "u1")).any())


class MinGainValue(unittest.TestCase):
    def test_min_gain_is_the_worst_case(self):
        # Hand check, case {t1: 4}: base = 20+29+39+4+FLEX w4 11 = 103; after = 20+29+38+TE 12+FLEX rx 5 = 104
        # -> +1. As given +3. So my_gain 3.0, min_gain 1.0; their side unchanged (+4) in both.
        t = search(two_teams(), me=1, weeks=1, max_size=1, scenarios=[{}, {"t1": 4.0}])
        row = t[(t["give"] == "w3") & (t["get"] == "u1")].iloc[0]
        self.assertAlmostEqual(row["my_gain"], 3.0, places=1)
        self.assertAlmostEqual(row["min_gain"], 1.0, places=1)


class GuardBoundary(unittest.TestCase):
    def test_two_weeks_past_the_data_raises(self):
        games = pd.DataFrame(dict(game_type="REG", season=2026, week=[10, 11, 12, 13], home_team="AAA",
                                  away_team="BBB"))
        d = pd.DataFrame(dict(season=2026, week=[10, 11], player_id="p", position="WR", team="AAA",
                              g=[10, 11], snap=0.8, u3_snap=0.8, us_snap=0.8))
        # hand check: last completed 11 -> target 12 allowed, target 13 (= last + 2) raises
        features_for(d, games, _inj(), 2026, 12, ["p"])
        with self.assertRaises(ValueError):
            features_for(d, games, _inj(), 2026, 13, ["p"])


# ---------------------------------------------------------------- RT-17: ESPN view

class EspnView(unittest.TestCase):
    def test_my_side_must_clear_on_espn_too(self):
        r = two_teams()
        r["proj_espn"] = r["proj"]
        r.loc[r["player"] == "u1", "proj_espn"] = 4.0
        # hand check, ESPN view: after w3 -> u1, TE u1 4 -> 20+29+38+4+5 = 96 against 101 -> -5 -> not listed
        t = search(r, me=1, weeks=1, max_size=1)
        self.assertFalse(((t["give"] == "w3") & (t["get"] == "u1")).any())
        self.assertTrue(((search(two_teams(), me=1, weeks=1, max_size=1)["give"] == "w3")).any())

    def test_partner_judged_on_espn(self):
        r = two_teams()
        r["proj_espn"] = r["proj"]
        r.loc[r["player"] == "w3", "proj_espn"] = 0.0
        # hand check, ESPN view: my base 20+29+WR 14+13+11+2+FLEX rx 5 = 94, after 104 -> +10 (passes);
        # their base 93, after: WR 8+7+6, TE u2 11, FLEX s3 10 = 91 -> -2 -> not listed
        t = search(r, me=1, weeks=1, max_size=1)
        self.assertFalse(((t["give"] == "w3") & (t["get"] == "u1")).any())

    def test_reports_espn_columns(self):
        t = search(two_teams(), me=1, weeks=1, max_size=1)
        for c in ("my_gain_espn", "their_gain_espn"):
            self.assertIn(c, t.columns)


# ---------------------------------------------------------------- RT-19: keepers

class NearKeepers(unittest.TestCase):
    def test_flags_players_near_the_cutoff(self):
        from src.trades import keeper_flags
        recs = [dict(player="A", p_surplus=0.72, keep=True), dict(player="B", p_surplus=0.695, keep=False),
                dict(player="C", p_surplus=0.64, keep=False)]
        # hand check: cutoff 0.70, margin 0.05 -> flag p >= 0.65 or keep -> A, B
        self.assertEqual(keeper_flags(recs), {"A", "B"})

    def test_keeper_value_counts_top_three(self):
        from src.trades import keeper_change
        mine = pd.Series([0.0, 10.0, 3.0, 5.0], index=["a", "g", "h", "i"])
        incoming = pd.Series([1.0], index=["x"])
        # hand check: before top 3 = 10+5+3 = 18; give g, get x: top 3 = 5+3+1 = 9 -> -9
        self.assertAlmostEqual(keeper_change(mine, ["g"], incoming, k=3), -9.0)


# ---------------------------------------------------------------- RT-21, RT-23, RT-20: edge checklist

class Clinch(unittest.TestCase):
    def test_seed_clinched(self):
        from src.edge import seed_clinched
        # me 10 wins; best rival 7 wins with 2 games left -> 9 < 10 -> clinched
        self.assertTrue(seed_clinched({7: 10, 2: 7, 11: 7}, {7: 2, 2: 2, 11: 2}, me=7))
        # a rival at 8 with 2 left can reach 10 (tie) -> not clinched
        self.assertFalse(seed_clinched({7: 10, 2: 8}, {7: 2, 2: 2}, me=7))


class LockTable(unittest.TestCase):
    def test_orders_by_kickoff(self):
        from src.edge import kickoff_table
        games = pd.DataFrame(dict(season=2026, game_type="REG", week=14,
                                  gameday=["2026-12-13", "2026-12-10"], weekday=["Sunday", "Thursday"],
                                  gametime=["16:25", "20:15"], home_team=["SF", "NE"], away_team=["SEA", "MIN"]))
        roster = pd.DataFrame(dict(name=["Purdy", "Cousins"], team=["SF", "MIN"]))
        t = kickoff_table(games, 2026, 14, roster)
        # hand check: Cousins (MIN, Thursday Dec 10) locks before Purdy (SF, Sunday Dec 13)
        self.assertEqual(t["name"].tolist(), ["Cousins", "Purdy"])
        self.assertEqual(t["weekday"].tolist(), ["Thursday", "Sunday"])


class ByeNotInjury(unittest.TestCase):
    def test_bye_listed_apart_from_might_sit(self):
        from src.edge import checklist
        ranges = pd.DataFrame(dict(name=["Hall", "Chase"], position=["RB", "WR"], team=["NYJ", "CIN"], p_play=[0.0, 0.5],
                                   practice_status=[None, None], team_plays=[False, True]))
        md = checklist(ranges, None, None, None, None, 13)
        line = [l for l in md.splitlines() if l.startswith("- Might sit")][0]
        # hand check: Hall's 0.0 is a bye, not a risk -> only Chase under "Might sit"; Hall on a bye line
        self.assertNotIn("Hall", line)
        self.assertIn("Chase", line)
        self.assertTrue(any(l.startswith("- On bye") and "Hall" in l for l in md.splitlines()))

    def test_insurance_skips_byes(self):
        from src.playoffs import risk_weighted
        ins = pd.DataFrame(dict(starter=["Hall", "Chase"], weighted_loss=[40.0, 30.0], p_play_next=[0.0, 0.5],
                                team_plays=[False, True]))
        out = risk_weighted(ins)
        # hand check: Hall on bye -> risk not computed (NaN), sorted last; Chase (1-0.5) x 30 = 15.0 first
        self.assertEqual(out["starter"].tolist(), ["Chase", "Hall"])
        self.assertAlmostEqual(out["risk_weighted_loss"].iloc[0], 15.0)
        self.assertTrue(pd.isna(out["risk_weighted_loss"].iloc[1]))


if __name__ == "__main__":
    unittest.main()


# ---------------------------------------------------------------- RT-12, RT-13 (review 5, still open)

class SnapshotAsOf(unittest.TestCase):
    def test_naive_time_seconds_format_and_rotowire(self):
        import src.sleeper_snapshot as ss
        import src.snapshot as sn
        with tempfile.TemporaryDirectory() as tmp:
            old = (sn.SNAP, ss.SNAP)
            sn.SNAP, ss.SNAP = Path(tmp) / "snap", Path(tmp) / "sleeper"
            try:
                d = sn.SNAP / "lines" / "2026_wk14"
                d.mkdir(parents=True)
                pd.DataFrame(dict(v=[1])).to_csv(d / "20261130T1200Z.csv", index=False)     # minute format (old)
                pd.DataFrame(dict(v=[2])).to_csv(d / "20261201T120030Z.csv", index=False)   # seconds format (new)
                ss.SNAP.mkdir(parents=True)
                pd.DataFrame(dict(v=[3])).to_csv(ss.SNAP / "2026_wk14_20261130T1200Z.csv", index=False)
                # hand check: a time with no zone is read as UTC; Dec 1 00:00 is after only the Nov 30 file -> v 1
                self.assertEqual(int(sn.as_of("lines", 2026, 14, "2026-12-01T00:00")["v"].iloc[0]), 1)
                # Dec 2 is after both -> the later one (seconds format) -> v 2
                self.assertEqual(int(sn.as_of("lines", 2026, 14, "2026-12-02T00:00Z")["v"].iloc[0]), 2)
                # RotoWire snapshots live in the Sleeper folder -> v 3
                self.assertEqual(int(sn.as_of("rotowire", 2026, 14, "2026-12-01T00:00Z")["v"].iloc[0]), 3)
            finally:
                sn.SNAP, ss.SNAP = old


class DstChangeEmptyWeek(unittest.TestCase):
    def test_empty_week_is_not_two_changes(self):
        from src.profiles import dst_changes
        wk = pd.DataFrame(dict(team_id=1, season=2025, week=[1, 2, 3, 4, 5], dst=[10, 10, None, 10, 20]))
        # hand check: week 1 has no prior (NaN); week 2 same (0); week 3 no D/ST (NaN); week 4 same as the last
        # unit seen, 10 (0); week 5 changed (1) -> [NaN, 0, NaN, 0, 1]
        got = dst_changes(wk).tolist()
        self.assertTrue(pd.isna(got[0]) and pd.isna(got[2]))
        self.assertEqual([got[1], got[3], got[4]], [0.0, 0.0, 1.0])


class SearchUsesTopThreeKeepers(unittest.TestCase):
    def test_keeper_change_in_search(self):
        r = two_teams()
        r["keeper"] = 0.0
        for name, v in (("w3", 10.0), ("w1", 5.0), ("w2", 3.0), ("w4", 1.0)):
            r.loc[r["player"] == name, "keeper"] = v
        row = search(r, me=1, weeks=1, max_size=1).query("give == 'w3' and get == 'u1'").iloc[0]
        # hand check: best three before 10+5+3 = 18; give w3 (u1 brings 0): 5+3+1 = 9 -> -9 (best one only: -5)
        self.assertAlmostEqual(row["keeper_change"], -9.0)


class WeeklyEspn(unittest.TestCase):
    def test_per_week_espn_columns(self):
        r = two_teams()
        r["proj_espn_w14"], r["proj_espn_w15"] = r["proj"], r["proj"]
        r.loc[r["player"] == "u1", "proj_espn_w14"] = 4.0
        # hand check, ESPN view: Week 14 u1 at 4 -> 96 against 101 (-5); Week 15 as ours (+3) -> -2: not listed
        t = search(r, me=1, weeks=[14, 15], max_size=1)
        self.assertFalse(((t["give"] == "w3") & (t["get"] == "u1")).any())
        r.loc[r["player"] == "u1", "proj_espn_w14"] = 12.0
        # hand check: both weeks +3 on ESPN's view -> my_gain_espn +6.0
        row = search(r, me=1, weeks=[14, 15], max_size=1).query("give == 'w3' and get == 'u1'").iloc[0]
        self.assertAlmostEqual(row["my_gain_espn"], 6.0)


class QCalibCombine(unittest.TestCase):
    def test_keeps_the_row_that_has_a_prediction(self):
        from src.q_calib import combine_rows
        main = pd.DataFrame(dict(player_id=["p", "q"], season=[2022, 2023], week=[1, 1], t=[2, 2],
                                 p_model=[None, 0.7]))
        repl = pd.DataFrame(dict(player_id=["p", "q"], season=[2022, 2023], week=[1, 1], t=[2, 2],
                                 p_model=[0.5, 0.6]))
        out = combine_rows([main, repl]).set_index("player_id")["p_model"]
        # hand check: p (2022) has no prediction in the main frame (its warm-up season) -> keep the
        # replication row, 0.5; q has both -> keep the main frame's, 0.7 (RT-11)
        self.assertEqual(out.to_dict(), {"p": 0.5, "q": 0.7})


class ExternalPaths(unittest.TestCase):
    def test_env_override_and_clear_error(self):
        env = dict(os.environ, WW_EXTERNAL="/nonexistent/src", WW_DP="/nonexistent/dp", PYTHONPATH=str(ROOT))
        code = ("from src import paths\n"
                "print(paths.EXTERNAL, paths.DP)\n"
                "try:\n    paths.require(paths.DP / 'fpecr.parquet')\n"
                "except FileNotFoundError as e:\n    print('ERR', e)\n")
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True).stdout
        # hand check: the env vars move both folders; a missing file names the folder setting to fix
        self.assertIn("/nonexistent/src /nonexistent/dp", out)
        self.assertIn("ERR", out)
        self.assertIn("WW_DP", out)

    def test_pyarrow_pinned(self):
        req = (ROOT / "requirements.txt").read_text()
        # hand check: src/draft.py and src/xfp.py call read_parquet, which needs pyarrow
        self.assertIn("pyarrow==", req)


# ---------------------------------------------------------------- RT-26: the rest of the missed mutants

def cap_teams():
    # me: QB 20, RB a 10 b 9, WR x1-x3 10, TE t 2 and t2 8
    # them: QB 20, RB c 15 d 14 e 13 f 12 (four RBs), WR y1-y3 10 and y4 9, TE u 3
    a = dict(team=1, player=["qa", "a", "b", "x1", "x2", "x3", "t", "t2"],
             pos=["QB", "RB", "RB", "WR", "WR", "WR", "TE", "TE"], proj=[20, 10, 9, 10, 10, 10, 2, 8])
    b = dict(team=2, player=["qb", "c", "d", "e", "f", "y1", "y2", "y3", "y4", "u"],
             pos=["QB", "RB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE"], proj=[20, 15, 14, 13, 12, 10, 10, 10, 9, 3])
    r = pd.concat([pd.DataFrame(a), pd.DataFrame(b)], ignore_index=True)
    r["spread"] = 0.1
    return r
# Hand values: my base = 20 + RB 10+9 + WR 30 + TE 8 + FLEX t 2 = 79. Their base = 20 + 29 + 30 + TE 3 + FLEX e 13 = 95.
#   t2 -> e: me 20 + RB 13+10 + 30 + TE 2 + FLEX b 9 = 84 (+5); them 20 + 29 + 30 + TE 8 + FLEX f 12 = 99 (+4).
#   t2 -> y4: me 20 + 19 + 30 + TE 2 + FLEX y4 9 = 80 (+1); them 20 + 29 + 30 + TE 8 + FLEX e 13 = 100 (+5).


class RbCap(unittest.TestCase):
    def test_exactly_at_the_cap_is_allowed(self):
        # t2 -> e leaves me with 3 RBs: allowed at rb_cap 3 (+5 for me, +4 for them)
        t = search(cap_teams(), me=1, weeks=1, max_size=1, rb_cap=3)
        self.assertTrue(((t["give"] == "t2") & (t["get"] == "e")).any())

    def test_partner_over_the_cap_is_excluded(self):
        # t2 -> y4 leaves them with four RBs: over rb_cap 3, so not listed despite +1 / +5
        t = search(cap_teams(), me=1, weeks=1, max_size=1, rb_cap=3)
        self.assertFalse(((t["give"] == "t2") & (t["get"] == "y4")).any())
        self.assertTrue(((search(cap_teams(), me=1, weeks=1, max_size=1, rb_cap=5)["get"] == "y4")).any())


class SortedByWorstCase(unittest.TestCase):
    def test_sorted_by_min_gain(self):
        r = cap_teams()
        # a case that cuts e to 9.5 lowers t2 -> e's worst case to +1.5 (RB 10+9.5... FLEX b 9 -> 20+19.5+30+2+9 = 80.5)
        # while t2 -> y4 stays +1; their side of t2 -> e in that case: FLEX f 12 still -> +4. Sorted by worst case
        # the order must be non-increasing in min_gain.
        t = search(r, me=1, weeks=1, max_size=1, scenarios=[{}, {"e": 9.5}])
        self.assertTrue(t["min_gain"].is_monotonic_decreasing)
        # Corrected after a wrong first expectation (other trades outrank t2 -> e): compare two rows whose
        # orders differ by sort key. t2 -> f: +4 in both cases (RB 12+10, FLEX b 9 = 83). t2 -> e: +5 as
        # given, +1.5 in the case. By worst case f ranks above e; by as-given gain e would rank above f.
        idx = {g: i for i, g in enumerate(t.loc[t["give"] == "t2", "get"]) if g in ("e", "f")}
        self.assertLess(idx["f"], idx["e"])


class KeeperFlagAnyPlayer(unittest.TestCase):
    def test_two_player_give_with_one_flagged(self):
        r = cap_teams()
        r["keep"] = r["player"] == "t"
        t = search(r, me=1, weeks=1, max_size=2)
        rows = t[t["give"].str.split(", ").apply(lambda g: "t" in g and len(g) == 2)]
        # hand check: any trade giving t with another player gives away a flagged keeper
        self.assertTrue(len(rows) > 0, "fixture has no 2-player give including t")
        self.assertTrue(rows["gives_keeper"].all())


class CliKeepsAsGiven(unittest.TestCase):
    def test_as_given_case_comes_first(self):
        from src.trades import parse_cases
        # hand check: the as-given case ({}) is always first, then each --case in order. (Replaced a CLI-output
        # test that a mutation rerun showed was too weak: the row it looked for fell below the printed top 15.)
        self.assertEqual(parse_cases(["t1=2", "a=1;b=3"]), [{}, {"t1": 2.0}, {"a": 1.0, "b": 3.0}])


class RegularSeasonOnly(unittest.TestCase):
    def test_non_reg_games_ignored(self):
        from src.availability import last_completed_week
        games = pd.DataFrame(dict(season=2026, week=[12, 12, 12], game_type=["REG", "REG", "PRE"],
                                  home_score=[20.0, 21.0, None]))
        d = pd.DataFrame(dict(season=2026, week=[12]))
        # hand check: both REG Week 12 games are final; the unscored PRE row doesn't count -> 12
        self.assertEqual(last_completed_week(d, games, 2026), 12)


class EdgeWording(unittest.TestCase):
    def test_item_one_says_espn_order(self):
        from src.edge import checklist
        md = checklist(None, None, None, None, None, 14)
        # hand check: the lineup item tells you to start the ESPN-ordered lineup (round-3 E7)
        self.assertIn("Set the ESPN-ordered lineup after", md)


class TwoWeekDst(unittest.TestCase):
    def test_pairs_and_gain(self):
        from src.streamers import two_week_pairs
        d = pd.DataFrame(dict(season=2025, week=[1, 2, 1, 2, 1], unit=["A", "A", "B", "B", "C"],
                              p_vegas=[5.0, 5.0, 7.0, 5.0, 9.0], pts=[4.0, 6.0, 10.0, 3.0, 1.0]))
        p = two_week_pairs(d)
        # hand check: C has no Week 2 row -> no window. A and B, weeks 1-2: projections 10 and 12 -> gap 2;
        # higher (B) realized 13, lower (A) 10 -> gain +3. One pair only.
        self.assertEqual(len(p), 1)
        self.assertAlmostEqual(p["gap"].iloc[0], 2.0)
        self.assertAlmostEqual(p["gain"].iloc[0], 3.0)


class TwoWeekDstChecklist(unittest.TestCase):
    def test_two_week_line(self):
        from datetime import date
        from src.edge import checklist
        def wk(proj_mine, proj_best, day):
            return pd.DataFrame(dict(pos="DST", name=["Mine D/ST", "Best D/ST"], opp=["X", "Y"], projection=[proj_mine, proj_best],
                                     method="vegas", available=[False, True], gameday=day))
        md = checklist(None, wk(8.0, 9.0, "2026-12-13"), None, "Mine D/ST", None, 14, today=date(2026, 12, 8),
                       streamers_next=wk(8.0, 9.0, "2026-12-20"))
        # hand check: one-week gap +1 (under 3); two-week gap (9+9) - (8+8) = +2 -> meets the two-week rule
        self.assertIn("Two-week gap +2.0", md)
        self.assertIn("switch if Best D/ST is a free agent", md)


class RosterStatus(unittest.TestCase):
    def test_espn_status_codes_mark_out(self):
        from src.playoffs import is_out
        s = pd.Series(["OUT", "INJURY_RESERVE", "ACTIVE", "QUESTIONABLE", "ir", None])
        # hand check (RT-15): ESPN's OUT and INJURY_RESERVE codes, and "ir", are out; active, Questionable, blank aren't
        self.assertEqual(is_out(s).tolist(), [True, True, False, False, True, False])
