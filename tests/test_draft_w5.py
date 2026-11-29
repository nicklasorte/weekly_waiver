"""Tests for D7 v2, the rival keeper forecast, the D4 rookie offset, and keeper cost rounds.

Rules: docs/rules/d7_v2.md, docs/rules/keeper_forecast.md, docs/rules/rookie_offset.md.
Expected values are worked out by hand in the comments beside each assertion.
"""

import math
import unittest

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------
# Item 1: D7 v2 bench picks
# --------------------------------------------------------------------------

class TestLineupDraws(unittest.TestCase):
    def test_backup_qb_fills_in_when_the_starter_busts(self):
        from src.draft import lineup_points_draws
        pos = np.array(["QB", "QB"])
        pts = np.array([[300.0, 0.0], [200.0, 200.0]])
        # draw 1: best QB 300; draw 2: starter 0, backup 200
        np.testing.assert_allclose(lineup_points_draws(pos, pts), [300.0, 200.0])

    def test_matches_lineup_points_on_one_draw(self):
        from src.draft import lineup_points, lineup_points_draws
        r = pd.DataFrame(dict(pos=["QB", "QB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE"],
                              pts=[300, 250, 200, 150, 120, 180, 170, 160, 140, 100]))
        # 300 + (200 + 150) + (180 + 170 + 160) + 100 + FLEX max(120, 140) = 1400
        got = lineup_points_draws(r["pos"].to_numpy(), r[["pts"]].to_numpy(float))
        self.assertAlmostEqual(float(got[0]), 1400.0)
        self.assertAlmostEqual(float(got[0]), lineup_points(r))

    def test_partial_roster(self):
        from src.draft import lineup_points_draws
        # only one RB on the roster (draft still in progress): lineup is just him
        np.testing.assert_allclose(lineup_points_draws(np.array(["RB"]), np.array([[200.0, 50.0]])), [200.0, 50.0])
        # empty roster: 0 in every draw
        np.testing.assert_allclose(lineup_points_draws(np.array([], dtype=str), np.zeros((0, 3))), [0.0, 0.0, 0.0])


class TestErrorDraws(unittest.TestCase):
    def test_band_of(self):
        from src.draft import band_of
        self.assertEqual(band_of("QB", 12), 0)   # QB pool 36: ranks 1-12 band 0
        self.assertEqual(band_of("QB", 13), 1)   # 13-24 band 1
        self.assertEqual(band_of("RB", 49), 2)   # RB pool 72: 49-72 band 2
        self.assertEqual(band_of("WR", 200), 2)  # past the pool: last band

    def test_resid_table_leaves_out_the_replay_season(self):
        from src.draft import resid_table
        d1 = pd.DataFrame(dict(season=[2022, 2023, 2024, 2023], pos=["QB"] * 4, pos_rank=[1, 2, 3, 30],
                               y=[310.0, 200.0, 280.0, 100.0], A=[300.0, 250.0, 290.0, 90.0]))
        t = resid_table(d1, exclude_season=2023)
        # 2023 rows dropped; band 0 keeps 2022 (+10) and 2024 (-10)
        self.assertEqual(sorted(t[("QB", 0)].tolist()), [-10.0, 10.0])
        self.assertNotIn(("QB", 2), t)

    def test_draw_points_clips_at_zero(self):
        from src.draft import draw_points
        rng = np.random.default_rng(0)
        np.testing.assert_allclose(draw_points(100.0, np.array([-500.0]), rng, 3), [0.0, 0.0, 0.0])  # 100 - 500 -> 0
        np.testing.assert_allclose(draw_points(100.0, np.array([10.0]), rng, 2), [110.0, 110.0])


def _full_roster():
    # QB 300; RB 200, 190; WR 180, 170, 160; TE 100; FLEX RB 150 -> projected lineup is full
    return pd.DataFrame(dict(pos=["QB", "RB", "RB", "WR", "WR", "WR", "TE", "RB"],
                             proj=[300.0, 200.0, 190.0, 180.0, 170.0, 160.0, 100.0, 150.0],
                             pos_rank=[5, 10, 12, 10, 12, 14, 8, 20]))


def _draws(pos, proj, pos_rank):
    # the starting QB (proj 300) busts in draw 2; everyone else scores his projection
    return np.array([300.0, 0.0]) if (pos == "QB" and proj == 300.0) else np.array([proj, proj])


class TestRecommendV2(unittest.TestCase):
    pool = pd.DataFrame(dict(player=["q2", "r4", "w5"], pos=["QB", "RB", "WR"], proj=[250.0, 140.0, 120.0],
                             pos_rank=[14, 30, 50], ecr_overall=[50, 40, 60], espn_id=["1", "2", "3"]))

    def test_bench_pick_takes_the_backup_with_replacement_value(self):
        from src.draft import recommend_lineup, recommend_lineup_v2
        fit = {"cap": {}}
        d7 = recommend_lineup(self.pool, [], {}, _full_roster()[["pos", "proj"]], fit, None)
        # every projected gain is 0, so D7 falls back to consensus: r4 (rank 40)
        self.assertEqual(d7.iloc[0]["player"], "r4")
        v2 = recommend_lineup_v2(self.pool, [], {}, _full_roster(), fit, None, draws_fn=_draws)
        s = v2.set_index("player")["score"]
        # q2: with him [300, 250], without [300, 0] -> mean gain 125; next pick has no QB left -> 0
        self.assertAlmostEqual(s["q2"], 125.0)
        # r4 140 < FLEX 150 in both draws; w5 120 too -> 0
        self.assertAlmostEqual(s["r4"], 0.0)
        self.assertAlmostEqual(s["w5"], 0.0)
        self.assertEqual(v2.iloc[0]["player"], "q2")
        self.assertTrue(bool(v2["bench_pick"].all()))

    def test_starter_pick_matches_d7(self):
        from src.draft import recommend_lineup, recommend_lineup_v2
        fit = {"cap": {}}
        ros = _full_roster().iloc[:6]  # partly drafted: no TE, no FLEX yet
        pool = pd.concat([self.pool, pd.DataFrame(dict(player=["t1"], pos=["TE"], proj=[90.0], pos_rank=[10],
                                                       ecr_overall=[70], espn_id=["4"]))], ignore_index=True)
        d7 = recommend_lineup(pool, [], {}, ros[["pos", "proj"]], fit, None)
        v2 = recommend_lineup_v2(pool, [], {}, ros, fit, None, draws_fn=_draws)
        # r4 would fill FLEX (+140) and is D7's choice; gain >= 1, so v2 keeps D7's order and scores
        self.assertEqual(d7.iloc[0]["player"], v2.iloc[0]["player"])
        self.assertEqual(list(d7["player"]), list(v2["player"]))
        self.assertFalse(bool(v2["bench_pick"].any()))


# --------------------------------------------------------------------------
# Item 2: rival keeper forecast
# --------------------------------------------------------------------------

def _cands():
    from src.draft import keeper_candidates
    roster = pd.DataFrame(dict(team_id=[1, 1, 1, 1, 2], espn_player_id=["a", "b", "c", "-16001", "d"]))
    prev = pd.DataFrame(dict(espn_player_id=["a", "c", "d"], round=[3, 5, 10], keeper=[0, 1, 0], team_id=[1, 1, 2]))
    return keeper_candidates(roster, prev, {"a": 20.0, "b": 50.0, "c": 5.0})


class TestKeeperForecast(unittest.TestCase):
    def test_candidates(self):
        c = _cands().set_index("espn_player_id")
        # c was kept last season (ineligible) and the D/ST is dropped
        self.assertEqual(sorted(c.index), ["a", "b", "d"])
        self.assertEqual(c.loc["a", "cost"], 3)
        self.assertEqual(c.loc["b", "cost"], 15)                       # undrafted -> Round 15
        self.assertEqual(c.loc["b", "undrafted"], 1)
        self.assertEqual(c.loc["d", "ecr"], 400.0)                     # unranked -> 400
        self.assertAlmostEqual(c.loc["a", "lc"], math.log(30.5))      # (3 - 1) * 12 + 6.5
        self.assertAlmostEqual(c.loc["b", "lc"], math.log(174.5))     # (15 - 1) * 12 + 6.5
        self.assertAlmostEqual(c.loc["a", "lecr"], math.log(20.0))

    def test_name_keepers(self):
        from src.draft import name_keepers
        c = pd.DataFrame(dict(team_id=[1, 1, 1, 2, 2], espn_player_id=list("abcde"), p=[0.2, 0.9, 0.5, 0.1, 0.3]))
        n = name_keepers(c, {1: 2, 2: 0, 3: 1}, "p")
        # team 1 top 2 by p: b, c; team 2 keeps 0; team 3 has no candidates
        self.assertEqual(sorted(n["espn_player_id"]), ["b", "c"])

    def test_counts_round_half_up(self):
        from src.draft import count_from_probs
        c = pd.DataFrame(dict(team_id=[1, 1, 2, 2, 2] + [3] * 5,
                              p=[0.6, 0.7, 0.9, 0.8, 0.2] + [0.5] * 5))
        k = count_from_probs(c)
        self.assertEqual(k[1], 1)  # 1.3 -> 1
        self.assertEqual(k[2], 2)  # 1.9 -> 2
        self.assertEqual(k[3], 3)  # 2.5 -> 3 (half up, not to even)

    def test_recall_precision(self):
        from src.draft import recall_precision
        named = {(1, "a"), (1, "b"), (2, "c")}
        actual = {(1, "a"), (2, "c"), (2, "d"), (3, "e")}
        r, p = recall_precision(named, actual)
        self.assertAlmostEqual(r, 2 / 4)  # a and c found of 4 actual
        self.assertAlmostEqual(p, 2 / 3)  # 2 of 3 named are right


# --------------------------------------------------------------------------
# Item 4: a team's second undrafted keeper costs Round 14
# --------------------------------------------------------------------------

class TestKeeperCostRounds(unittest.TestCase):
    def test_cost_rounds(self):
        from src.draft import keeper_cost_rounds
        self.assertEqual(keeper_cost_rounds([3, None, None]), [3, 15, 14])  # second undrafted -> 14
        self.assertEqual(keeper_cost_rounds([None]), [15])
        self.assertEqual(keeper_cost_rounds([7.0, 2.0]), [7, 2])            # drafted keepers keep their round
        self.assertEqual(keeper_cost_rounds([None, None, None]), [15, 14, 13])
        self.assertEqual(keeper_cost_rounds([15, None]), [15, 14])          # Round 15 already used -> 14
        self.assertEqual(keeper_cost_rounds([]), [])

    def test_assign_costs_per_team(self):
        from src.draft import assign_keeper_costs
        named = pd.DataFrame(dict(team_id=[1, 1, 1, 2], espn_player_id=list("abcd"), cost=[3, 15, 15, 15],
                                  undrafted=[0, 1, 1, 1], p=[0.9, 0.8, 0.7, 0.6]))
        out = assign_keeper_costs(named).set_index("espn_player_id")["cost_round"]
        # team 1: a R3; b (higher p) R15; c R14. team 2: d R15
        self.assertEqual(out.to_dict(), {"a": 3, "b": 15, "c": 14, "d": 15})


# --------------------------------------------------------------------------
# Item 3: rookie offset in D4
# --------------------------------------------------------------------------

class TestRookieOffset(unittest.TestCase):
    def test_rookie_offset(self):
        from src.draft import rookie_offset
        sk = pd.DataFrame(dict(pos=["RB", "WR", "QB", "WR"], pick=[20, 50, 100, 10], ecr_overall=[30, 55, 120, 40],
                               rookie=[True, True, True, False]))
        off = {"RB": -2.0, "WR": 0.0, "QB": 0.0}
        # rookies: 20-30+2 = -8; 50-55-0 = -5; 100-120 = -20 -> median -8 (the veteran is ignored)
        self.assertEqual(rookie_offset(sk, off), -8.0)
        self.assertEqual(rookie_offset(sk[~sk["rookie"]], off), 0.0)  # no rookies -> 0

    def test_simulator_moves_rookies_up(self):
        from src.draft import simulate_window
        pool = pd.DataFrame(dict(pos=["WR", "WR"], ecr_overall=[1.0, 2.0], rookie=[False, True]))
        base = dict(off={"WR": 0.0}, sd={"(0, 15]": 1.0}, kdst={}, cap={})
        with_r = dict(base, rookie_off=-10.0)
        p0 = simulate_window(pool, [(1, 1, 3)], {}, base, np.random.default_rng(0), 400)
        p1 = simulate_window(pool, [(1, 1, 3)], {}, with_r, np.random.default_rng(0), 400)
        # without: rookie goes first only if N(0, sqrt 2) noise beats a 1-pick gap (about 24%)
        self.assertLess(p0[1], 0.5)
        # with -10: the rookie's base is -8 against 1, so he's taken nearly always
        self.assertGreater(p1[1], 0.99)


class TestRookieWiring(unittest.TestCase):
    def test_fit_sim_rookie_offset_and_spread(self):
        from src.draft import fit_sim
        # 4 WR non-keeper picks, round 1; rookies r1, r2; plus a kicker (not skill) and a keeper (ignored)
        picks = pd.DataFrame(dict(keeper=[0, 0, 0, 0, 0, 1], pos=["WR", "WR", "WR", "WR", "K", "WR"],
                                  pick=[1, 2, 3, 4, 5, 6], round=[1] * 6, ecr_overall=[11.0, 2.0, 3.0, 14.0, None, 1.0],
                                  rookie=[True, False, False, True, False, False], team_id=[1] * 6))
        f = fit_sim(picks, True, rookie=True)
        # pick - ECR: -10, 0, 0, -10 -> WR offset = median -5
        self.assertEqual(f["off"]["WR"], -5.0)
        # rookies after the offset: 1-11+5 = -5 and 4-14+5 = -5 -> rookie offset -5
        self.assertEqual(f["rookie_off"], -5.0)
        # residuals with both offsets: rookies 0, 0; veterans 0-(-5) = +5, +5 -> MAD around median 2.5 is 2.5 -> sd 1.4826 * 2.5
        self.assertAlmostEqual(f["sd"]["(0, 3]"], 1.4826 * 2.5)
        self.assertNotIn("rookie_off", fit_sim(picks, True))  # off by default

    def test_use_rookie_reads_the_registered_result(self):
        import json
        import tempfile
        from pathlib import Path
        from src.draft import _use_rookie
        with tempfile.TemporaryDirectory() as d:
            self.assertFalse(_use_rookie(Path(d)))  # no result file -> no rookie offset
            (Path(d) / "d4_rookie.json").write_text(json.dumps({"adopt": True}))
            self.assertTrue(_use_rookie(Path(d)))


if __name__ == "__main__":
    unittest.main()
