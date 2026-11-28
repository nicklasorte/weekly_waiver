"""Review 5 fixes (Nov 28, 2026): trade search injuries, scenarios, keeper flag, noise; availability gap."""

import unittest

import pandas as pd

from src.trades import search


def _two_teams():
    # team 1 (me) and team 2, skill players only; spread 0.1 everywhere
    me = dict(team=[1] * 9, player=["q1", "r1", "r2", "w1", "w2", "w3", "w4", "t1", "rx"],
              pos=["QB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "RB"],
              proj=[20, 15, 14, 14, 13, 12, 11, 2, 5])
    th = dict(team=[2] * 9, player=["q2", "s1", "s2", "v1", "v2", "v3", "u1", "u2", "s3"],
              pos=["QB", "RB", "RB", "WR", "WR", "WR", "TE", "TE", "RB"],
              proj=[20, 15, 14, 8, 7, 6, 12, 11, 10])
    r = pd.concat([pd.DataFrame(me), pd.DataFrame(th)], ignore_index=True)
    r["spread"] = 0.1
    return r


class TestInjuryStatus(unittest.TestCase):
    def test_out_player_counts_zero(self):
        r = _two_teams()
        r["injury_status"] = "ACTIVE"
        r.loc[r["player"] == "r1", "injury_status"] = "OUT"
        t = search(r, me=1, weeks=1, max_size=1)
        row = t[(t["give"] == "t1") & (t["get"] == "s3")]
        # Hand check, r1 OUT (0): my base = QB 20 + RB 14+5 + WR 14+13+12 + TE 2 + FLEX w4 11 = 91.
        # Give t1, get s3 (RB 10): QB 20 + RB 14+10 + WR 39 + TE 0 + FLEX w4 11 = 94 -> +3.0.
        # If r1 were counted at 15 instead, the same trade is -2 and isn't listed.
        # Their side: s3 was bench (FLEX is u2 11), t1 lands on bench -> 0.
        self.assertEqual(len(row), 1)
        self.assertAlmostEqual(float(row["my_gain"].iloc[0]), 3.0, places=1)
        self.assertAlmostEqual(float(row["their_gain"].iloc[0]), 0.0, places=1)

    def test_doubtful_and_ir_zero(self):
        from src.trades import effective_proj
        r = pd.DataFrame(dict(proj=[10.0, 10.0, 10.0, 10.0],
                              injury_status=["ACTIVE", "DOUBTFUL", "INJURY_RESERVE", "QUESTIONABLE"]))
        # hand check: ACTIVE 10, DOUBTFUL 0, IR 0, QUESTIONABLE 10 (kept; p_play handles it weekly)
        self.assertEqual(effective_proj(r).tolist(), [10.0, 0.0, 0.0, 10.0])


class TestScenarios(unittest.TestCase):
    def test_trade_must_pass_every_scenario(self):
        r = _two_teams()
        # Hand check, scenario A (as given): my base = 20 + 29 + WR 39 + TE 2 + FLEX w4 11 = 101.
        # Give w3 (12), get u1 (TE 12): 20 + 29 + WR 14+13+11 + TE 12 + FLEX rx 5 = 104 -> +3.
        # Their base = 20 + 29 + 21 + 12 + FLEX u2 11 = 93; after: WR 12+8+7, TE u2 11, FLEX s3 10 = 97?
        #   No: WR 27 + TE 11 + FLEX max(v3 6, s3 10) = 10 -> 20 + 29 + 27 + 11 + 10 = 97 -> +4, listed.
        # Scenario B (w3 worth 30): my base = 20 + 29 + WR 30+14+13 + 2 + FLEX 11 = 119; after = 104 -> -15.
        base = search(r, me=1, weeks=1, max_size=1)
        listed_a = ((base["give"] == "w3") & (base["get"] == "u1")).any()
        both = search(r, me=1, weeks=1, max_size=1, scenarios=[{}, {"w3": 30.0}])
        self.assertTrue(listed_a)
        self.assertFalse(((both["give"] == "w3") & (both["get"] == "u1")).any())
        self.assertIn("min_gain", both.columns)


class TestKeeperFlag(unittest.TestCase):
    def test_gives_flagged_keeper(self):
        r = _two_teams()
        r["keep"] = False
        r.loc[r["player"] == "w3", "keep"] = True
        t = search(r, me=1, weeks=1, max_size=1)
        row = t[(t["give"] == "w3") & (t["get"] == "u1")].iloc[0]
        self.assertTrue(bool(row["gives_keeper"]))


class TestNoise(unittest.TestCase):
    def test_noise_scales_with_weeks(self):
        r = _two_teams()
        t = search(r, me=1, weeks=4, max_size=1)
        row = t[(t["give"] == "w3") & (t["get"] == "u1")].iloc[0]
        # hand check: two players moved, spread 0.1 each -> sqrt(0.01+0.01)=0.1414 per week;
        # the same projection is reused every week, so errors add: x4 = 0.566 -> rounds to 0.6
        self.assertAlmostEqual(row["noise"], 0.6, places=1)


class TestAvailabilityGap(unittest.TestCase):
    def _data(self):
        games = pd.DataFrame(dict(game_type="REG", season=2026, week=[10, 11, 12, 13, 14],
                                  home_team="AAA", away_team="BBB"))
        d = pd.DataFrame(dict(season=2026, week=[10, 11], player_id="p", position="WR", team="AAA",
                              g=[10, 11], snap=0.8, u3_snap=0.8, us_snap=0.8))
        # data through Week 11 for everyone (last completed week = 11)
        inj = pd.DataFrame(columns=["player_id", "season", "week", "report_status", "practice_status"])
        return d, games, inj

    def test_gap_counts_completed_weeks_only(self):
        from src.availability import features_for
        d, games, inj = self._data()
        f = features_for(d, games, inj, 2026, 12, ["p"])
        # hand check: played Week 11, target Week 12 -> no completed week missed -> gap 0
        self.assertEqual(int(f["gap"].iloc[0]), 0)

    def test_stops_when_target_is_past_next_week(self):
        from src.availability import features_for
        d, games, inj = self._data()
        # hand check: last completed week 11, so only target 12 is allowed; 14 must raise
        with self.assertRaises(ValueError):
            features_for(d, games, inj, 2026, 14, ["p"])


if __name__ == "__main__":
    unittest.main()
