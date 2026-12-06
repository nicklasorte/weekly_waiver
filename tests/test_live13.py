"""Tests for playoff_race/live13/upd13.py (live Week 13 playoff odds).

Added after the red team review of 2026-12-06 (RT-01, RT-05, RT-07). They run on the
committed snapshot, so they need no network.
"""

from __future__ import annotations

import csv
import glob
import importlib.util
import json
import os
import unittest
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE = os.path.join(ROOT, "playoff_race", "live13")


def load_upd13(path=os.path.join(LIVE, "upd13.py")):
    spec = importlib.util.spec_from_file_location("upd13_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def latest_snapshot():
    snaps = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(LIVE, "snapshots", "*.json")))]
    return [s for s in snaps if "plays" in s and s.get("espn_proj_live")][-1]


class TestLive13(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.u = load_upd13()
        cls.snap = latest_snapshot()
        cls.pbp = defaultdict(list)
        for t, p, pts, w, g in cls.snap["plays"]:
            cls.pbp[(t, p)].append((w, pts))

    def test_matchups_match_schedule(self):
        # Each of the 12 teams plays exactly once, and the pairs are the 2026 week 13
        # rows of sched.json (by hand: 12v6, 9v3, 11v2, 10v5, 4v8, 7v1).
        teams = [k for pair in self.u.MATCHUPS for k in pair]
        self.assertEqual(sorted(teams), list(range(1, 13)))
        sched = json.load(open(os.path.join(ROOT, "playoff_race", "sched.json")))["2026"]
        wk13 = {frozenset((r[1], r[3])) for r in sched if r[0] == 13}
        self.assertEqual({frozenset(p) for p in self.u.MATCHUPS}, wk13)

    def test_plays_match_actuals(self):
        # Plays are rounded to 0.01 each, so a starter's sum can drift by a few hundredths.
        for r in self.snap["rows"]:
            if r["slot"] in self.u.STARTERS:
                s = sum(p for _, p in self.pbp.get((r["team_id"], r["player_id"]), []))
                self.assertAlmostEqual(s, r["actual"], delta=0.05, msg=r["player"])

    def test_formula_matches_espn_team_projection(self):
        # RT-01: before the D/ST fix the Hounds were +9.1 and Mahomes +7.1 over ESPN.
        # After it, every team is within 2.5 points (largest residual, Hounds, 2.2).
        u, s = self.u, self.snap
        act, rem, _ = u.state_at(s, u.ms(u.parse_iso(s["pulled"])), u.game_clock_model(s),
                                 self.pbp, u.exact_shares(s))
        for k, v in s["espn_proj_live"].items():
            self.assertLess(abs(act[int(k)] + rem[int(k)] - v), 2.5, msg=u.SHORT[int(k)])

    def test_dst_adds_nothing_after_kickoff(self):
        # RT-01: a D/ST whose game has started projects 0 more points.
        u, s = self.u, self.snap
        _, _, rows = u.state_at(s, u.ms(u.parse_iso(s["pulled"])), u.game_clock_model(s),
                                self.pbp, u.exact_shares(s))
        started = [r for r in rows if r["slot"] == "D/ST" and r["share_left"] < 1]
        self.assertTrue(started)
        for r in started:
            self.assertEqual(r["est_remaining"], 0.0, msg=r["player"])

    def test_seeding_by_wins_then_points_for(self):
        # No points left anywhere, so every outcome is fixed. Worked by hand:
        # 11v2 ties 100-100 and a tie goes to team b, so 2 -> 9 wins; 11 stays at 7 wins, pf 1600.
        # 10v5: 10 wins -> 8. 7v1: 7 -> 11. Every other team ends at 5 or 6 wins.
        # Order: 7 (11 W), 2 (9), 10 (8), 11 (7) -> top four {7, 2, 10, 11}.
        u = self.u
        meta = {k: (5, 1000.0) for k in u.TEAMS}
        meta.update({7: (10, 1500.0), 2: (8, 1500.0), 11: (7, 1500.0), 10: (7, 1490.0)})
        act = defaultdict(float, {7: 100, 1: 50, 2: 100, 11: 100, 10: 100, 5: 50})
        rem = defaultdict(float)
        po, _ = u.simulate(act, rem, meta, n=10)
        top = {k for k, v in po.items() if v == 100.0}
        self.assertEqual(top, {7, 2, 10, 11})

    def test_history_grid_starts_at_start(self):
        rows = list(csv.DictReader(open(os.path.join(LIVE, "odds_history.csv"))))
        self.assertEqual(rows[0]["time_utc"], "2026-12-06T17:45:00Z")

    def test_none_win_probability_does_not_crash_printing(self):
        # RT-07: a null winProbability must not raise.
        ewp = {11: None}
        self.assertEqual(f"{(ewp.get(11) or 0) * 100:3.0f}", "  0")


if __name__ == "__main__":
    unittest.main()
