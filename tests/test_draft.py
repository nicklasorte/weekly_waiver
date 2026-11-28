"""Tests for the deterministic pieces of the draft model (registered in docs/draft_model.md)."""

import unittest

import pandas as pd

from src.draft import keeper_surplus, position_offsets, replacement_levels, snake_slot, vona


class TestDraft(unittest.TestCase):
    def test_snake_slot(self):
        self.assertEqual(snake_slot(1), 1)
        self.assertEqual(snake_slot(12), 12)
        self.assertEqual(snake_slot(13), 12)
        self.assertEqual(snake_slot(24), 1)
        self.assertEqual(snake_slot(25), 1)

    def test_replacement_levels(self):
        board = pd.DataFrame(dict(pos=["QB"] * 3 + ["RB"] * 3, proj=[300, 250, 200, 220, 180, 150]))
        r = replacement_levels(board, {"QB": 2, "RB": 1})
        self.assertEqual(r["QB"], 250)
        self.assertEqual(r["RB"], 220)

    def test_vona(self):
        # candidate VOR 50; best same-position player at the next pick has expected VOR 30
        self.assertEqual(vona(50.0, 30.0), 20.0)

    def test_keeper_surplus(self):
        self.assertEqual(keeper_surplus(keeper_vor=40.0, slot_vor=25.0), 15.0)

    def test_position_offsets(self):
        picks = pd.DataFrame(dict(pos=["TE", "TE", "WR"], pick=[10, 20, 30], ecr=[30, 38, 30]))
        o = position_offsets(picks)
        self.assertEqual(o["TE"], -19.0)
        self.assertEqual(o["WR"], 0.0)



class TestLineup(unittest.TestCase):
    def test_lineup_points(self):
        from src.draft import lineup_points
        r = pd.DataFrame(dict(pos=["QB", "QB", "RB", "RB", "RB", "WR", "WR", "WR", "WR", "TE"],
                              pts=[300, 250, 200, 150, 120, 180, 170, 160, 140, 100]))
        # QB 300, RB 200+150, WR 180+170+160, TE 100, FLEX best of RB 120 / WR 140 = 140
        self.assertEqual(lineup_points(r), 300 + 350 + 510 + 100 + 140)

    def test_lineup_points_missing_slots(self):
        from src.draft import lineup_points
        r = pd.DataFrame(dict(pos=["RB"], pts=[200]))
        self.assertEqual(lineup_points(r), 200)


class TestReviewFixes(unittest.TestCase):
    def test_vona_excludes_the_candidate(self):
        from src.draft import recommend
        pool = pd.DataFrame(dict(player=["q1", "q2", "r1", "r2"], pos=["QB", "QB", "RB", "RB"],
                                 vor=[100.0, 60.0, 80.0, 79.0], ecr_overall=[1, 2, 3, 4]))
        r = recommend(pool, [], {}, {}, {"cap": {}}, None).set_index("player")["vona"]
        self.assertAlmostEqual(r["q1"], 40.0)
        self.assertAlmostEqual(r["r1"], 1.0)

    def test_live_windows_skip_keeper_slots(self):
        from src.draft import live_windows
        dr = pd.DataFrame(dict(pick=list(range(1, 27)), team_id=[7] + [1] * 22 + [7, 7, 2],
                               keeper=[0] * 23 + [1, 0, 0]))
        w = live_windows(dr, 7)
        self.assertEqual([(a, b) for a, b, _ in w], [(0, 1), (1, 25)])
        self.assertEqual(len(w[1][2]), 22)  # picks 2-23; Nick's keeper at 24 is not a live pick


class TestChecks(unittest.TestCase):
    def test_pool_coverage_gate(self):
        from src.draft import pool_coverage_gate
        ok = pd.DataFrame(dict(season=2030, in_pool=True, gsis_id=["a"] * 100))
        pool_coverage_gate(ok)
        bad = ok.copy()
        bad.loc[:1, "gsis_id"] = None  # 2% unmapped
        with self.assertRaises(ValueError):
            pool_coverage_gate(bad)

    def test_unit_gap(self):
        from src.draft import unit_gap
        r = unit_gap(pd.Series([6.0, 7.0, 8.0]), pd.Series([5.0, 5.0, 5.0]))
        self.assertAlmostEqual(r["gap"], 2.0)


class TestPickCurve(unittest.TestCase):
    def test_curve_is_monotone(self):
        from src.draft import pick_value_curve
        picks = pd.DataFrame(dict(pick=[1, 2, 3, 4, 5, 6], vor=[100, 80, 90, 40, 50, 10]))
        f = pick_value_curve(picks)
        v = [f(p) for p in range(1, 7)]
        self.assertTrue(all(a >= b for a, b in zip(v, v[1:])))

    def test_p_surplus(self):
        import numpy as np
        from src.draft import p_surplus
        resid = np.array([-10.0, 0.0, 10.0, 20.0])
        self.assertAlmostEqual(p_surplus(5.0, 0.0, resid), 0.75)


if __name__ == "__main__":
    unittest.main()
