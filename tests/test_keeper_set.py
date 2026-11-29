"""Keeper-set rule (registered in docs/rules/keeper_set.md): the deterministic pieces."""

import unittest

import numpy as np
import pandas as pd


class TestRealizedVor(unittest.TestCase):
    def test_partial_season_is_prorated_and_later_weeks_ignored(self):
        from src.draft import realized_vor
        # 2026 is partly played: weeks 1-2 count (max_week 2); a week-3 row already in the file must be ignored.
        st = pd.DataFrame(dict(
            player_id=["qa", "qa", "qa", "qb", "qb", "qc"],
            position=["QB"] * 6, season=[2026] * 6, week=[1, 2, 3, 1, 2, 1],
            pts=[20.0, 10.0, 50.0, 5.0, 5.0, 4.0]))
        v = realized_vor(st, {"QB": 2}, max_week={2026: 2}).set_index("player_id")
        # totals through week 2: qa 30, qb 10, qc 4; replacement = 2nd best = 10; scale 17 / 2 = 8.5
        self.assertAlmostEqual(v.loc["qa", "vor"], 170.0)   # (30 - 10) * 8.5
        self.assertAlmostEqual(v.loc["qb", "vor"], 0.0)     # (10 - 10) * 8.5
        self.assertAlmostEqual(v.loc["qc", "vor"], -51.0)   # (4 - 10) * 8.5
        self.assertEqual(int(v.loc["qa", "weeks"]), 2)

    def test_full_season_default_17(self):
        from src.draft import realized_vor
        st = pd.DataFrame(dict(player_id=["a", "b", "a"], position=["RB"] * 3, season=[2025] * 3,
                               week=[1, 1, 18], pts=[12.0, 7.0, 99.0]))
        v = realized_vor(st, {"RB": 1}).set_index("player_id")
        # week 18 dropped; replacement = best = 12; a 0, b -5; no scaling
        self.assertAlmostEqual(v.loc["a", "vor"], 0.0)
        self.assertAlmostEqual(v.loc["b", "vor"], -5.0)


class TestNovemberDynasty(unittest.TestCase):
    def test_last_november_scrape_becomes_next_season(self):
        from src.draft import november_dynasty
        e = pd.DataFrame(dict(
            fp_page=["/nfl/rankings/dynasty-overall.php"] * 6 + ["/nfl/rankings/dynasty-idp.php"],
            ecr_type=["do"] * 7,
            scrape_date=["2025-10-31", "2025-11-07", "2025-11-28", "2025-11-28", "2025-11-28", "2025-11-28", "2025-11-28"],
            player=["x", "x", "a", "b", "c", "k", "z"], id=[9, 9, 1, 2, 3, 4, 5],
            pos=["WR", "WR", "WR", "WR", "RB", "K", "WR"], ecr=[1.0, 1.0, 5.0, 2.0, 3.0, 4.0, 1.0]))
        d = november_dynasty(e).set_index("player")
        # only the Nov 28 dynasty-overall skill rows: a, b, c; season 2026; WR ranks by ecr: b 1, a 2; RB c 1
        self.assertEqual(sorted(d.index), ["a", "b", "c"])
        self.assertTrue((d["season"] == 2026).all())
        self.assertEqual(d.loc["b", "pos_rank"], 1)
        self.assertEqual(d.loc["a", "pos_rank"], 2)
        self.assertEqual(d.loc["c", "pos_rank"], 1)


class TestSlotMeans(unittest.TestCase):
    def test_late_rounds_pooled(self):
        from src.draft import slot_means
        p = pd.DataFrame(dict(round=[1, 1, 2, 13, 14, 15, 15], vor0=[100.0, 50.0, 30.0, 6.0, 0.0, 3.0, 3.0]))
        s = slot_means(p)
        self.assertAlmostEqual(s[1], 75.0)   # (100 + 50) / 2
        self.assertAlmostEqual(s[2], 30.0)
        for r in (13, 14, 15):              # rounds 13-15 share one mean: (6 + 0 + 3 + 3) / 4 = 3
            self.assertAlmostEqual(s[r], 3.0)
        self.assertTrue(np.isnan(s[3]))       # no picks: unknown, not 0


class TestSetValue(unittest.TestCase):
    slot = {1: 80.0, 3: 40.0, 8: 10.0, 14: 4.0, 15: 1.0}

    def test_undrafted_cost_15_then_14(self):
        from src.draft import set_value
        value = {"a": 90.0, "u1": 20.0, "u2": 12.0}
        cost = {"a": 1, "u1": None, "u2": None}
        # a: 90 - 80 = 10; two undrafted: slots 15 and 14 -> 20 + 12 - 1 - 4 = 27; total 37
        self.assertAlmostEqual(set_value(("a", "u1", "u2"), value, cost, self.slot), 37.0)
        self.assertAlmostEqual(set_value(("u1",), value, cost, self.slot), 19.0)   # 20 - 1
        self.assertAlmostEqual(set_value((), value, cost, self.slot), 0.0)

    def test_best_set_skips_negative_and_caps_size(self):
        from src.draft import best_keeper_set
        value = {"a": 90.0, "b": 30.0, "c": 45.0, "u1": 20.0, "u2": 12.0, "u3": 2.0}
        cost = {"a": 1, "b": 3, "c": 8, "u1": None, "u2": None, "u3": None}
        # surpluses alone: a 10, b -10, c 35, u1 19 (at 15); u2 adds 12 - 4 = 8 as a second undrafted; u3 adds 2 - 4 < 0
        self.assertEqual(best_keeper_set(value, cost, self.slot, 4), ("a", "c", "u1", "u2"))  # 10 + 35 + 19 + 8 = 72
        self.assertEqual(best_keeper_set(value, cost, self.slot, 2), ("c", "u1"))             # 35 + 19 = 54
        self.assertEqual(best_keeper_set(value, cost, self.slot, 1), ("c",))
        self.assertEqual(best_keeper_set({"b": 30.0}, {"b": 3}, self.slot, 4), ())           # only negative: keep none


class TestV3Flags(unittest.TestCase):
    def test_flag_within_one_se_of_weakest_keeper(self):
        from src.draft import v3_flags
        S = {"a": 30.0, "b": 10.0, "c": 8.0, "d": 2.0}
        # bootstrap draws (columns = draws); K* = {a, b}; weakest kept = b (10)
        boot = {"a": np.array([30.0, 30.0]), "b": np.array([10.0, 14.0]),
                "c": np.array([8.0, 8.0]), "d": np.array([2.0, 2.0])}
        # c - b draws: -2, -6 -> SD (ddof 1) = 2.83; 8 >= 10 - 2.83 -> flagged
        # d - b draws: -8, -12 -> SD 2.83; 2 < 7.17 -> not flagged
        f = v3_flags(S, boot, ("a", "b"))
        self.assertEqual(f, {"a", "b", "c"})

    def test_empty_set_flags_nobody(self):
        from src.draft import v3_flags
        self.assertEqual(v3_flags({"a": -1.0}, {"a": np.array([-1.0, 0.0])}, ()), set())


class TestIsoValue(unittest.TestCase):
    def test_monotone_and_clipped(self):
        from src.draft import iso_value
        pairs = pd.DataFrame(dict(pos=["WR"] * 3, pos_rank=[1, 2, 3], vor0=[100.0, 50.0, 60.0]))
        f = iso_value(pairs)
        # pool adjacent violators: ranks 2 and 3 average to 55
        self.assertAlmostEqual(f("WR", 1), 100.0)
        self.assertAlmostEqual(f("WR", 2), 55.0)
        self.assertAlmostEqual(f("WR", 50), 55.0)   # beyond the fit: clipped to the last value
        self.assertTrue(np.isnan(f("TE", 1)))      # no pairs at the position


class TestV2Choice(unittest.TestCase):
    def test_top_k_of_flagged(self):
        from src.draft import v2_choice
        p = {"a": 0.9, "b": 0.75, "c": 0.71, "d": 0.5}
        self.assertEqual(v2_choice(p, 2), ("a", "b"))       # top two at or above 0.70
        self.assertEqual(v2_choice(p, 4), ("a", "b", "c"))  # only three pass; d is not kept
        self.assertEqual(v2_choice({"d": 0.5}, 1), ())


if __name__ == "__main__":
    unittest.main()


class TestYoungBias(unittest.TestCase):
    def test_forward_residuals_fit_only_on_earlier_seasons(self):
        from src.draft import forward_residuals, young_bias
        pairs = pd.DataFrame(dict(season=[2021, 2021, 2022, 2022], pos=["RB"] * 4, pos_rank=[1, 2, 1, 2],
                                  vor0=[80.0, 20.0, 50.0, 30.0], age=[22, 28, 23, 29]))
        r = forward_residuals(pairs, [2022]).set_index("pos_rank")
        # 2022 is predicted from 2021 alone: rank 1 -> 80, rank 2 -> 20; residuals 50 - 80 = -30 and 30 - 20 = +10
        self.assertAlmostEqual(r.loc[1, "resid"], -30.0)
        self.assertAlmostEqual(r.loc[2, "resid"], 10.0)
        self.assertEqual(len(r), 2)            # 2021 has no earlier season: not predicted
        # young (age <= 24) mean -30 minus older mean +10 = -40
        self.assertAlmostEqual(young_bias(r.reset_index()), -40.0)


class TestBootSurplus(unittest.TestCase):
    def test_constant_data_gives_constant_draws_and_young_shift(self):
        from src.draft import boot_surplus
        pairs = pd.DataFrame(dict(pos=["WR", "WR"], pos_rank=[1, 2], vor0=[50.0, 50.0]))
        picks = pd.DataFrame(dict(round=[1, 1, 15], vor0=[20.0, 20.0, 5.0]))
        resid = pd.DataFrame(dict(resid=[-10.0, -10.0, 0.0, 0.0], age=[22, 23, 27, 30]))
        players = pd.DataFrame(dict(key=["y", "o", "late"], pos=["WR"] * 3, pos_rank=[1, 3, 2], cost=[1, 1, 15],
                                    young=[True, False, False]))
        S, draws = boot_surplus(pairs, picks, players, resid=resid, n=50, seed=0)
        # value 50 everywhere; slot round 1 = 20, round 15 = 5; young bias = -10 - 0 = -10
        self.assertAlmostEqual(S["o"], 30.0)      # 50 - 20
        self.assertAlmostEqual(S["y"], 20.0)      # 50 - 20 - 10
        self.assertAlmostEqual(S["late"], 45.0)   # 50 - 5
        self.assertEqual(draws["y"].shape, (50,))
        self.assertTrue(np.allclose(draws["y"], 20.0) and np.allclose(draws["late"], 45.0))
