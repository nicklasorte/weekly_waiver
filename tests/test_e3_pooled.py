"""Pooled E3 retest helpers (docs/rules/e3_pooled.md)."""
import importlib.util
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("e3_pooled", ROOT / "scripts" / "e3_pooled.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _cells(rows):
    out = []
    for season, pos, window, dw, wire, shrunk in rows:
        for meth, v in (("wire_ppg", wire), ("shrunk_ppg", shrunk)):
            out.append(dict(season=season, position=pos, window=window, decision_week=dw, method=meth, topk_actual=v))
    return pd.DataFrame(out)


class ClusterDiffs(unittest.TestCase):
    def test_mean_over_both_windows_in_one_cluster(self):
        m = _mod()
        c = _cells([
            (2024, "RB", "late", 10, 60.0, 48.0),   # +12 / 3 / 4 = +1.0
            (2024, "RB", "mid", 4, 36.0, 48.0),     # -12 / 12 = -1.0
            (2024, "RB", "mid", 5, 72.0, 48.0),     # +24 / 12 = +2.0
            (2026, "WR", "mid", 4, 30.0, 42.0),     # 2026 has only the mid window (partly finished season): -1.0
        ])
        d = m.cluster_diffs(c)
        self.assertEqual(len(d), 2)                                  # clusters are season x position, not windows
        self.assertAlmostEqual(d.loc[(2024, "RB")], 2.0 / 3)          # (1 - 1 + 2) / 3
        self.assertAlmostEqual(d.loc[(2026, "WR")], -1.0)

    def test_missing_method_in_a_cell_is_an_error(self):
        m = _mod()
        c = _cells([(2024, "RB", "late", 10, 60.0, 48.0)])
        c = c[~((c["method"] == "shrunk_ppg"))]
        with self.assertRaises(ValueError):
            m.cluster_diffs(c)


class Outcome(unittest.TestCase):
    def test_named_outcomes(self):
        m = _mod()
        self.assertEqual(m.outcome(0.5, 0.01), "PASS")
        self.assertEqual(m.outcome(0.5, 0.0), "FAIL, positive")      # lower bound must be strictly above zero
        self.assertEqual(m.outcome(0.0, -0.4), "FAIL, not positive")
        self.assertEqual(m.outcome(-0.2, -0.6), "FAIL, not positive")

    def test_pooled_constant_clusters(self):
        m = _mod()
        d = pd.Series([1.0, 1.0, 1.0, 1.0], index=pd.MultiIndex.from_tuples(
            [(2023, "QB"), (2023, "RB"), (2024, "QB"), (2024, "RB")]))
        r = m.pooled(d, n_boot=200, seed=0)
        # every bootstrap mean of four 1.0s is 1.0, so the interval is [1, 1]
        self.assertAlmostEqual(r["mean"], 1.0)
        self.assertAlmostEqual(r["ci_lo"], 1.0)
        self.assertAlmostEqual(r["ci_hi"], 1.0)
        self.assertEqual(r["clusters"], 4)
        self.assertEqual(r["positive"], 4)
        self.assertEqual(r["outcome"], "PASS")

    def test_pooled_mixed_clusters_crosses_zero(self):
        m = _mod()
        d = pd.Series([3.0, -3.0, 1.0, -1.0], index=pd.MultiIndex.from_tuples(
            [(2023, "QB"), (2023, "RB"), (2024, "QB"), (2024, "RB")]))
        r = m.pooled(d, n_boot=2000, seed=0)
        self.assertAlmostEqual(r["mean"], 0.0)                         # (3 - 3 + 1 - 1) / 4
        self.assertEqual(r["positive"], 2)
        self.assertLess(r["ci_lo"], 0.0)
        self.assertEqual(r["outcome"], "FAIL, not positive")


class UnmatchedShare(unittest.TestCase):
    def test_share_of_pool_player_weeks_without_a_prediction(self):
        m = _mod()
        pool = pd.DataFrame(dict(player_id=["a", "b", "c", "d"], season=[2026] * 4, week=[4, 4, 4, 5]))
        preds = pd.DataFrame(dict(player_id=["a", "b", "d", "d"], season=[2026] * 4, week=[4, 4, 4, 6], pred=1.0))
        # c (week 4) has none; d has week 4 and 6 but not week 5 -> 2 of 4 missing
        self.assertAlmostEqual(m.unmatched_share(pool, preds), 0.5)


if __name__ == "__main__":
    unittest.main()
