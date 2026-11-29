"""Playoff ranges v2 helpers (docs/rules/playoff_ranges_v2.md)."""
import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def _mod():
    spec = importlib.util.spec_from_file_location("prv2", ROOT / "scripts" / "playoff_ranges_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class NeededScale(unittest.TestCase):
    def test_scale_that_just_covers(self):
        m = _mod()
        e = pd.Series([6.0, -3.0, 0.0, 2.0])
        lo = pd.Series([-6.0, -6.0, -6.0, -4.0])
        hi = pd.Series([4.0, 4.0, 4.0, 8.0])
        # 6/4 = 1.5 ; -3/-6 = 0.5 ; 0 ; 2/8 = 0.25
        np.testing.assert_allclose(m.needed_scale(e, lo, hi).to_numpy(), [1.5, 0.5, 0.0, 0.25])

    def test_wrong_sign_offset_stops(self):
        m = _mod()
        with self.assertRaises(ValueError):
            m.needed_scale(pd.Series([1.0]), pd.Series([0.5]), pd.Series([4.0]))   # lo must be < 0


class Factor(unittest.TestCase):
    def test_eighty_percent_of_rows_covered_at_c(self):
        m = _mod()
        s = pd.Series(np.arange(1, 11) / 10.0)          # 0.1 .. 1.0
        c = m.widen_factor(s, 0.8)
        # numpy linear 80th percentile of 0.1..1.0 = 0.1 + 0.8 * 0.9 = 0.82; 8 of 10 scores are <= 0.82
        self.assertAlmostEqual(c, 0.82)
        self.assertEqual(int((s <= c).sum()), 8)


class Verdict(unittest.TestCase):
    def test_named_outcomes(self):
        m = _mod()
        ok = {"QB": dict(n=100, cov=0.75), "RB": dict(n=200, cov=0.80)}
        self.assertEqual(m.verdict(0.79, ok), "PASS")
        self.assertEqual(m.verdict(0.769, ok), "FAIL, low")
        self.assertEqual(m.verdict(0.831, ok), "FAIL, high")
        bad = {"QB": dict(n=50, cov=0.69), "RB": dict(n=200, cov=0.82)}
        self.assertEqual(m.verdict(0.79, bad), "FAIL, position")
        small = {"QB": dict(n=49, cov=0.60), "RB": dict(n=200, cov=0.82)}   # under 50 rows doesn't count
        self.assertEqual(m.verdict(0.79, small), "PASS")
        self.assertEqual(m.verdict(0.77, ok), "PASS")                           # edges are inside the band
        self.assertEqual(m.verdict(0.83, ok), "PASS")


if __name__ == "__main__":
    unittest.main()
