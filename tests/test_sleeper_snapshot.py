"""Compare a pregame Sleeper snapshot with a later pull (open issue from the Nov 28 review)."""

import unittest

import pandas as pd

from src.sleeper_snapshot import compare


class TestCompare(unittest.TestCase):
    def test_counts_changed_projections(self):
        a = pd.DataFrame(dict(player_id=["1", "2", "3"], pts=[10.0, 5.0, 8.0]))
        b = pd.DataFrame(dict(player_id=["1", "2", "3"], pts=[10.0, 7.0, 8.2]))
        r = compare(a, b, tol=0.5)
        self.assertEqual(r["players"], 3)
        self.assertEqual(r["changed"], 1)
        self.assertAlmostEqual(r["changed_share"], 1 / 3)


if __name__ == "__main__":
    unittest.main()
