"""Improvement #9: tie labels from the bagged spread."""

import unittest

from src.points_lab import is_tie


class TestTie(unittest.TestCase):
    def test_gap_below_spread_is_tie(self):
        self.assertTrue(is_tie(10.0, 10.8, 0.6, 0.7))
        self.assertFalse(is_tie(10.0, 12.0, 0.6, 0.7))


if __name__ == "__main__":
    unittest.main()
