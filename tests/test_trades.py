"""Improvement #11: trade search."""

import unittest

import pandas as pd

from src.trades import search


class TestSearch(unittest.TestCase):
    def test_finds_mutual_gain(self):
        # me: deep at WR, no TE starter of value; them: deep at TE, short at WR
        r = pd.DataFrame(dict(team=[1] * 9 + [2] * 9,
                              player=list("abcdefghi") + list("jklmnopqr"),
                              pos=["QB", "RB", "RB", "WR", "WR", "WR", "WR", "TE", "RB"] + ["QB", "RB", "RB", "WR", "WR", "TE", "TE", "TE", "RB"],
                              proj=[20, 15, 14, 14, 13, 12, 11, 2, 5] + [20, 15, 14, 8, 7, 12, 11, 10, 5],
                              spread=0.1))
        t = search(r, me=1, weeks=4, max_size=1)
        top = t.iloc[0]
        self.assertEqual(top["give"], "g")
        self.assertIn(top["get"], ("p", "q"))
        self.assertGreater(top["my_gain"], 0)
        self.assertGreaterEqual(top["their_gain"], 0)


if __name__ == "__main__":
    unittest.main()
