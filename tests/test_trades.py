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
        self.assertTrue((t["my_gain"] > t["noise"]).all() and (t["their_gain"] >= 0).all())
        both = t[(t["give"] == "g") & (t["get"] == "o")].iloc[0]  # my 4th WR for their best TE helps both
        self.assertGreater(both["my_gain"], 0)
        self.assertGreater(both["their_gain"], 0)


class TestKeeperAware(unittest.TestCase):
    def test_keeper_change(self):
        from src.trades import keeper_change
        mine = pd.Series([0.0, 10.0, 3.0], index=["a", "g", "h"])  # g is my best keeper (10), h next (3)
        incoming = pd.Series([4.0], index=["x"])
        # hand check: give g, get x -> best keeper goes from 10 to max(0, 3, 4) = 4 -> change -6
        self.assertAlmostEqual(keeper_change(mine, ["g"], incoming), -6.0)
        # give a (no keeper value), get x -> best stays 10 -> change 0
        self.assertAlmostEqual(keeper_change(mine, ["a"], incoming), 0.0)


if __name__ == "__main__":
    unittest.main()
