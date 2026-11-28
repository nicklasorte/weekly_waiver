"""Improvement #10: flatten The Odds API player-prop responses."""

import unittest

from src.props_snapshot import flatten


class TestFlatten(unittest.TestCase):
    def test_flatten(self):
        ev = {"id": "e1", "commence_time": "2026-12-06T18:00:00Z", "home_team": "A", "away_team": "B",
              "bookmakers": [{"key": "dk", "markets": [{"key": "player_rush_yds", "outcomes": [
                  {"name": "Over", "description": "Some Back", "point": 62.5, "price": -115}]}]}]}
        r = flatten(ev)
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["player"], "Some Back")
        self.assertEqual(r[0]["line"], 62.5)


if __name__ == "__main__":
    unittest.main()
