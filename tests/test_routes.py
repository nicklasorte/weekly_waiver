"""Improvement #7: route counts from participation data."""

import unittest

import pandas as pd

from src.routes import count_routes, rate_features


class TestRoutes(unittest.TestCase):
    def test_count_routes_on_dropbacks(self):
        part = pd.DataFrame(dict(season=2030, week=1, posteam="AAA", qb_dropback=[1, 1, 0],
                                 offense_players=["a;b;q", "a;q", "a;b;q"], offense_positions=["WR;TE;QB", "WR;QB", "WR;TE;QB"]))
        r = count_routes(part).set_index("player_id")
        self.assertEqual(int(r.loc["a", "routes"]), 2)
        self.assertEqual(int(r.loc["b", "routes"]), 1)
        self.assertNotIn("q", r.index)  # QBs don't run routes
        self.assertEqual(int(r.loc["a", "team_dropbacks"]), 2)

    def test_rate_features_season_to_date(self):
        g = pd.DataFrame(dict(player_id="a", season=2030, week=[1, 2], routes=[10, 30], team_dropbacks=[20, 40],
                              targets=[2, 9], rec_yds=[20, 60]))
        f = rate_features(g)
        self.assertAlmostEqual(f["us_tprr"].iloc[1], 11 / 40)
        self.assertAlmostEqual(f["us_route_share"].iloc[1], 40 / 60)


if __name__ == "__main__":
    unittest.main()
