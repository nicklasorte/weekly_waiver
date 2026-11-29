"""Wire model as the playoff-board default (docs/rules/e3_pooled.md passed Nov 28, 2026)."""
from __future__ import annotations

import inspect
import unittest

import pandas as pd

import src.playoffs as po


def _panel() -> pd.DataFrame:
    rows = []
    roster = [("QB1", "QB", 20.0), ("RB1", "RB", 10.0), ("RB2", "RB", 10.0), ("RB3", "RB", 1.0),
              ("WR1", "WR", 10.0), ("WR2", "WR", 10.0), ("WR3", "WR", 3.0), ("TE1", "TE", 5.0)]
    for name, pos, pts in roster:
        for w in (1, 2, 3):
            rows.append(dict(season=2030, week=w, player_id=name, player_display_name=name, position=pos,
                             team="AAA", pts=pts, on_wire=False))
    for name, pts in (("WX", 8.0), ("WY", 4.0)):
        for w in (1, 2, 3):
            rows.append(dict(season=2030, week=w, player_id=name, player_display_name=name, position="WR",
                             team="AAA", pts=pts, on_wire=True))
    return pd.DataFrame(rows)


def _games() -> pd.DataFrame:
    return pd.DataFrame(dict(season=[2030], game_type=["REG"], week=[14], home_team=["AAA"], away_team=["BBB"]))


def _roster() -> pd.DataFrame:
    p = _panel()
    return p[~p["on_wire"]].drop_duplicates("player_id")[["player_display_name", "position"]].rename(
        columns={"player_display_name": "name"}).reset_index(drop=True)


def _wire(rows) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["player_id", "season", "week", "pred"])


def _board(method, wire=None, week=3):
    t, _ = po.score_current(_panel(), _games(), 2030, week, [14], _roster(), method=method, final_weeks=[],
                            wire_preds=wire)
    return t.set_index("player_display_name")["gain_weighted"].to_dict()


class WireDefault(unittest.TestCase):
    def test_default_method_is_wire(self):
        self.assertEqual(po.DEFAULT_METHOD, "wire_ppg")
        self.assertEqual(inspect.signature(po.score_current).parameters["method"].default, "wire_ppg")

    # Hand-worked shrunk values (SHRINK_K = 3, 3 games each). WR prior = mean season ppg of the wire pool
    # (WX 8, WY 4) = 6; QB/RB/TE have no pool players, so their prior is the mean of all ten players = 81 / 10 = 8.1.
    # Roster: QB1 (60+24.3)/6 = 14.05, RB1 = RB2 = (30+24.3)/6 = 9.05, RB3 (3+24.3)/6 = 4.55,
    #         WR1 = WR2 = (30+18)/6 = 8, WR3 (9+18)/6 = 4.5, TE1 (15+24.3)/6 = 6.55.
    # Base lineup WRs 8, 8, 4.5 and FLEX RB3 4.55. Roster players have no wire prediction, so they keep shrunk.

    def test_shrunk_still_available(self):
        # WX shrunk (24+18)/6 = 7: drop WR3 -> WRs 8, 8, 7, FLEX RB3 stays: gain 7 - 4.5 = 2.5
        #   (drop RB3 instead: +2.5 - 0.05 = 2.45, smaller)
        # WY shrunk (12+18)/6 = 5: drop WR3 -> gain 5 - 4.5 = 0.5
        g = _board("shrunk_ppg")
        self.assertAlmostEqual(g["WX"], 2.5)
        self.assertAlmostEqual(g["WY"], 0.5)

    # Final review (Nov 28): gain stays on the roster's shrunk scale; wire_ppg only orders free agents. These three
    # tests replace W1's originals, which expected gain on the wire scale and a shrunk fallback (the reviewed bug).

    def _wire_board(self, wire):
        t, lineup = po.score_current(_panel(), _games(), 2030, 3, [14], _roster(), method="wire_ppg",
                                     final_weeks=[], wire_preds=wire)
        return t.set_index("player_display_name"), lineup

    def test_wire_ranks_by_wire_prediction(self):
        t, _ = self._wire_board(_wire([("WX", 2030, 3, 2.0), ("WY", 2030, 3, 9.0)]))
        # hand check: gain on shrunk scale as in test_shrunk_still_available: WX 2.5, WY 0.5; wire_ppg reported 2.0, 9.0
        self.assertAlmostEqual(t.loc["WX", "gain_weighted"], 2.5)
        self.assertAlmostEqual(t.loc["WY", "gain_weighted"], 0.5)
        self.assertEqual(t.loc["WY", "wire_ppg"], 9.0)

    def test_player_without_prediction_keeps_shrunk(self):
        # partly finished refit: WX has no week-3 row, only week 2 -> wire_ppg 0.5 (latest at or before week 3);
        # gain stays on the shrunk scale: WX 2.5, WY 0.5
        t, _ = self._wire_board(_wire([("WY", 2030, 3, 9.0), ("WX", 2030, 2, 0.5)]))
        self.assertEqual(t.loc["WX", "wire_ppg"], 0.5)
        self.assertAlmostEqual(t.loc["WX", "gain_weighted"], 2.5)
        self.assertAlmostEqual(t.loc["WY", "gain_weighted"], 0.5)

    def test_roster_players_keep_shrunk(self):
        # a rostered WR3 with a wire prediction of 0.1 keeps shrunk 4.5; gains as above (WX 2.5, WY 0.5)
        t, lineup = self._wire_board(_wire([("WX", 2030, 3, 2.0), ("WY", 2030, 3, 9.0), ("WR3", 2030, 3, 0.1)]))
        self.assertAlmostEqual(float(lineup.set_index("name").loc["WR3", "ppg"]), 4.5)
        self.assertAlmostEqual(t.loc["WX", "gain_weighted"], 2.5)
        self.assertAlmostEqual(t.loc["WY", "gain_weighted"], 0.5)

    def test_stale_predictions_stop(self):
        # predictions stop at week 2 (the refit hasn't seen week 3): don't silently fall back to shrunk for everyone
        wire = _wire([("WX", 2030, 2, 2.0), ("WY", 2030, 2, 9.0)])
        with self.assertRaises(SystemExit) as cm:
            _board("wire_ppg", wire)
        self.assertIn("--refit main", str(cm.exception))

    def test_missing_file_stops(self):
        old = po.WIRE_PREDS
        po.WIRE_PREDS = po.ROOT / "does_not_exist.csv.gz"
        try:
            with self.assertRaises(SystemExit):
                _board("wire_ppg", None)
        finally:
            po.WIRE_PREDS = old


if __name__ == "__main__":
    unittest.main()


class WireScaleFix(unittest.TestCase):
    """Final review (Nov 28): wire_ppg orders free agents; lineup gain stays on the roster's shrunk_ppg scale."""

    def test_latest_prior_prediction_and_missing(self):
        from src.playoffs import attach_wire
        rates = pd.DataFrame(dict(shrunk_ppg=[10.0, 9.0, 8.0]), index=["a", "b", "c"])
        preds = pd.DataFrame(dict(player_id=["a", "b", "b"], season=2026, week=[11, 9, 12], pred=[7.0, 6.0, 99.0]))
        out = attach_wire(rates, preds, 2026, 11)
        # hand check: a has a Week 11 prediction (7.0); b's latest at or before Week 11 is Week 9 (6.0; the
        # Week 12 row is in the future and ignored); c has none -> NaN and flagged
        self.assertEqual(out.loc["a", "wire_ppg"], 7.0)
        self.assertEqual(out.loc["b", "wire_ppg"], 6.0)
        self.assertTrue(pd.isna(out.loc["c", "wire_ppg"]))
        self.assertEqual(out["wire_missing"].tolist(), [False, False, True])

    def test_order_by_gain_then_wire(self):
        from src.playoffs import order_board
        t = pd.DataFrame(dict(player_display_name=["x", "y", "z", "w"], gain_weighted=[0.0, 0.0, 0.0, 1.5],
                              wire_ppg=[5.0, 7.0, float("nan"), 1.0]))
        # hand check: w first (gain 1.5); then ties at 0 ordered by wire_ppg: y 7, x 5; z (no prediction) last
        self.assertEqual(order_board(t)["player_display_name"].tolist(), ["w", "y", "x", "z"])
