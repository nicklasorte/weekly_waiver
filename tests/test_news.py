"""News layer steps 1 and 2 (docs/news_plan.md): snapshot save and the status sweep. Written before the code."""

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HEAD = "team_id,player,espn_player_id,pos,pro_team,slot,status,proj,kickoff_ms,game_id"


def _snap():
    # ESPN lineup slots: 0 QB, 2 RB, 4 WR, 6 TE, 16 D/ST, 17 K, 20 bench, 21 IR, 23 FLEX. "now" is 1500.
    rows = [
        (7, "Purdy", 1, "QB", "SF", 0, "OUT", 18.0, 2000, 10),
        (7, "Cousins", 2, "QB", "MIN", 20, "ACTIVE", 16.0, 1000, 11),        # bench QB, already locked
        (7, "Walker", 3, "RB", "KC", 2, "QUESTIONABLE", 20.0, 3000, 12),
        (7, "Johnson", 4, "RB", "KC", 20, "ACTIVE", 8.0, 2500, 13),          # bench RB, locks before Walker
        (7, "Pitts", 5, "TE", "ATL", 6, "DOUBTFUL", 9.0, 4000, 14),
        (7, "Mayer", 6, "TE", "LV", 20, "ACTIVE", 5.0, 5000, 15),
        (7, "Chase", 7, "WR", "CIN", 4, "ACTIVE", 19.0, 3000, 16),           # healthy starter: no row
        (7, "Golden", 8, "WR", "GB", 4, "OUT", 14.0, 1000, 17),              # starter already locked
        (7, "Hall", 9, "RB", "NYJ", 23, "QUESTIONABLE", 12.0, 3000, 18),     # FLEX
        (7, "Rice", 10, "WR", "KC", 20, "ACTIVE", 9.0, 6000, 19),            # bench WR, locks after Hall
        (7, "Kamara", 11, "RB", "NO", 21, "OUT", 0.0, 3000, 20),             # IR slot: never a backup
        (3, "Other", 12, "QB", "BUF", 0, "OUT", 20.0, 3000, 21),             # other team: ignored
    ]
    return pd.DataFrame(rows, columns=HEAD.split(","))


class StatusSweep(unittest.TestCase):
    def test_actions(self):
        from src.news import status_sweep
        s = status_sweep(_snap(), team=7, now_ms=1500).set_index("starter")
        # hand check, now = 1500:
        #   Purdy OUT, only bench QB Cousins locked at 1000 -> no_backup
        #   Walker QUESTIONABLE; RB backups: Johnson 8 (locks 2500, before Walker 3000) -> break_even 8/20 = 0.40
        #   Pitts DOUBTFUL -> swap to Mayer (TE, unlocked)
        #   Golden OUT but locked at 1000 -> locked
        #   Hall QUESTIONABLE in FLEX: best unlocked RB/WR/TE backup by projection is Rice 9 (6000, after Hall) -> wait
        #   Chase healthy, Kamara on IR, team 3 -> no rows
        self.assertEqual(sorted(s.index), ["Golden", "Hall", "Pitts", "Purdy", "Walker"])
        self.assertEqual(s.loc["Purdy", "action"], "no_backup")
        self.assertEqual(s.loc["Walker", "action"], "break_even")
        self.assertAlmostEqual(s.loc["Walker", "break_even"], 0.40)
        self.assertEqual(s.loc["Walker", "backup"], "Johnson")
        self.assertEqual(s.loc["Pitts", "action"], "swap")
        self.assertEqual(s.loc["Pitts", "backup"], "Mayer")
        self.assertEqual(s.loc["Golden", "action"], "locked")
        self.assertEqual(s.loc["Hall", "action"], "wait")
        self.assertEqual(s.loc["Hall", "backup"], "Rice")

    def test_no_game_is_flagged(self):
        from src.news import status_sweep
        d = _snap()
        d.loc[d["player"] == "Chase", ["kickoff_ms", "proj"]] = [None, 0.0]
        s = status_sweep(d, team=7, now_ms=1500).set_index("starter")
        # hand check: Chase is ACTIVE but his team has no game (bye) -> swap to the best unlocked WR, Rice 9
        self.assertEqual(s.loc["Chase", "action"], "swap")
        self.assertEqual(s.loc["Chase", "backup"], "Rice")

    def test_lines(self):
        from src.news import format_sweep, status_sweep
        lines = format_sweep(status_sweep(_snap(), team=7, now_ms=1500))
        # hand check: one line per flagged starter, the break-even printed to two places
        self.assertEqual(len(lines), 5)
        self.assertTrue(any("Walker" in l and "0.40" in l for l in lines))


class SaveSnapshot(unittest.TestCase):
    def test_checksum_and_path(self):
        import src.news as news
        csv = HEAD + "\n7,A,100,QB,SF,0,ACTIVE,10,2000,1\n7,B,250,RB,KC,2,OUT,0,3000,2"
        with tempfile.TemporaryDirectory() as tmp:
            old = news.SNAP
            news.SNAP = Path(tmp)
            try:
                # hand check: 2 rows, ids 100 + 250 = 350 -> saved; a wrong sum or count must refuse
                p = news.save_snapshot(csv, 2026, 13, rows=2, id_sum=350, ts="20261201T140000Z")
                self.assertTrue(p.exists())
                self.assertEqual(p.parent.name, "2026_wk13")
                self.assertEqual(p.parent.parent.name, "espn")
                with self.assertRaises(ValueError):
                    news.save_snapshot(csv, 2026, 13, rows=2, id_sum=351, ts="20261201T140001Z")
                with self.assertRaises(ValueError):
                    news.save_snapshot(csv, 2026, 13, rows=3, id_sum=350, ts="20261201T140002Z")
            finally:
                news.SNAP = old

    def test_latest_snapshot(self):
        import src.news as news
        with tempfile.TemporaryDirectory() as tmp:
            old = news.SNAP
            news.SNAP = Path(tmp)
            try:
                d = Path(tmp) / "espn" / "2026_wk13"
                d.mkdir(parents=True)
                (d / "20261201T140000Z.csv").write_text(HEAD + "\n7,A,1,QB,SF,0,ACTIVE,10,2000,1\n")
                (d / "20261206T163000Z.csv").write_text(HEAD + "\n7,B,2,QB,SF,0,OUT,0,2000,1\n")
                # hand check: the latest file (Dec 6) is the one returned, with its time stamp
                snap, ts = news.latest_snapshot(2026, 13)
                self.assertEqual(snap["player"].tolist(), ["B"])
                self.assertEqual(ts, "20261206T163000Z")
            finally:
                news.SNAP = old


if __name__ == "__main__":
    unittest.main()
