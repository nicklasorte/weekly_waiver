"""News plan step 3 (role-change alerts) and the avoidable zero-start measure.

Written before the code. Rules: docs/rules/backup_lookup.md, docs/rules/zero_starts.md.
"""

import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HEAD = ["team_id", "player", "espn_player_id", "pos", "pro_team", "slot", "status", "proj", "kickoff_ms", "game_id"]
CH = ["pid", "name", "team", "position", "rank", "slot", "dt"]


def _chart(rows):
    return pd.DataFrame(rows, columns=CH)


class ChartAsOf(unittest.TestCase):
    def test_latest_before_cutoff_per_team(self):
        from src.news import chart_as_of
        raw = _chart([
            (1, "a1", "A", "RB", 1, 1, 1), (2, "a2", "A", "RB", 2, 1, 1),
            (1, "a1", "A", "RB", 2, 1, 3), (2, "a2", "A", "RB", 1, 1, 3),   # A's dt-3 chart: not before cutoff 3
            (3, "b1", "B", "QB", 1, 1, 2),
        ])
        c = chart_as_of(raw, cutoff=3)
        # hand check: A -> dt 1 rows (2 rows, a1 rank 1); B -> dt 2 row. Strictly before 3.
        self.assertEqual(sorted(c.dt.tolist()), [1, 1, 2])
        self.assertEqual(int(c[(c.team == "A") & (c.pid == 1)]["rank"].iloc[0]), 1)


class BackupFor(unittest.TestCase):
    def test_rank_then_slot_then_id(self):
        from src.news import backup_for
        ch = _chart([
            (1, "injured", "X", "RB", 1, 1, 0),
            (9, "b", "X", "RB", 2, 2, 0),
            (8, "c", "X", "RB", 2, 1, 0),     # same rank, lower slot -> wins
            (7, "d", "X", "RB", 3, 1, 0),
            (4, "qb", "X", "QB", 1, 1, 0),    # other position: ignored
        ])
        # hand check: exclude 1; best rank 2 -> {9 slot 2, 8 slot 1} -> 8 ("c")
        self.assertEqual(backup_for(ch, "X", "RB", exclude=1)["name"], "c")
        ch2 = _chart([(1, "inj", "X", "TE", 1, 1, 0), (6, "e", "X", "TE", 2, 1, 0), (5, "f", "X", "TE", 2, 1, 0)])
        # hand check: rank 2 tie, slot 1 tie -> lower id 5 ("f")
        self.assertEqual(backup_for(ch2, "X", "TE", exclude=1)["name"], "f")
        # hand check: only the injured player at the position -> None
        self.assertIsNone(backup_for(ch2[ch2.pid == 1], "X", "TE", exclude=1))


def _snaps():
    # ESPN ids double as chart pids (the 2026 chart carries espn_id).
    now = [
        (7, "Kenneth Walker III", 101, "RB", "KC", 21, "OUT", 0.0, 9, 1),
        (7, "Emmett Johnson", 102, "RB", "KC", 2, "ACTIVE", 16.24, 9, 1),
        (1, "Brock Bowers", 201, "TE", "LV", 6, "OUT", 0.0, 9, 2),
        (7, "Michael Mayer", 202, "TE", "LV", 20, "ACTIVE", 5.38, 9, 2),
        (3, "Kyren Williams", 301, "RB", "LAR", 21, "INJURY_RESERVE", 0.0, 9, 3),
        (2, "Blake Corum", 302, "RB", "LAR", 23, "ACTIVE", 12.82, 9, 3),
        (12, "Josh Jacobs", 401, "RB", "GB", 20, "OUT", 0.0, 9, 4),
        (7, "Brock Purdy", 501, "QB", "SF", 20, "OUT", 0.0, 9, 5),          # rank 2 last week: not a starter
        (1, "Jordan Addison", 601, "WR", "MIN", 21, "OUT", 0.0, 9, 6),      # WR: no alert
        (10, "Drake Maye", 701, "QB", "NE", 20, "OUT", 0.0, 9, 7),          # alone on the chart
    ]
    prev = [
        (7, "Kenneth Walker III", 101, "RB", "KC", 21, "OUT", 0.0, 9, 1),
        (1, "Brock Bowers", 201, "TE", "LV", 6, "ACTIVE", 14.0, 9, 2),
        (12, "Josh Jacobs", 401, "RB", "GB", 2, "ACTIVE", 13.0, 9, 4),
        (10, "Drake Maye", 701, "QB", "NE", 20, "OUT", 0.0, 9, 7),
    ]
    before = _chart([
        (101, "Kenneth Walker", "KC", "RB", 1, 1, 0), (102, "Emmett Johnson", "KC", "RB", 2, 1, 0),
        (201, "Brock Bowers", "LV", "TE", 1, 1, 0), (202, "Michael Mayer", "LV", "TE", 2, 1, 0),
        (301, "Kyren Williams", "LA", "RB", 1, 1, 0), (302, "Blake Corum", "LA", "RB", 2, 1, 0),
        (401, "Josh Jacobs", "GB", "RB", 1, 1, 0), (402, "Emanuel Wilson", "GB", "RB", 2, 1, 0),
        (502, "Mac Jones", "SF", "QB", 1, 1, 0), (501, "Brock Purdy", "SF", "QB", 2, 1, 0),
        (701, "Drake Maye", "NE", "QB", 1, 1, 0),
    ])
    now_chart = before.assign(dt=5)
    return pd.DataFrame(now, columns=HEAD), pd.DataFrame(prev, columns=HEAD), now_chart, before


class RoleChangeAlerts(unittest.TestCase):
    def test_alerts(self):
        from src.news import role_change_alerts
        snap, prev, now_chart, before = _snaps()
        a = role_change_alerts(snap, prev, now_chart, before, named_positions={"QB", "RB", "TE"})
        # hand check, rows (Purdy rank 2 last week -> out; Addison WR -> out):
        #   Jacobs  new (ACTIVE before), backup Wilson, not rostered -> FA
        #   Bowers  new, backup Mayer, team 7, proj 5.38
        #   Kyren   new (absent from prev), backup Corum, team 2
        #   Walker  not new (OUT before), backup Johnson, team 7
        #   Maye    not new, no backup on chart
        # order: FA first, then new, then name -> Jacobs, Bowers, Kyren, Maye, Walker
        self.assertEqual(a.player.tolist(),
                         ["Josh Jacobs", "Brock Bowers", "Kyren Williams", "Drake Maye", "Kenneth Walker III"])
        r = a.set_index("player")
        self.assertEqual(r.loc["Josh Jacobs", "backup"], "Emanuel Wilson")
        self.assertEqual(r.loc["Josh Jacobs", "backup_team"], "FA")
        self.assertEqual(r.loc["Brock Bowers", "backup_team"], "7")
        self.assertAlmostEqual(float(r.loc["Brock Bowers", "backup_proj"]), 5.38)
        self.assertEqual(r.loc["Kyren Williams", "backup_team"], "2")
        self.assertEqual(r.new.tolist(), [True, True, True, False, False])
        self.assertTrue(pd.isna(r.loc["Drake Maye", "backup"]))

    def test_unnamed_positions(self):
        from src.news import role_change_alerts, format_alerts
        snap, prev, now_chart, before = _snaps()
        a = role_change_alerts(snap, prev, now_chart, before, named_positions={"RB"}).set_index("player")
        # hand check: only RB rows are named; Bowers (TE) and Maye (QB) are not
        self.assertTrue(a.loc["Josh Jacobs", "named"])
        self.assertFalse(a.loc["Brock Bowers", "named"])
        self.assertFalse(a.loc["Drake Maye", "named"])
        lines = format_alerts(a.reset_index())
        bowers = [l for l in lines if "Bowers" in l][0]
        self.assertIn("uncertain", bowers)

    def test_no_prev_snapshot(self):
        from src.news import role_change_alerts
        snap, _, now_chart, before = _snaps()
        a = role_change_alerts(snap, None, now_chart, before, named_positions={"QB", "RB", "TE"})
        # hand check: with no earlier snapshot, every alert is new; still 5 rows
        self.assertEqual(len(a), 5)
        self.assertTrue(a.new.all())


class ZeroStarts(unittest.TestCase):
    def test_classes_and_coverage(self):
        from src.news import zero_starts
        final = pd.DataFrame([
            (2026, 13, 7, 101, 2, 0.0),    # Walker
            (2026, 13, 7, 105, 4, 0.0),    # Chase
            (2026, 13, 3, 106, 4, 0.0),    # Evans
            (2026, 13, 1, 201, 6, 0.0),    # Bowers
            (2026, 13, 2, 302, 0, 12.0),   # scored
            (2026, 13, 7, 501, 20, 0.0),   # bench: ignored
            (2026, 13, 6, 107, 4, 0.0),    # Hill, no game
        ], columns=["season", "scoring_period", "team_id", "espn_player_id", "lineup_slot_id", "pts"])

        def snap(rows):
            return pd.DataFrame(rows, columns=HEAD)
        s100 = snap([(7, "Walker", 101, "RB", "KC", 2, "QUESTIONABLE", 10, 500, 1),
                     (7, "Chase", 105, "WR", "CIN", 4, "ACTIVE", 19, 500, 2),
                     (3, "Evans", 106, "WR", "SF", 4, "QUESTIONABLE", 10, 500, 3),
                     (2, "Corum", 302, "RB", "LAR", 0, "ACTIVE", 12, 500, 4),
                     (6, "Hill", 107, "WR", "FA", 4, "ACTIVE", None, None, None)])
        s200 = snap([(7, "Walker", 101, "RB", "KC", 2, "OUT", 0, 500, 1)])
        s600 = snap([(7, "Walker", 101, "RB", "KC", 2, "ACTIVE", 10, 500, 1),
                     (1, "Bowers", 201, "TE", "LV", 6, "ACTIVE", 14, 500, 5)])
        z = zero_starts(final, [(100, s100), (200, s200), (600, s600)]).set_index("espn_player_id")
        # hand check (kickoff 500; latest snapshot before it that lists the player):
        #   Walker: ts 200 OUT -> avoidable (ts 600 is after kickoff)
        #   Chase: ts 100 ACTIVE, 0 pts -> active
        #   Evans: ts 100 QUESTIONABLE -> questionable
        #   Bowers: only ts 600, after kickoff -> not_measured
        #   Corum: 12 pts -> scored
        #   Hill: no game -> avoidable (any snapshot counts; there is no lock)
        #   bench Purdy -> not a start, no row
        self.assertEqual(z["cls"].to_dict(), {101: "avoidable", 105: "active", 106: "questionable",
                                              201: "not_measured", 302: "scored", 107: "avoidable"})
        # hand check, coverage: Bowers alone has no snapshot before kickoff
        self.assertEqual(z["covered"].to_dict(), {101: True, 105: True, 106: True, 201: False, 302: True, 107: True})


class NamedPosMatchesRule(unittest.TestCase):
    def test_named_pos_from_result(self):
        import re
        from src.news import NAMED_POS
        doc = (ROOT / "docs" / "rules" / "backup_lookup.md").read_text()
        m = re.findall(r"Named positions: ([A-Z, ]+|none)", doc)
        # the latest run's line sets NAMED_POS; "none" means an empty set
        want = set() if m[-1] == "none" else {p.strip() for p in m[-1].split(",")}
        self.assertEqual(NAMED_POS, want)



class LoadChart(unittest.TestCase):
    def test_epoch_ms_and_filters(self):
        import tempfile
        from src.news import load_chart
        csv = ("dt,team,player_name,espn_id,gsis_id,pos_grp_id,pos_grp,pos_id,pos_name,pos_abb,pos_slot,pos_rank\n"
               "2026-11-27T17:24:38Z,KC,Emmett Johnson,4832955,00-1,1,3WR 1TE,1,Running Back,RB,1,1\n"
               "2026-11-27T17:24:38Z,KC,Defender,9,00-2,16,Base 4-3 D,11,Left End,LDE,1,1\n"
               "2026-11-27T17:24:38Z,KC,Receiver,10,00-3,1,3WR 1TE,2,Wide Receiver,WR,1,1\n")
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.csv"
            f.write_text(csv)
            c = load_chart(2026, path=f)
        # hand check: only the RB row survives (defense and WR dropped);
        # 2026-11-27T17:24:38Z = 1,795,800,278 s since 1970 -> 1795800278000 ms
        self.assertEqual(len(c), 1)
        self.assertEqual(int(c.dt.iloc[0]), 1795800278000)
        self.assertEqual(int(c.pid.iloc[0]), 4832955)


if __name__ == "__main__":
    unittest.main()
