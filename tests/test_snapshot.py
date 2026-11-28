"""Improvement #5: run-time snapshots and as-of reads."""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src import snapshot


class TestSnapshot(unittest.TestCase):
    def test_as_of_picks_latest_before(self):
        with tempfile.TemporaryDirectory() as d:
            snapshot.SNAP = Path(d)
            for ts, v in [("20301101T1400Z", 1), ("20301103T1400Z", 2), ("20301105T1400Z", 3)]:
                p = Path(d) / "lines" / "2030_wk09" / f"{ts}.csv"
                p.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame({"v": [v]}).to_csv(p, index=False)
            got = snapshot.as_of("lines", 2030, 9, "2030-11-04T00:00Z")
            self.assertEqual(int(got["v"].iloc[0]), 2)
            self.assertIsNone(snapshot.as_of("lines", 2030, 9, "2030-10-01T00:00Z"))



class TestTrending(unittest.TestCase):
    def test_trending_rows(self):
        from src.snapshot import trending_rows
        j = [{"count": 500, "player_id": "10219"}, {"count": 300, "player_id": "4017"}]
        r = trending_rows(j, "add")
        # hand check: two rows, ranked 1 and 2 by count, kind "add"
        self.assertEqual(r["rank"].tolist(), [1, 2])
        self.assertEqual(r["sleeper_id"].tolist(), ["10219", "4017"])
        self.assertEqual(set(r["kind"]), {"add"})


if __name__ == "__main__":
    unittest.main()
