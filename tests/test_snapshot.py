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


if __name__ == "__main__":
    unittest.main()
