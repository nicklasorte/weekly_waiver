"""Snap and stat names must join when one side carries a suffix (review finding, Nov 28, 2026)."""

import unittest

import pandas as pd

from src.features import join_key


class TestJoinKey(unittest.TestCase):
    def test_suffixes_dropped(self):
        a = join_key(pd.Series(["Brian Thomas Jr.", "Deebo Samuel Sr.", "John Metchie III", "Ollie Gordon II", "Ja'Marr Chase"]))
        b = join_key(pd.Series(["Brian Thomas", "Deebo Samuel", "John Metchie", "Ollie Gordon", "JaMarr Chase"]))
        self.assertEqual(a.tolist(), b.tolist())

    def test_names_ending_in_v_letters_survive(self):
        self.assertEqual(join_key(pd.Series(["Kavontae Turpin", "Devin Singletary"])).tolist(),
                         ["kavontae turpin", "devin singletary"])


if __name__ == "__main__":
    unittest.main()


class TestNicknameFallback(unittest.TestCase):
    def test_last_name_fallback_within_team_week(self):
        from src.features import attach_snaps
        stats = pd.DataFrame(dict(player_display_name=["Gabe Davis", "Josh Allen"], team="BUF", week=1, season=2023))
        snaps = pd.DataFrame(dict(player=["Gabriel Davis", "Josh Allen"], team="BUF", week=1, season=2023, offense_pct=[0.9, 1.0]))
        m = attach_snaps(stats, snaps)
        self.assertEqual(m.set_index("player_display_name")["snap"].to_dict(), {"Gabe Davis": 0.9, "Josh Allen": 1.0})

    def test_no_fallback_when_last_name_is_ambiguous(self):
        from src.features import attach_snaps
        stats = pd.DataFrame(dict(player_display_name=["Gabe Davis"], team="BUF", week=1, season=2023))
        snaps = pd.DataFrame(dict(player=["Gabriel Davis", "Ray Davis"], team="BUF", week=1, season=2023, offense_pct=[0.9, 0.4]))
        self.assertEqual(len(attach_snaps(stats, snaps)), 0)
