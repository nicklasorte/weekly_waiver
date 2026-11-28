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
