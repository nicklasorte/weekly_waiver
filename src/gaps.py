"""Helpers for the gap-review rules #12 and #13 (docs/improvements.md, reviews/red-team/2026-11-28-gaps.md)."""
from __future__ import annotations

import pandas as pd

from src.round3 import team_schedule


def return_rates(inj: pd.DataFrame, played: pd.DataFrame, games: pd.DataFrame, ks=(1, 2, 3, 4, 5)) -> dict:
    """Rule #12: share of players tagged Out for week t who played in week t + k, counting only weeks their
    team plays. `played` holds (player_id, season, week) rows for games played."""
    sched = {key: set(v) for key, v in team_schedule(games).items()}
    o = inj[(inj["report_status"] == "Out") & (inj["game_type"] == "REG")].drop_duplicates(["gsis_id", "season", "week"])
    did = set(zip(played["player_id"], played["season"], played["week"]))
    out = {}
    for k in ks:
        rows = [(p, s, w + k) for p, s, t, w in zip(o["gsis_id"], o["season"], o["team"], o["week"])
                if (w + k) in sched.get((int(s), t), set())]
        n = len(rows)
        out[k] = dict(n=n, rate=round(sum(r in did for r in rows) / n, 4) if n else None)
    return out


def first_game_back(d: pd.DataFrame, games: pd.DataFrame, min_missed: int = 2) -> pd.Series:
    """Rule #13: True where a row's target game (y_week) follows `min_missed` or more missed team games
    (team games strictly between the row's week and its target week; byes don't count)."""
    sched = team_schedule(games)
    missed = [sum(1 for g in sched.get((int(s), t), []) if w < g < y)
              for s, t, w, y in zip(d["season"], d["team"], d["week"], d["y_week"])]
    return pd.Series([m >= min_missed for m in missed], index=d.index)
