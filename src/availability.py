"""Chance each player plays a given week, for the live tools.

Validated as round-3 experiment E2 (docs/experiments_round3.md): a per-position
gradient-boosted classifier on games played, snap share, team games missed,
games since his last appearance, and that week's injury report and practice
status. Brier 0.11-0.12 against 0.18 for injury status alone, in every season
of 2014-2022 and 2023-2026. Expected points = P(plays) x the points projection
cut the average miss by about 0.24 points per player per week.

Live features are built the same way as the training rows
(src/round3.availability_rows); tests/test_availability.py pins that.

    python -m src.availability refresh-injuries 2026   # pull this week's injury reports
    python -m src.availability --season 2026 --target-week 12 --roster data/roster.yaml
"""

from __future__ import annotations

import argparse
import io
import sys
import urllib.request

import numpy as np
import pandas as pd

from src.points_lab import POSITIONS, ROOT, build_frame
from src.round3 import AV_F, AV_PRACT, AV_STATUS, GAMES, INJ, availability_rows, load_injuries, team_schedule

INJ_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.csv"
INJ_COLS = ["season", "game_type", "team", "week", "gsis_id", "position", "full_name", "report_status", "practice_status"]


def refresh_injuries(seasons: list[int]) -> pd.DataFrame:
    """Re-download nflverse injury reports for `seasons` and merge into the committed file."""
    old = pd.read_csv(INJ, low_memory=False)
    new = []
    for y in seasons:
        with urllib.request.urlopen(INJ_URL.format(year=y)) as r:
            df = pd.read_csv(io.BytesIO(r.read()), low_memory=False)
        new.append(df[df["position"].isin(["QB", "RB", "WR", "TE", "FB"])][INJ_COLS])
    out = pd.concat([old[~old["season"].isin(seasons)]] + new, ignore_index=True).sort_values(["season", "week", "team"])
    out.to_csv(INJ, index=False)
    return out


def last_completed_week(d: pd.DataFrame, games: pd.DataFrame, season: int) -> int:
    """The one definition of "last completed week" for live use (red team RT-18 and its REVIEW.md rule):
    the latest regular-season week in which every game has a final score, and never later than the latest
    week in the stats frame (stats lag scores)."""
    frame = d.loc[d["season"] == season, "week"]
    frame_last = int(frame.max()) if len(frame) else 0
    g = games[(games["season"] == season) & (games["game_type"] == "REG")]
    if "home_score" not in g or not g["home_score"].notna().any():
        return frame_last
    final = g.groupby("week")["home_score"].apply(lambda x: x.notna().all())
    done = final[final].index
    return min(int(done.max()) if len(done) else 0, frame_last)


def features_for(d: pd.DataFrame, games: pd.DataFrame, inj: pd.DataFrame, season: int, target_week: int,
                 player_ids) -> pd.DataFrame:
    """Availability features for each player's latest appearance before `target_week`."""
    sched = team_schedule(games)
    last = last_completed_week(d, games, season)
    if target_week > last + 1:
        # Review 5 and red team RT-18 (Nov 28, 2026): a target past the data counted unplayed games as missed.
        raise ValueError(f"target week {target_week} is past the data (last completed week {last}); "
                         f"refresh the data or target week {last + 1}")
    rows = d[(d["season"] == season) & (d["week"] < target_week) & d["player_id"].isin(list(player_ids))]
    rows = rows.sort_values("week").groupby("player_id").tail(1)
    out = []
    for r in rows.itertuples(index=False):
        ws = sched.get((int(r.season), r.team), [])
        gap = sum(1 for w in ws if r.week < w < target_week)
        played_games = sum(1 for w in ws if w <= r.week)
        out.append(dict(player_id=r.player_id, season=int(r.season), week=int(r.week), t=int(target_week),
                        position=r.position, team=r.team, g=r.g, snap=r.snap, u3_snap=r.u3_snap, us_snap=r.us_snap,
                        gap=gap, missed_so_far=played_games - r.g, team_plays=target_week in ws))
    f = pd.DataFrame(out)
    if f.empty:
        return f
    f = f.merge(inj.rename(columns={"week": "t"}), on=["player_id", "season", "t"], how="left")
    for s in AV_STATUS:
        f[f"st_{s}"] = (f["report_status"] == s).astype(int)
    for p in AV_PRACT:
        f[f"pr_{p.split()[0]}"] = (f["practice_status"] == p).astype(int)
    return f


def fit(d: pd.DataFrame, games: pd.DataFrame, inj: pd.DataFrame) -> dict:
    """One classifier per position on every availability row in the frame (all completed weeks)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    a = availability_rows(d, games, inj)
    models = {}
    for pos in POSITIONS:
        g = a[a["position"] == pos]
        clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                             min_samples_leaf=40, random_state=0)
        clf.fit(g[AV_F], g["played"])
        models[pos] = clf
    return models


# Status play rates, 2023-2026 walk-forward rows (outputs/experiments/round3/availability_rows.csv.gz):
# Doubtful 1 of 171 played (0.006), Out 0 of 1,248 (all rows in the file, 2022-2026). The classifier can't learn Doubtful (too few rows per
# leaf) and gave about 0.45, so these statuses override it (red-team finding, Nov 28, 2026).
STATUS_CAP = {"Doubtful": 0.01, "Out": 0.0}


def apply_status_overrides(f: pd.DataFrame) -> pd.DataFrame:
    f = f.copy()
    for st, cap in STATUS_CAP.items():
        m = f["report_status"] == st
        f.loc[m, "p_play"] = np.minimum(f.loc[m, "p_play"], cap)
    return f


def play_probability(season: int, target_week: int, player_ids, d: pd.DataFrame | None = None) -> pd.DataFrame:
    """P(plays in target_week) per player, with the injury status it used. Bye week -> 0."""
    d = build_frame() if d is None else d
    games = pd.read_csv(GAMES, low_memory=False)
    inj = load_injuries()
    f = features_for(d, games, inj, season, target_week, player_ids)
    if f.empty:
        return pd.DataFrame(columns=["player_id", "p_play", "report_status", "last_played_week", "team_plays"])
    models = fit(d, games, inj)
    f["p_play"] = np.nan
    for pos, m in models.items():
        idx = f["position"] == pos
        if idx.any():
            f.loc[idx, "p_play"] = m.predict_proba(f.loc[idx, AV_F])[:, 1]
    f.loc[~f["team_plays"], "p_play"] = 0.0
    # Questionable recalibration (improvement #1). It missed its registered calibration bar (worst bin 0.089 after RT-11 restored the 2022 rows
    # against 0.05) but beat the classifier on Brier in 4 of 4 seasons; adopted by Nick's decision, Nov 28, 2026.
    from src.q_calib import apply_questionable, live_from_rows
    live = live_from_rows()
    if live is not None:
        f = apply_questionable(f, live)
    f = apply_status_overrides(f)
    f["has_report"] = inj[(inj["season"] == season) & (inj["week"] == target_week)].shape[0] > 0
    return f.rename(columns={"week": "last_played_week"})[
        ["player_id", "p_play", "report_status", "practice_status", "last_played_week", "team_plays", "has_report"]]


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "refresh-injuries":
        seasons = [int(x) for x in argv[1:]]
        out = refresh_injuries(seasons)
        for s in seasons:
            print(s, "latest report week:", int(out[out["season"] == s]["week"].max()))
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--target-week", type=int, required=True)
    ap.add_argument("--roster", default=str(ROOT / "data" / "roster.yaml"))
    a = ap.parse_args(argv)
    from src.playoffs import load_roster, name_key
    d = build_frame()
    r = load_roster(a.roster)
    names = d[d["season"] == a.season][["player_id", "player_display_name"]].drop_duplicates("player_id")
    names["key"] = name_key(names["player_display_name"]).to_numpy()
    r["key"] = name_key(r["name"]).to_numpy()
    r = r.merge(names, on="key", how="left")
    p = play_probability(a.season, a.target_week, r["player_id"].dropna(), d)
    t = r.merge(p, on="player_id", how="left")[["name", "position", "p_play", "report_status", "last_played_week"]]
    print(t.round(2).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
