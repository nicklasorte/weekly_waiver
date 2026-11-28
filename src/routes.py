"""Improvement #7 (X5, rule in docs/improvements.md): route features from nflverse participation data.

On every QB dropback, each WR, TE, and RB on the field counts as running a route (an approximation: some block).
    python -I -m src.routes build     # reads /tmp/src/part/pbp_participation_YYYY.csv (2016+; 2026 not yet published)
"""

from __future__ import annotations

import sys
from pathlib import Path

from src.paths import DP, EXTERNAL, require  # noqa: F401

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PART = EXTERNAL / "part"
FEATURES = ROOT / "data" / "processed" / "route_features.csv"
SKILL = {"WR", "TE", "RB", "FB"}


def count_routes(part: pd.DataFrame) -> pd.DataFrame:
    db = part[part["qb_dropback"] == 1]
    team = db.groupby(["season", "week", "posteam"]).size().rename("team_dropbacks").reset_index()
    rows = []
    for s, w, t, ids, ps in zip(db["season"], db["week"], db["posteam"], db["offense_players"], db["offense_positions"]):
        if not isinstance(ids, str) or not isinstance(ps, str):
            continue
        for i, p in zip(ids.split(";"), ps.split(";")):
            if p in SKILL:
                rows.append((s, w, t, i))
    r = pd.DataFrame(rows, columns=["season", "week", "posteam", "player_id"]).value_counts().rename("routes").reset_index()
    return r.merge(team, on=["season", "week", "posteam"], how="left")


def rate_features(g: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date and last-3 route share, targets per route, and yards per route (ratios of sums)."""
    g = g.sort_values(["player_id", "season", "week"]).copy()
    by = g.groupby(["player_id", "season"])
    out = g[["player_id", "season", "week"]].copy()
    for pre, fn in (("us", lambda s: s.cumsum()), ("u3", lambda s: s.rolling(3, min_periods=1).sum())):
        S = {c: by[c].transform(fn) for c in ("routes", "team_dropbacks", "targets", "rec_yds")}
        out[f"{pre}_route_share"] = S["routes"] / S["team_dropbacks"].where(S["team_dropbacks"] > 0)
        out[f"{pre}_tprr"] = S["targets"] / S["routes"].where(S["routes"] > 0)
        out[f"{pre}_yprr"] = S["rec_yds"] / S["routes"].where(S["routes"] > 0)
    return out


def build() -> pd.DataFrame:
    from src.xfp import load_pbp
    pbp = load_pbp()
    keys = pbp[["season", "week", "posteam", "old_game_id", "play_id", "qb_dropback"]] if "old_game_id" in pbp else None
    parts = []
    for f in sorted(PART.glob("pbp_participation_*.csv")):
        p = pd.read_csv(f, usecols=lambda c: c in {"old_game_id", "play_id", "offense_players", "offense_positions"}, low_memory=False)
        if p.empty:
            continue
        parts.append(p)
    part = pd.concat(parts, ignore_index=True)
    # 2016-2022 files have no offense_positions; fill them from the panels' player positions
    pos = pd.concat([pd.read_csv(ROOT / "data" / "processed" / f, usecols=["player_id", "position"])
                     for f in ("panel_2013_2022.csv", "panel.csv")]).drop_duplicates("player_id").set_index("player_id")["position"].to_dict()
    miss = part["offense_positions"].isna() if "offense_positions" in part else pd.Series(True, index=part.index)
    if "offense_positions" not in part:
        part["offense_positions"] = np.nan
    part.loc[miss, "offense_positions"] = [";".join(pos.get(i, "X") for i in ids.split(";")) if isinstance(ids, str) else np.nan
                                           for ids in part.loc[miss, "offense_players"]]
    raw = pd.concat([pd.read_csv(x, usecols=["season", "week", "season_type", "posteam", "old_game_id", "play_id", "qb_dropback"],
                                 low_memory=False) for x in sorted((ROOT / "data" / "raw").glob("play_by_play_*.csv.gz"))])
    raw = raw[raw["season_type"] == "REG"]
    part = part.merge(raw, on=["old_game_id", "play_id"], how="inner")
    r = count_routes(part)
    tg = pbp[(pbp["pass_attempt"] == 1) & pbp["receiver_player_id"].notna() & (pbp["sack"].fillna(0) == 0)]
    tg = tg.groupby(["season", "week", "receiver_player_id"]).agg(targets=("pass_attempt", "size"),
                                                                 rec_yds=("receiving_yards", "sum")).reset_index()
    g = r.merge(tg.rename(columns={"receiver_player_id": "player_id"}), on=["season", "week", "player_id"], how="left").fillna(
        {"targets": 0, "rec_yds": 0})
    # A player listed under two teams in one week (16 cases, 2021): one row per player-week
    g = g.groupby(["player_id", "season", "week"], as_index=False).agg(
        routes=("routes", "sum"), team_dropbacks=("team_dropbacks", "sum"), targets=("targets", "first"), rec_yds=("rec_yds", "first"))
    f = rate_features(g)
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    f.to_csv(FEATURES, index=False)
    return f


def add_route_features(d: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Merge route features onto lab rows (week w features predict the next game). Missing (no routes that week)
    carries the player's latest earlier value within the season."""
    cols = [c for c in f.columns if c.startswith(("us_", "u3_"))]
    d = d.merge(f, on=["player_id", "season", "week"], how="left").sort_values(["player_id", "season", "week"])
    d[cols] = d.groupby(["player_id", "season"])[cols].ffill()
    return d


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    f = build()
    print(f.shape, f.groupby("season").size().to_dict())
    return 0


if __name__ == "__main__":
    sys.exit(main())
