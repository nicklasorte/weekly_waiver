"""Rerun the live trade search with the red team fixes (Nov 28, 2026): NFL byes, ESPN view, keeper flags,
injury cases. Reads the live roster export and writes the search to outputs/playoffs/<season>/.

    python scripts/trade_search_live.py --season 2026 --week 13

ESPN view: ESPN's own projection for each playoff week, for every rostered player
(data/history/league/espn_proj_<season>_wk14_17.csv, pulled from the league in the browser). The run stops
if more than 1% of projected points have no ESPN match. Without that file it falls back to our roster's
single-week ESPN numbers, and other teams' ESPN view is ours (`espn_missing`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.features import join_key  # noqa: E402
from src.trades import PLAYOFF_WEEKS, add_byes, keeper_flags, search  # noqa: E402

MAX_UNMATCHED_POINTS = 0.01


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    a.add_argument("--season", type=int, default=2026)
    a.add_argument("--week", type=int, default=13, help="week of the roster export")
    a.add_argument("--me", type=int, default=7)
    o = a.parse_args(argv)
    lg = ROOT / "data" / "history" / "league"
    out = ROOT / "outputs" / "playoffs" / str(o.season)
    r = pd.read_csv(out / f"trade_rosters_live_wk{o.week:02d}.csv")

    # NFL team, from each player's latest game in the lab frame (join key must be unique)
    d = pd.read_pickle(ROOT / "data" / "processed" / "lab_frame.pkl")
    last = d[d["season"] == o.season].sort_values("week").groupby("player_id").tail(1)
    keys = join_key(last["player_display_name"])
    if pd.Series(keys).duplicated().any():
        raise SystemExit("duplicate join keys in the lab frame")
    r["nfl_team"] = [dict(zip(keys, last["team"])).get(k) for k in join_key(r["player"])]
    miss = r["nfl_team"].isna()
    share = r.loc[miss, "proj"].clip(lower=0).sum() / r["proj"].clip(lower=0).sum()
    print(f"no NFL team for {miss.sum()} players ({share:.2%} of projected points): "
          + ", ".join(r.loc[miss, "player"]))
    if share > MAX_UNMATCHED_POINTS:
        raise SystemExit("coverage gate: more than 1% of projected points have no NFL team")

    weekly = lg / f"espn_proj_{o.season}_wk14_17.csv"
    if weekly.exists():
        ew = pd.read_csv(weekly)
        ew["key"] = join_key(ew["player"])
        if ew.duplicated(["team", "key"]).any():
            raise SystemExit("duplicate team-player keys in the ESPN file")
        r["key"] = join_key(r["player"])
        r = r.merge(ew[["team", "key"] + [f"espn_w{w}" for w in PLAYOFF_WEEKS]], on=["team", "key"], how="left")
        r = r.rename(columns={f"espn_w{w}": f"proj_espn_w{w}" for w in PLAYOFF_WEEKS}).drop(columns="key")
        nomatch = r[[f"proj_espn_w{w}" for w in PLAYOFF_WEEKS]].isna().all(axis=1)
        share = r.loc[nomatch, "proj"].clip(lower=0).sum() / r["proj"].clip(lower=0).sum()
        print(f"no ESPN projection for {nomatch.sum()} players ({share:.2%} of projected points): "
              + ", ".join(r.loc[nomatch, "player"]))
        if share > MAX_UNMATCHED_POINTS:
            raise SystemExit("coverage gate: more than 1% of projected points have no ESPN projection")
    # ESPN view for my roster (single week; used where a weekly number is missing)
    e_now = pd.read_csv(lg / f"espn_proj_{o.season}_wk{o.week:02d}.csv").set_index("name")["proj"]
    e_prev = pd.read_csv(lg / f"espn_proj_{o.season}_wk{o.week - 1:02d}.csv").set_index("name")["proj"]
    espn = e_now.where(e_now > 0, e_prev.reindex(e_now.index))
    mine = r["team"] == o.me
    r["proj_espn"] = pd.NA
    r.loc[mine, "proj_espn"] = r.loc[mine, "player"].map(espn)
    r["proj_espn"] = pd.to_numeric(r["proj_espn"])

    flags = keeper_flags(json.load(open(ROOT / "outputs" / "draft" / "keepers_v2.json"))["keepers"])
    r["keep"] = mine & r["player"].isin(flags)
    r = add_byes(r, pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False), o.season, PLAYOFF_WEEKS)

    proj = r.set_index("player")["proj"]
    walker = next(p for p in r["player"] if p.startswith("Kenneth Walker"))
    cases = [{}, {walker: proj[walker], "Emmett Johnson": float(espn.get("Emmett Johnson"))},
             {"Brock Purdy": proj["Brock Purdy"]}]
    t = search(r, o.me, list(PLAYOFF_WEEKS), scenarios=cases)
    p = out / f"trade_search_live_wk{o.week:02d}_rt.csv"
    t.to_csv(p, index=False)
    print(f"{len(t)} trades pass in every case and both views; {int(t['gives_keeper'].sum())} give a flagged keeper;"
          f" {int((t['espn_missing'] == 0).sum())} have ESPN numbers for every player moved. Wrote {p.name}")
    with pd.option_context("display.width", 220):
        print(t.head(10).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
