"""Pregame snapshots of RotoWire projections (via Sleeper), to test whether stored history is pregame.

    python -m src.sleeper_snapshot pull --season 2026 --week 13        # saves a timestamped snapshot
    python -m src.sleeper_snapshot compare --season 2026 --week 13     # earliest vs latest snapshot

Rule (registered Nov 28, 2026, before the first comparison): Sleeper's stored projections count as pregame
if fewer than 5% of players whose game had started by the later pull changed by more than 0.5 league points
from the pregame snapshot. Otherwise they count as updated after kickoff, and the S1/S2 RotoWire results are
labeled as possibly using post-kickoff information.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "external" / "sleeper_snapshots"
URL = ("https://api.sleeper.com/projections/nfl/{s}/{w}?season_type=regular&position[]=QB&position[]=RB"
       "&position[]=WR&position[]=TE&order_by=pts_half_ppr")


def pull(season: int, week: int) -> Path:
    from src.sources import league_from_sleeper
    req = urllib.request.Request(URL.format(s=season, w=week), headers={"User-Agent": "Mozilla/5.0 (weekly_waiver snapshot)"})
    with urllib.request.urlopen(req, timeout=60) as r:
        data = json.loads(r.read())
    rows = []
    for x in data:
        st, pl = x.get("stats") or {}, x.get("player") or {}
        if st.get("pts_half_ppr") is None:
            continue
        rows.append(dict(player_id=str(x["player_id"]), name=f"{pl.get('first_name', '')} {pl.get('last_name', '')}".strip(),
                         pos=pl.get("position"), team=x.get("team"), pts=round(league_from_sleeper(st, pl.get("position")), 3),
                         updated_at=x.get("updated_at")))
    SNAP.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = SNAP / f"{season}_wk{week:02d}_{ts}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    return out


def compare(a: pd.DataFrame, b: pd.DataFrame, tol: float = 0.5) -> dict:
    m = a.merge(b, on="player_id", suffixes=("_a", "_b"))
    ch = (m["pts_a"] - m["pts_b"]).abs() > tol
    return dict(players=int(len(m)), changed=int(ch.sum()), changed_share=float(ch.mean()) if len(m) else 0.0)


def compare_week(season: int, week: int) -> dict:
    files = sorted(SNAP.glob(f"{season}_wk{week:02d}_*.csv"))
    if len(files) < 2:
        return {"error": f"need two snapshots, have {len(files)}"}
    a, b = pd.read_csv(files[0], dtype={"player_id": str}), pd.read_csv(files[-1], dtype={"player_id": str})
    g = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    g = g[(g["season"] == season) & (g["week"] == week)].copy()
    g["ko"] = pd.to_datetime(g["gameday"] + " " + g["gametime"]).dt.tz_localize("America/New_York")
    t_a = datetime.strptime(files[0].stem.split("_")[-1], "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
    t_b = datetime.strptime(files[-1].stem.split("_")[-1], "%Y%m%dT%H%MZ").replace(tzinfo=timezone.utc)
    started = g[(g["ko"] > t_a) & (g["ko"] < t_b)]
    teams = set(started["home_team"]) | set(started["away_team"])
    sub = lambda d: d[d["team"].isin(teams)]
    r = compare(sub(a), sub(b))
    r.update(first=files[0].name, last=files[-1].name, games_between=int(len(started)),
             pregame=bool(r["changed_share"] < 0.05) if r["players"] else None)
    return r


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pull", "compare"])
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--week", type=int, required=True)
    o = p.parse_args(argv)
    print(pull(o.season, o.week) if o.cmd == "pull" else json.dumps(compare_week(o.season, o.week), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
