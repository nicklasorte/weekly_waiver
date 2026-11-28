"""Improvement #10: weekly snapshots of NFL player-prop lines, to test them as a projection source after 2027.

Needs a free The Odds API key (https://the-odds-api.com) in the ODDS_API_KEY environment variable. The key is
never written to the repo. Without it, this does nothing.

    ODDS_API_KEY=... python -m src.props_snapshot --season 2026 --week 14
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "external" / "snapshots" / "props"
BASE = "https://api.the-odds-api.com/v4/sports/americanfootball_nfl"
MARKETS = "player_pass_yds,player_pass_tds,player_rush_yds,player_reception_yds,player_receptions,player_anytime_td"


def flatten(ev: dict) -> list[dict]:
    rows = []
    for b in ev.get("bookmakers", []):
        for m in b.get("markets", []):
            for o in m.get("outcomes", []):
                rows.append(dict(event=ev["id"], kickoff=ev.get("commence_time"), home=ev.get("home_team"), away=ev.get("away_team"),
                                 book=b.get("key"), market=m.get("key"), side=o.get("name"), player=o.get("description"),
                                 line=o.get("point"), price=o.get("price")))
    return rows


def _get(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "weekly_waiver"}), timeout=60) as r:
        return json.loads(r.read())


def snapshot(season: int, week: int) -> Path | None:
    key = os.environ.get("ODDS_API_KEY")
    if not key:
        print("ODDS_API_KEY not set: skipping the props snapshot")
        return None
    events = _get(f"{BASE}/events?{urllib.parse.urlencode({'apiKey': key})}")
    rows = []
    for ev in events:
        q = urllib.parse.urlencode({"apiKey": key, "regions": "us", "markets": MARKETS, "oddsFormat": "american"})
        rows += flatten(_get(f"{BASE}/events/{ev['id']}/odds?{q}"))
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%MZ")
    p = SNAP / f"{season}_wk{week:02d}" / f"{ts}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(p, index=False)
    return p


def main(argv=None) -> int:
    import argparse
    a = argparse.ArgumentParser()
    a.add_argument("--season", type=int, required=True)
    a.add_argument("--week", type=int, required=True)
    o = a.parse_args(argv)
    print(snapshot(o.season, o.week))
    return 0


if __name__ == "__main__":
    sys.exit(main())
