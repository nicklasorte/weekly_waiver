"""Improvement #5: record what was known when a weekly run happened, so later backtests can use
features as of that moment instead of closing lines and final injury reports.

    python -m src.snapshot take --season 2026 --week 14 [--espn data/history/league/espn_proj_2026_wk14.csv]

Saves, under data/external/snapshots/<kind>/<season>_wk<NN>/<UTC timestamp>.csv:
  lines     that week's spread and total for every game (nflverse schedule as fetched)
  injuries  that week's injury report rows so far
  espn      ESPN projections file, if given
  rotowire  RotoWire (Sleeper) projections in league scoring
  trending  Sleeper's most-added and most-dropped players over the last 48 hours (source #2)
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "external" / "snapshots"
FMT = "%Y%m%dT%H%M%SZ"  # seconds, so two snapshots in one minute don't overwrite (RT-12)
OLD_FMT = "%Y%m%dT%H%MZ"


def _save(kind: str, season: int, week: int, df: pd.DataFrame, ts: str) -> Path:
    p = SNAP / kind / f"{season}_wk{week:02d}" / f"{ts}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False)
    return p


TRENDING = "https://api.sleeper.app/v1/players/nfl/trending/{kind}?lookback_hours=48&limit=200"


def trending_rows(j: list, kind: str) -> pd.DataFrame:
    """Sleeper trending adds or drops (source #2): rank by count across all Sleeper leagues."""
    r = pd.DataFrame([{"sleeper_id": str(x["player_id"]), "count": int(x["count"])} for x in j])
    if r.empty:
        return pd.DataFrame(columns=["kind", "rank", "sleeper_id", "count"])
    r = r.sort_values("count", ascending=False).reset_index(drop=True)
    r.insert(0, "rank", range(1, len(r) + 1))
    r.insert(0, "kind", kind)
    return r


def take(season: int, week: int, espn: str | None = None) -> list[Path]:
    ts = datetime.now(timezone.utc).strftime(FMT)
    out = []
    g = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    g = g[(g["season"] == season) & (g["week"] == week)]
    out.append(_save("lines", season, week, g[["game_id", "gameday", "gametime", "home_team", "away_team", "spread_line", "total_line"]], ts))
    inj = pd.read_csv(ROOT / "data" / "history" / "nfl" / "injuries_2013_2026.csv", low_memory=False)
    out.append(_save("injuries", season, week, inj[(inj["season"] == season) & (inj["week"] == week)], ts))
    if espn:
        out.append(_save("espn", season, week, pd.read_csv(espn), ts))
    try:  # source #2: what the crowd is adding and dropping (Sleeper, no key)
        import json as _json
        import urllib.request as _u
        rows = []
        for kind in ("add", "drop"):
            req = _u.Request(TRENDING.format(kind=kind), headers={"User-Agent": "Mozilla/5.0 (weekly_waiver snapshot)"})
            with _u.urlopen(req, timeout=60) as resp:
                rows.append(trending_rows(_json.loads(resp.read()), kind))
        out.append(_save("trending", season, week, pd.concat(rows, ignore_index=True), ts))
    except Exception as e:
        print(f"trending snapshot skipped: {e}")
    try:
        from src.sleeper_snapshot import pull
        out.append(pull(season, week))
    except Exception as e:  # network refusal shouldn't stop the other snapshots
        print(f"rotowire snapshot skipped: {e}")
    return out


def as_of(kind: str, season: int, week: int, when: str):
    """Latest snapshot of `kind` taken before `when` (ISO time; no zone means UTC), or None.
    RotoWire snapshots are read from src.sleeper_snapshot's folder (RT-12)."""
    t = datetime.fromisoformat(when.replace("Z", "+00:00"))
    if t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    if kind == "rotowire":
        from src import sleeper_snapshot
        pre = f"{season}_wk{week:02d}_"
        files = [(f, f.stem[len(pre):]) for f in sleeper_snapshot.SNAP.glob(pre + "*.csv")]
    else:
        files = [(f, f.stem) for f in (SNAP / kind / f"{season}_wk{week:02d}").glob("*.csv")]

    def stamp(s):
        for fmt in (FMT, OLD_FMT):
            try:
                return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
            except ValueError:
                pass
        return None
    ok = sorted((stamp(s), f) for f, s in files if stamp(s) is not None and stamp(s) < t)
    return pd.read_csv(ok[-1][1]) if ok else None


def main(argv=None) -> int:
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["take"])
    p.add_argument("--season", type=int, required=True)
    p.add_argument("--week", type=int, required=True)
    p.add_argument("--espn")
    o = p.parse_args(argv)
    for f in take(o.season, o.week, o.espn):
        print(f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
