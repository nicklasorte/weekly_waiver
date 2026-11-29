"""Backtest for docs/rules/backup_lookup.md. Uses src.news.backup_for, the function the live alerts use.

    python scripts/news_backup_backtest.py [--write]

Writes outputs/news/backup_lookup_cases.csv and, with --write, the rule's Results section.
"""
import argparse
import math
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import DC_OFFENSE_POS_GRP, _dc_week_cutoffs, normalize_teams  # noqa: E402
from src.news import backup_for, chart_as_of  # noqa: E402
from src.playoffs import name_key  # noqa: E402

RAW = ROOT / "data" / "raw"
POS = ["QB", "RB", "TE"]
SEASONS = (2023, 2024, 2025)
BAR, LOW_BAR, MIN_N = 0.70, 0.60, 50


def weekly_charts(y: int, games: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Chart in force for each week, in src.news chart columns, keyed by gsis id."""
    dc = pd.read_csv(RAW / f"depth_charts_{y}.csv", low_memory=False)
    if "dt" in dc:
        d = dc[(dc.pos_grp == DC_OFFENSE_POS_GRP) & dc.pos_abb.isin(POS) & dc.gsis_id.notna()]
        raw = pd.DataFrame({"pid": d.gsis_id, "name": d.player_name, "team": normalize_teams(d.team).values,
                            "position": d.pos_abb, "rank": d.pos_rank, "slot": d.pos_slot,
                            "dt": pd.to_datetime(d.dt, utc=True)})
        return {int(w): chart_as_of(raw, c) for w, c in _dc_week_cutoffs(y, games).items()}
    d = dc[(dc.game_type == "REG") & (dc.formation == "Offense") & dc.position.isin(POS) & dc.gsis_id.notna()].copy()
    d["rank"] = pd.to_numeric(d.depth_team, errors="coerce")
    d = d[d["rank"].notna()]
    ch = pd.DataFrame({"pid": d.gsis_id, "name": d.full_name, "team": normalize_teams(d.club_code).values,
                       "position": d.position, "rank": d["rank"], "slot": 1, "dt": d.week.astype(int)})
    return {int(w): g for w, g in ch.groupby("dt")}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def run() -> pd.DataFrame:
    games = pd.read_csv(RAW / "games.csv", low_memory=False)
    inj = pd.read_csv(ROOT / "data" / "history" / "nfl" / "injuries_2013_2026.csv")
    rows = []
    for y in SEASONS:
        charts = weekly_charts(y, games)
        sc = pd.read_csv(RAW / f"snap_counts_{y}.csv")
        sc = sc[(sc.game_type == "REG") & sc.position.isin(POS)].copy()
        sc["team"] = normalize_teams(sc.team)
        sc["k"] = name_key(sc.player).values
        i = inj[(inj.season == y) & (inj.game_type == "REG") & (inj.report_status == "Out") & inj.position.isin(POS)].copy()
        i["team"] = normalize_teams(i.team)
        for c in i.itertuples():
            if not 2 <= c.week <= 17 or (c.week - 1) not in charts or c.week not in charts:
                continue
            prev = charts[c.week - 1]
            p = prev[(prev.pid == c.gsis_id) & (prev.team == c.team) & (prev.position == c.position)]
            if p.empty or p["rank"].min() != 1:
                continue
            ik = name_key([c.full_name]).iloc[0]
            s = sc[(sc.team == c.team) & (sc.week == c.week) & (sc.position == c.position) & (sc.k != ik)]
            b = backup_for(charts[c.week], c.team, c.position, exclude=c.gsis_id)
            lead = None if s.empty else s.sort_values("offense_snaps").k.iloc[-1]
            pick = None if b is None else name_key([b["name"]]).iloc[0]
            rows.append(dict(season=y, week=c.week, team=c.team, position=c.position, injured=c.full_name,
                             lookup=None if b is None else b["name"], snap_leader=lead,
                             joined=lead is not None, match=lead is not None and pick == lead))
    d = pd.DataFrame(rows)
    key = ["season", "week", "team", "position", "injured"]
    assert not d.duplicated(key).any(), "duplicate case keys"
    drop = (~d.joined).mean()
    if drop > 0.01:
        raise SystemExit(f"stop: {drop:.1%} of cases have no snap-count join (limit 1%)")
    return d[d.joined]


def report(d: pd.DataFrame) -> list[str]:
    k, n = int(d.match.sum()), len(d)
    lo, hi = wilson(k, n)
    L = [f"### Run (written by `scripts/news_backup_backtest.py`)", "",
         f"- Pooled: {k} of {n} matched ({k / n:.3f}), 95% interval {lo:.3f} to {hi:.3f}."]
    named = []
    for pos, g in d.groupby("position"):
        kk, nn = int(g.match.sum()), len(g)
        l2, _ = wilson(kk, nn)
        ok = nn >= MIN_N and kk / nn >= BAR and l2 >= LOW_BAR
        named += [pos] if ok else []
        L.append(f"- {pos}: {kk} of {nn} ({kk / nn:.3f}), lower bound {l2:.3f}; "
                 f"{'meets' if ok else 'misses'} the position bar.")
    for y, g in d.groupby("season"):
        L.append(f"- {y}: {int(g.match.sum())} of {len(g)} ({g.match.mean():.3f}).")
    if k / n >= BAR and lo >= LOW_BAR:
        out, named = "Pass", POS
    elif named:
        out = "Position pass"
    else:
        out = "Fail"
    L += ["", f"**Outcome: {out}.** Named positions: {', '.join(named) if named else 'none'} "
              f"(`NAMED_POS` in `src/news.py`)."]
    return L, out, named


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--write", action="store_true")
    o = a.parse_args()
    d = run()
    out_dir = ROOT / "outputs" / "news"
    out_dir.mkdir(parents=True, exist_ok=True)
    d.to_csv(out_dir / "backup_lookup_cases.csv", index=False)
    lines, outcome, named = report(d)
    print("\n".join(lines))
    if o.write:
        p = ROOT / "docs" / "rules" / "backup_lookup.md"
        doc = p.read_text()
        assert "Nothing below this line is typed by hand." in doc
        p.write_text(doc.rstrip("\n") + "\n\n" + "\n".join(lines) + "\n")
