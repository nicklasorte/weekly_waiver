"""News layer, steps 1 and 2 (docs/news_plan.md): ESPN status snapshots and the pre-lock status sweep.

Snapshots come from scripts/espn_snapshot.js, run in the built-in browser; this module saves them with a
row-count and id-sum check, and reads the latest one back. The sweep lists every team starter whose game
hasn't locked and who is Out, Doubtful, Questionable, suspended, on IR, or has no game, with the best legal
bench backup and what to do. It proposes only: Nick sets the lineup.

    python -m src.news save --season 2026 --week 13 --rows 190 --sum 705857101 --file snap.csv
    python -m src.news sweep --season 2026 --week 13 --team 7 [--now 2026-12-06T16:30:00Z]
"""
from __future__ import annotations

import argparse
import io
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SNAP = ROOT / "data" / "external" / "snapshots"
FMT = "%Y%m%dT%H%M%SZ"
COLS = ["team_id", "player", "espn_player_id", "pos", "pro_team", "slot", "status", "proj", "kickoff_ms", "game_id"]
BENCH, IR = 20, 21
SLOT_POS = {0: {"QB"}, 2: {"RB"}, 4: {"WR"}, 6: {"TE"}, 16: {"D/ST"}, 17: {"K"}, 23: {"RB", "WR", "TE"}}
SLOT_NAME = {0: "QB", 2: "RB", 4: "WR", 6: "TE", 16: "D/ST", 17: "K", 23: "FLEX"}
RISK = {"OUT", "DOUBTFUL", "QUESTIONABLE", "SUSPENSION", "INJURY_RESERVE"}
CANT_PLAY = {"OUT", "DOUBTFUL", "SUSPENSION", "INJURY_RESERVE"}


def save_snapshot(csv_text: str, season: int, week: int, rows: int, id_sum: int, ts: str | None = None) -> Path:
    """Write an ESPN snapshot after checking its row count and espn_player_id sum against the browser's."""
    d = pd.read_csv(io.StringIO(csv_text))
    if list(d.columns) != COLS:
        raise ValueError(f"columns {list(d.columns)} != {COLS}")
    if len(d) != rows or int(d["espn_player_id"].sum()) != int(id_sum):
        raise ValueError(f"check failed: {len(d)} rows, id sum {int(d['espn_player_id'].sum())}; "
                         f"the browser reported {rows} rows, sum {id_sum}. Copy the CSV again.")
    ts = ts or datetime.now(timezone.utc).strftime(FMT)
    p = SNAP / "espn" / f"{season}_wk{week:02d}" / f"{ts}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(p, index=False)
    return p


def latest_snapshot(season: int, week: int) -> tuple[pd.DataFrame, str]:
    files = sorted((SNAP / "espn" / f"{season}_wk{week:02d}").glob("*.csv"))
    if not files:
        raise SystemExit(f"no ESPN snapshot for {season} week {week}: run scripts/espn_snapshot.js, then `src.news save`")
    return pd.read_csv(files[-1]), files[-1].stem


def status_sweep(snap: pd.DataFrame, team: int, now_ms: float) -> pd.DataFrame:
    """One row per flagged starter: action is swap (start the backup now), break_even (backup locks first:
    start the starter only if his chance to play is at least backup/starter), wait (backup locks later: decide
    when the starter's status is final), no_backup, or locked (his game has started)."""
    t = snap[snap["team_id"] == team].copy()
    t["status"] = t["status"].fillna("ACTIVE").astype(str).str.upper()
    t["proj"] = pd.to_numeric(t["proj"], errors="coerce").fillna(0.0)
    t["kickoff_ms"] = pd.to_numeric(t["kickoff_ms"], errors="coerce")
    bench = t[(t["slot"] == BENCH) & ~t["status"].isin(CANT_PLAY) & t["kickoff_ms"].notna()]
    out = []
    for _, s in t[~t["slot"].isin([BENCH, IR])].iterrows():
        no_game = pd.isna(s["kickoff_ms"])
        if s["status"] not in RISK and not no_game:
            continue
        row = dict(starter=s["player"], slot=SLOT_NAME.get(int(s["slot"]), str(s["slot"])), status=s["status"] if not no_game else "NO GAME",
                   starter_proj=s["proj"], starter_kickoff_ms=s["kickoff_ms"], backup="", backup_proj=float("nan"),
                   backup_kickoff_ms=float("nan"), break_even=float("nan"))
        if not no_game and s["kickoff_ms"] <= now_ms:
            out.append({**row, "action": "locked"})
            continue
        opts = bench[bench["pos"].isin(SLOT_POS.get(int(s["slot"]), set())) & (bench["kickoff_ms"] > now_ms)]
        if opts.empty:
            out.append({**row, "action": "no_backup"})
            continue
        b = opts.sort_values("proj", ascending=False).iloc[0]
        row.update(backup=b["player"], backup_proj=b["proj"], backup_kickoff_ms=b["kickoff_ms"])
        if no_game or s["status"] in CANT_PLAY:
            action = "swap"
        elif b["kickoff_ms"] < s["kickoff_ms"]:
            action = "break_even"
            row["break_even"] = round(b["proj"] / s["proj"], 2) if s["proj"] else 0.0
        else:
            action = "wait"
        out.append({**row, "action": action})
    cols = ["starter", "slot", "status", "starter_proj", "starter_kickoff_ms", "backup", "backup_proj",
            "backup_kickoff_ms", "break_even", "action"]
    return pd.DataFrame(out, columns=cols)


def _when(ms) -> str:
    if pd.isna(ms):
        return "no game"
    return pd.Timestamp(int(ms), unit="ms", tz="UTC").tz_convert("America/New_York").strftime("%a %-I:%M %p")


def format_sweep(s: pd.DataFrame) -> list[str]:
    L = []
    for r in s.itertuples():
        head = f"- {r.slot} {r.starter} ({r.status}, {r.starter_proj:.1f}, {_when(r.starter_kickoff_ms)}): "
        if r.action == "swap":
            L.append(head + f"start {r.backup} instead ({r.backup_proj:.1f}, {_when(r.backup_kickoff_ms)}).")
        elif r.action == "break_even":
            L.append(head + f"{r.backup} locks first ({_when(r.backup_kickoff_ms)}); start {r.starter} only if his chance "
                     f"to play is at least {r.break_even:.2f} ({r.backup_proj:.1f} / {r.starter_proj:.1f}).")
        elif r.action == "wait":
            L.append(head + f"wait for his final status (inactives post about 90 minutes before kickoff); if he's out, "
                     f"start {r.backup} ({r.backup_proj:.1f}, locks {_when(r.backup_kickoff_ms)}).")
        elif r.action == "no_backup":
            L.append(head + "no healthy bench player at this slot whose game hasn't locked. Consider a free-agent add.")
        else:
            L.append(head + "his game has started; nothing to change.")
    return L


def main(argv=None) -> int:
    a = argparse.ArgumentParser()
    sub = a.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("save")
    s.add_argument("--season", type=int, required=True)
    s.add_argument("--week", type=int, required=True)
    s.add_argument("--rows", type=int, required=True)
    s.add_argument("--sum", type=int, required=True)
    s.add_argument("--file", required=True)
    w = sub.add_parser("sweep")
    w.add_argument("--season", type=int, required=True)
    w.add_argument("--week", type=int, required=True)
    w.add_argument("--team", type=int, default=7)
    w.add_argument("--now", help="ISO time; default now")
    o = a.parse_args(argv)
    if o.cmd == "save":
        print(save_snapshot(Path(o.file).read_text(), o.season, o.week, o.rows, o.sum))
        return 0
    snap, ts = latest_snapshot(o.season, o.week)
    now = pd.Timestamp(o.now) if o.now else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    lines = format_sweep(status_sweep(snap, o.team, now.value / 1e6))
    print(f"## Status sweep, Week {o.week} (snapshot {ts}, as of {now.tz_convert('America/New_York'):%a %-I:%M %p} ET)\n")
    print("\n".join(lines) if lines else "- Every starter is active and his game hasn't started. No change.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
