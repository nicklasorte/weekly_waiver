"""News layer, steps 1-3 (docs/news_plan.md): ESPN status snapshots, the pre-lock status sweep, and
role-change alerts, plus the avoidable zero-start measure (docs/rules/zero_starts.md).

Snapshots come from scripts/espn_snapshot.js, run in the built-in browser; this module saves them with a
row-count and id-sum check, and reads the latest one back. The sweep lists every team starter whose game
hasn't locked and who is Out, Doubtful, Questionable, suspended, on IR, or has no game, with the best legal
bench backup and what to do. It proposes only: Nick sets the lineup.

    python -m src.news save --season 2026 --week 13 --rows 190 --sum 705857101 --file snap.csv
    python -m src.news sweep --season 2026 --week 13 --team 7 [--now 2026-12-06T16:30:00Z]
    python -m src.news alerts --season 2026 --week 13 [--now ...]
    python -m src.news zero-starts --season 2026 --weeks 13-17 [--write]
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
SKILL_SLOTS = {0, 2, 4, 6, 23}
# Role-change alerts: a multi-week absence, at the positions with one starter (docs/rules/backup_lookup.md).
ALERT = {"OUT", "INJURY_RESERVE", "SUSPENSION"}
ALERT_POS = ("QB", "RB", "TE")
# Positions where the alert names one backup. Set from the backup-lookup rule's result, never by hand.
NAMED_POS: set[str] = {"QB", "RB", "TE"}  # Pass, Nov 29, 2026: 149 of 202 (0.738)
CHART_COLS = ["pid", "name", "team", "position", "rank", "slot", "dt"]
WEEK_MS = 7 * 24 * 3600 * 1000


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


def chart_as_of(raw: pd.DataFrame, cutoff) -> pd.DataFrame:
    """Each team's last chart snapshot strictly before `cutoff` (same rule as src.features)."""
    e = raw[raw["dt"] < cutoff]
    return e[e["dt"] == e.groupby("team")["dt"].transform("max")].copy()


def _ranked(chart: pd.DataFrame, team, position, exclude) -> pd.DataFrame:
    c = chart[(chart["team"] == team) & (chart["position"] == position) & (chart["pid"] != exclude)]
    c = c.sort_values(["rank", "slot", "pid"])
    return c.drop_duplicates("pid")


def backup_for(chart: pd.DataFrame, team, position, exclude):
    """Best-ranked other player at the team and position; ties: lower slot, then lower id. None if nobody."""
    c = _ranked(chart, team, position, exclude)
    return None if c.empty else c.iloc[0]


def load_chart(season: int, path: Path | None = None) -> pd.DataFrame:
    """The timestamped nflverse chart (2025+) for QB, RB, TE, keyed by ESPN id, dt in epoch ms."""
    from src.features import DC_OFFENSE_POS_GRP
    path = path or ROOT / "data" / "raw" / f"depth_charts_{season}.csv"
    d = pd.read_csv(path, low_memory=False, usecols=["dt", "team", "player_name", "espn_id", "pos_grp",
                                                      "pos_abb", "pos_slot", "pos_rank"])
    d = d[(d["pos_grp"] == DC_OFFENSE_POS_GRP) & d["pos_abb"].isin(ALERT_POS) & d["espn_id"].notna()]
    out = pd.DataFrame({"pid": d["espn_id"].astype("int64"), "name": d["player_name"], "team": d["team"],
                        "position": d["pos_abb"], "rank": d["pos_rank"], "slot": d["pos_slot"],
                        "dt": (pd.to_datetime(d["dt"], utc=True) - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(milliseconds=1)})
    return out[CHART_COLS]


def role_change_alerts(snap, prev, chart_now, chart_before, named_positions=None) -> pd.DataFrame:
    """Rostered QBs, RBs, and TEs who are Out, on IR, or suspended and who started last week (rank 1 in
    `chart_before`), with the backup from `chart_now`, who rosters him ("FA" if nobody), and whether the
    status is new since `prev`. Free-agent backups first, then new alerts, then by name."""
    named = NAMED_POS if named_positions is None else set(named_positions)
    s = snap.copy()
    s["status"] = s["status"].fillna("ACTIVE").astype(str).str.upper()
    owner = dict(zip(s["espn_player_id"], s["team_id"]))
    proj = dict(zip(s["espn_player_id"], pd.to_numeric(s["proj"], errors="coerce")))
    before = {} if prev is None else dict(zip(prev["espn_player_id"], prev["status"].fillna("ACTIVE").astype(str).str.upper()))
    rows = []
    for h in s[s["pos"].isin(ALERT_POS) & s["status"].isin(ALERT)].itertuples():
        b4 = chart_before[(chart_before["pid"] == h.espn_player_id) & (chart_before["position"] == h.pos)]
        if b4.empty or b4["rank"].min() != 1:
            continue
        team = b4.sort_values("rank")["team"].iloc[0]
        ranked = _ranked(chart_now, team, h.pos, h.espn_player_id)
        b = ranked.iloc[0] if len(ranked) else None
        bid = None if b is None else b["pid"]
        rows.append(dict(
            player=h.player, team_id=h.team_id, pos=h.pos, pro_team=h.pro_team, status=h.status,
            new=prev is None or before.get(h.espn_player_id) not in ALERT,
            backup=None if b is None else b["name"],
            backup_team="" if b is None else (str(owner[bid]) if bid in owner else "FA"),
            backup_proj=float("nan") if b is None or bid not in owner else proj[bid],
            alt=ranked.iloc[1]["name"] if len(ranked) > 1 else None,
            named=h.pos in named,
            chart_dt=None if b is None else b["dt"]))
    cols = ["player", "team_id", "pos", "pro_team", "status", "new", "backup", "backup_team", "backup_proj",
            "alt", "named", "chart_dt"]
    a = pd.DataFrame(rows, columns=cols)
    if a.empty:
        return a
    a["_fa"] = a["backup_team"] == "FA"
    return a.sort_values(["_fa", "new", "player"], ascending=[False, False, True]).drop(columns="_fa").reset_index(drop=True)


def format_alerts(a: pd.DataFrame) -> list[str]:
    L = []
    for r in a.itertuples():
        head = f"- {r.pos} {r.player} ({r.pro_team}, {r.status}{', new' if r.new else ''}; fantasy team {r.team_id}): "
        if r.backup is None or pd.isna(r.backup):
            L.append(head + f"no other {r.pos} on the chart.")
            continue
        where = "free agent" if r.backup_team == "FA" else f"on team {r.backup_team}" + (
            f", ESPN {r.backup_proj:.1f}" if pd.notna(r.backup_proj) else "")
        if r.named:
            L.append(head + f"backup {r.backup} ({where}).")
        else:
            L.append(head + f"backup uncertain: {r.backup} ({where}) or {r.alt or 'nobody else listed'}; "
                     f"the chart lookup didn't pass its check at {r.pos} (docs/rules/backup_lookup.md).")
    return L


def _ts_ms(stem: str) -> float:
    return datetime.strptime(stem, FMT).replace(tzinfo=timezone.utc).timestamp() * 1000


def zero_starts(final: pd.DataFrame, snaps) -> pd.DataFrame:
    """Classify every skill start (docs/rules/zero_starts.md). `snaps` is a list of (time in ms, snapshot).
    cls: scored, avoidable, questionable, active, or not_measured; covered: a snapshot before kickoff lists him."""
    snaps = sorted(snaps, key=lambda x: x[0])
    rows = []
    for r in final[final["lineup_slot_id"].isin(SKILL_SLOTS)].itertuples(index=False):
        best, best_ts = None, None
        for ts, d in snaps:
            m = d[d["espn_player_id"] == r.espn_player_id]
            if m.empty:
                continue
            row = m.iloc[0]
            ko = pd.to_numeric(row["kickoff_ms"], errors="coerce")
            if pd.isna(ko) or ts < ko:
                best, best_ts = row, ts
        covered = best is not None
        status = None if best is None else str(best["status"] if pd.notna(best["status"]) else "ACTIVE").upper()
        no_game = covered and pd.isna(pd.to_numeric(best["kickoff_ms"], errors="coerce"))
        if r.pts != 0:
            cls = "scored"
        elif not covered:
            cls = "not_measured"
        elif no_game or status in CANT_PLAY:
            cls = "avoidable"
        elif status == "QUESTIONABLE":
            cls = "questionable"
        else:
            cls = "active"
        rows.append(dict(season=r.season, scoring_period=r.scoring_period, team_id=r.team_id,
                         espn_player_id=r.espn_player_id, lineup_slot_id=r.lineup_slot_id, pts=r.pts,
                         cls=cls, covered=covered, snap_ts=best_ts, snap_status="NO GAME" if no_game else status))
    return pd.DataFrame(rows)


def _week_snaps(season: int, week: int) -> list[tuple[float, pd.DataFrame]]:
    return [(_ts_ms(f.stem), pd.read_csv(f)) for f in sorted((SNAP / "espn" / f"{season}_wk{week:02d}").glob("*.csv"))]


def zero_summary(z: pd.DataFrame) -> pd.DataFrame:
    g = z.groupby("team_id")
    return pd.DataFrame({
        "starts": g.size(), "zeros": g["cls"].apply(lambda c: (c != "scored").sum()),
        "avoidable": g["cls"].apply(lambda c: (c == "avoidable").sum()),
        "questionable": g["cls"].apply(lambda c: (c == "questionable").sum()),
        "not_measured": g["cls"].apply(lambda c: (c == "not_measured").sum()),
        "coverage": g["covered"].mean().round(3)})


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
    al = sub.add_parser("alerts")
    al.add_argument("--season", type=int, required=True)
    al.add_argument("--week", type=int, required=True)
    al.add_argument("--now", help="ISO time; default now")
    zs = sub.add_parser("zero-starts")
    zs.add_argument("--season", type=int, required=True)
    zs.add_argument("--weeks", required=True, help="first-last, e.g. 13-17")
    zs.add_argument("--team", type=int, default=7)
    zs.add_argument("--write", action="store_true", help="append the results to docs/rules/zero_starts.md")
    o = a.parse_args(argv)
    if o.cmd == "save":
        print(save_snapshot(Path(o.file).read_text(), o.season, o.week, o.rows, o.sum))
        return 0
    if o.cmd == "zero-starts":
        return _zero_cli(o)
    if o.cmd == "alerts":
        return _alerts_cli(o)
    snap, ts = latest_snapshot(o.season, o.week)
    now = pd.Timestamp(o.now) if o.now else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    lines = format_sweep(status_sweep(snap, o.team, now.value / 1e6))
    print(f"## Status sweep, Week {o.week} (snapshot {ts}, as of {now.tz_convert('America/New_York'):%a %-I:%M %p} ET)\n")
    print("\n".join(lines) if lines else "- Every starter is active and his game hasn't started. No change.")
    return 0


def _now(s):
    now = pd.Timestamp(s) if s else pd.Timestamp.now(tz="UTC")
    return now.tz_localize("UTC") if now.tzinfo is None else now


def _alerts_cli(o) -> int:
    snaps = _week_snaps(o.season, o.week)
    if not snaps:
        raise SystemExit(f"no ESPN snapshot for {o.season} week {o.week}: run scripts/espn_snapshot.js first")
    prev = snaps[-2][1] if len(snaps) > 1 else (_week_snaps(o.season, o.week - 1) or [(None, None)])[-1][1]
    now = _now(o.now).value // 1_000_000
    raw = load_chart(o.season)
    now_chart, before = chart_as_of(raw, now), chart_as_of(raw, now - WEEK_MS)
    age = (now - now_chart.groupby("team")["dt"].max().min()) / (24 * 3600 * 1000)
    a = role_change_alerts(snaps[-1][1], prev, now_chart, before)
    print(f"## Role-change alerts, Week {o.week} (oldest team chart {age:.1f} days old)\n")
    if age > 3:
        print("- The depth chart file is more than 3 days old for at least one team: run `FORCE=1 make data`.")
    lines = format_alerts(a)
    print("\n".join(lines) if lines else "- No rostered QB, RB, or TE starter is newly out.")
    if (a["backup_team"] == "FA").any() if len(a) else False:
        print("- Free-agent backups go to whoever adds them first once waivers clear. Proposals only.")
    return 0


def _zero_cli(o) -> int:
    lo, hi = (int(x) for x in o.weeks.split("-"))
    r = pd.read_csv(ROOT / "data" / "history" / "league" / "roster_points_espn_proj.csv")
    parts = []
    for w in range(lo, hi + 1):
        f = r[(r["season"] == o.season) & (r["scoring_period"] == w)]
        if len(f):
            parts.append(zero_starts(f, _week_snaps(o.season, w)))
    if not parts:
        raise SystemExit("no final lineups for those weeks yet: refresh roster_points_espn_proj.csv")
    z = pd.concat(parts, ignore_index=True)
    s = zero_summary(z)
    t = s.loc[o.team] if o.team in s.index else None
    others = s.drop(index=o.team, errors="ignore")
    out = [f"### {o.season} Weeks {lo}-{hi} (written by `python -m src.news zero-starts`)", "",
           f"- Team {o.team}: {int(t.starts)} skill starts, {int(t.zeros)} zeros, {int(t.avoidable)} avoidable, "
           f"{int(t.questionable)} questionable, {int(t.not_measured)} not measured; coverage {t.coverage:.3f}."
           if t is not None else f"- Team {o.team}: no starts found.",
           f"- Other 11 teams: {int(others.starts.sum())} skill starts, {int(others.zeros.sum())} zeros, "
           f"{int(others.avoidable.sum())} avoidable, {int(others.not_measured.sum())} not measured.", ""]
    if t is not None:
        verdicts = []
        if t.avoidable >= 1:
            verdicts.append("process failure")
        if t.coverage < 0.90:
            verdicts.append("not measured")
        if not verdicts:
            verdicts.append("holding")
        out.insert(2, f"- Outcome: {', '.join(verdicts)}.")
        for x in z[(z.team_id == o.team) & (z.cls == "avoidable")].itertuples():
            out.insert(3, f"  - Week {x.scoring_period}, player {x.espn_player_id}: {x.snap_status} at snapshot "
                          f"{_when(x.snap_ts)}.")
    text = "\n".join(out)
    print(text)
    if o.write:
        p = ROOT / "docs" / "rules" / "zero_starts.md"
        doc = p.read_text()
        assert "Nothing below this line is typed by hand." in doc
        p.write_text(doc.rstrip("\n") + "\n\n" + text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
