"""Weekly edge checklist: the six places this league's evidence says an edge comes from,
filled in with this week's facts. The playoff prompt puts it at the top of every report.

    python -m src.edge --season 2026 --week 11 --target-week 12

Reads the outputs the other tools write (run them first):
    outputs/playoffs/<season>/roster_ranges_wk<week>.csv   python -m src.points_lab ranges
    outputs/playoffs/<season>/streamers_wk<target>.csv     python -m src.streamers rank
    outputs/playoffs/<season>/wk<week>_insurance.csv        make playoffs (optional)
Writes outputs/playoffs/<season>/edge_wk<target>.md.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRADE_DEADLINE = date(2027, 1, 6)  # league deadline (corrected Nov 25, 2026)
P_FLAG = 0.85


def seed_clinched(wins: dict, remaining: dict, me: int) -> bool:
    """True if no other team can reach my win total, even by winning every remaining game (ties count as
    not clinched). Red team RT-21."""
    mine = wins.get(me, 0)
    return all(w + remaining.get(t, 0) < mine for t, w in wins.items() if t != me)


def standings(season: int) -> tuple[dict, dict]:
    """(wins, remaining regular-season games) by team, from the league files."""
    lg = ROOT / "data" / "history" / "league"
    t = pd.read_csv(lg / "teams.csv")
    t = t[t["season"] == season]
    m = pd.read_csv(lg / "matchups.csv")
    m = m[(m["season"] == season) & (m["playoff_tier"] == "NONE") & (m["winner"] == "UNDECIDED")]
    rem = pd.concat([m["home_team_id"], m["away_team_id"]]).value_counts().to_dict()
    return dict(zip(t["team_id"], t["wins"])), {int(k): int(v) for k, v in rem.items()}


def lock_advice(t: pd.DataFrame) -> list[str]:
    """For QBs (one lineup slot): if the backup's game locks before the starter's, the starter's status
    may not be known in time. Start the starter only if his chance to play is at least backup / starter
    projection; below that, the backup's sure points are worth more. Red team RT-32.
    `t` columns: name, position, proj, gameday, gametime."""
    q = t[t["position"] == "QB"].sort_values("proj", ascending=False)
    if len(q) < 2:
        return []
    s, b = q.iloc[0], q.iloc[1]
    if (b["gameday"], b["gametime"]) >= (s["gameday"], s["gametime"]):
        return []
    be = b["proj"] / s["proj"] if s["proj"] else 1.0
    return [f"- {b['name']} locks before {s['name']} ({b['gameday']} {b['gametime']} against {s['gameday']} "
            f"{s['gametime']}). If {s['name']} is uncertain when {b['name']}'s game starts, start {s['name']} only if "
            f"his chance to play is at least {be:.2f} ({b['proj']:.1f} / {s['proj']:.1f})."]


def kickoff_table(games: pd.DataFrame, season: int, week: int, roster: pd.DataFrame) -> pd.DataFrame:
    """When each rostered player's game locks in `week` (columns name, team), earliest first. Red team RT-23."""
    g = games[(games["season"] == season) & (games["week"] == week) & (games["game_type"] == "REG")]
    side = pd.concat([g.rename(columns={"home_team": "team"}), g.rename(columns={"away_team": "team"})])
    side = side[["team", "gameday", "weekday", "gametime"]]
    t = roster.merge(side, on="team", how="inner")
    return t.sort_values(["gameday", "gametime"]).reset_index(drop=True)


def _f(v) -> str:
    return f"{v:.1f}"


def checklist(ranges: pd.DataFrame | None, streamers: pd.DataFrame | None, insurance: pd.DataFrame | None,
              my_dst: str | None, my_k: str | None, week: int, today: date | None = None,
              trade_deadline: date = TRADE_DEADLINE, clinched: bool = False,
              locks: pd.DataFrame | None = None, streamers_next: pd.DataFrame | None = None,
              lock_lines: list[str] | None = None) -> str:
    today = today or date.today()
    L = [f"## Edge checklist, Week {week}", ""]
    if clinched:
        L += [f"**Seed clinched.** No team can catch your record, so Week {week} doesn't change the bracket. "
              "Don't spend waiver priority this week (a won claim sends you to the back of the order); "
              "plan claims for Week 14.", ""]

    # 1. Lineup discipline
    L += ["**1. Lineup discipline.** Managers' actual lineups here scored about 0.55 points a week less than "
          "ESPN-ordered lineups (636 team-weeks); the best possible lineup averages about 10 more. Set the ESPN-ordered lineup after "
          "Saturday-night news, and start no one likely to score 0."]
    if ranges is not None and "p_play" in ranges:
        plays = ranges["team_plays"].astype(bool) if "team_plays" in ranges else pd.Series(True, index=ranges.index)
        if (~plays).any():
            L += ["- On bye (not an injury risk): " + ", ".join(ranges.loc[~plays, "name"]) + "."]
        risky = ranges[plays & ranges["p_play"].notna() & (ranges["p_play"] < P_FLAG)].sort_values("p_play")
        if len(risky):
            L += ["- Might sit: " + "; ".join(
                f"{r.name} ({r.p_play:.2f} to play" + (", didn't practice" if "Did Not" in str(r.practice_status) else "") + ")"
                for r in risky.itertuples())]
        else:
            L += [f"- Everyone on the roster is {P_FLAG:.2f} or better to play."]
    if locks is not None and len(locks):
        early = locks[locks["weekday"] != "Sunday"]
        L += ["- Lineup locks before Sunday (each player locks at his own kickoff): " + (
            "; ".join(f"{r.name} ({r.team}) {r.weekday} {r.gameday} {r.gametime}" for r in early.itertuples())
            if len(early) else "none") + ". Decide any start that depends on a later player's status before the "
            "earlier game kicks off."]
    L += lock_lines or []
    L += [""]

    # 2. Stream D/ST
    L += ["**2. Stream D/ST by matchup.** A defense's own season average predicts nothing; the opponent's "
          "projected points do (docs/streamers.md)."]
    if streamers is not None:
        d = streamers[streamers["pos"] == "DST"].sort_values("projection", ascending=False)
        mine = d[d["name"] == my_dst]
        avail = d[d.get("available", pd.Series(False, index=d.index)).fillna(False).astype(bool)]
        if "gameday" in d:
            avail = avail[pd.to_datetime(avail["gameday"]).dt.date >= today]
        locked = len(mine) and "gameday" in d and pd.to_datetime(mine.iloc[0]["gameday"]).date() < today
        if locked:
            L += [f"- {my_dst} already played this week (locked). Plan next week's D/ST instead."]
        elif len(mine) and len(avail):
            m, b = mine.iloc[0], avail.iloc[0]
            gap = b["projection"] - m["projection"]
            L += [f"- Mine: {my_dst} {_f(m['projection'])} vs {m['opp']}. Best available: {b['name']} "
                  f"{_f(b['projection'])} vs {b['opp']} ({gap:+.1f}). Method: {b['method']}."]
            # Single week: the registered 3-point rule (waiver claims). Two-week matchup: the RT-07 rule, which
            # passed in 3 of 3 seasons (docs/streamers.md): switch on a summed two-week Vegas gap of 2 or more
            # when the better unit is a free agent. The pre-lines method is too compressed to act on.
            if b["method"] != "vegas":
                L += ["- Lines aren't posted yet, so this gap isn't reliable. Recheck when they post."]
            elif clinched:
                L += ["- Seed clinched: don't claim for this week."]
            else:
                L += ["- Worth a move: a waiver claim meets the 3-point rule." if gap >= 3 else
                      "- Single-week gap under 3 points: not worth a waiver claim."]
                if streamers_next is not None:
                    n = streamers_next[streamers_next["pos"] == "DST"].set_index("name")
                    if my_dst in n.index and b["name"] in n.index and (n.loc[[my_dst, b["name"]], "method"] == "vegas").all():
                        two = (b["projection"] + n.loc[b["name"], "projection"]) - (m["projection"] + n.loc[my_dst, "projection"])
                        L += [f"- Two-week gap {two:+.1f} (Weeks {week}-{week + 1}). " + (
                            f"Meets the two-week rule: switch if {b['name']} is a free agent (no waiver priority spent)."
                            if two >= 2 else "Under 2 points: hold.")]
        k = streamers[streamers["pos"] == "K"].sort_values("projection", ascending=False)
        km = k[k["name"] == my_k]
        ka = k[k.get("available", pd.Series(False, index=k.index)).fillna(False).astype(bool)]
        if len(km) and len(ka):
            L += [f"- Kicker: {my_k} {_f(km.iloc[0]['projection'])}, best available {ka.iloc[0]['name']} "
                  f"{_f(ka.iloc[0]['projection'])}. Kicker signal is weak: never spend waiver priority on one."]
    L += [""]

    # 3. Act before Friday
    L += ["**3. Act before Friday.** Wednesday practice reports show who's at risk two days before game "
          "statuses post. A backup RB's gain when the starter sits is a judgment call: the vacated-carries model didn't beat the base model on the same rows (improvement #3)."]
    if ranges is not None and "practice_status" in ranges:
        dnp = ranges[ranges["practice_status"].astype(str).str.contains("Did Not", na=False)]
        if len(dnp):
            L += ["- Didn't practice: " + ", ".join(dnp["name"]) + ". Line up a fallback now."]
    if insurance is not None and len(insurance) and "risk_weighted_loss" in insurance:
        top = insurance.sort_values("risk_weighted_loss", ascending=False).iloc[0]
        L += [f"- Biggest insurance risk: {top['starter']} (risk-weighted loss {top['risk_weighted_loss']:.1f})."]
    L += [""]

    # 4. Deny your opponent
    L += ["**4. Deny your opponent (contested; judgment, not a tested rule).** In 3 of 9 winners-bracket matchups "
          "(2023–2025), the winner's free-agent pickups outscored his bench by more than the final margin (X4). That's an "
          "upper bound: K and D/ST pickups alone did it in 2, skill pickups alone in none, and if the blocked team had "
          "started a replacement K or D/ST, 1 of 9 flips. If you have a spare bench spot, take the best D/ST your "
          "opponent needs. Don't spend waiver priority on it, or on any kicker.",
          "- Once the bracket is set, check whether your opponent has a bye or a weak D/ST, and name the best free agent for it. "
          "Block only if that free agent leads the next-best option at the opponent's hole by 3 points or more, "
          "using a dead-weight drop (a bench player you'd never start) and no waiver priority (red team RT-36).", ""]

    # 5. Play the favorite
    L += ["**5. Play the favorite's game.** You're the stronger team, so take fewer surprises: same-team QB "
          "and receiver errors correlate about 0.24, which widens your range."]
    if ranges is not None:
        qbs = ranges[ranges["position"] == "QB"]
        pc = ranges[ranges["position"].isin(["WR", "TE"])]
        stacks = sorted(set(qbs["team"].dropna()) & set(pc["team"].dropna()))
        if stacks:
            L += ["- Same-team QB and pass catcher on the roster: " + ", ".join(stacks) +
                  ". Fine if both are your best options; don't add a stack you don't need."]
        else:
            L += ["- No same-team QB and pass-catcher stacks on the roster."]
    L += [""]

    # 6. Trade window
    days = (trade_deadline - today).days
    L += [f"**6. Trade window.** {days} days until the {trade_deadline:%b %-d} deadline. Eliminated teams have "
          "nothing to play for: offer surplus (spare RBs, extra TEs) for Weeks 14–17 scoring." if days >= 0
          else "**6. Trade window.** Closed."]
    L += ["", "_Generated by `python -m src.edge`. Where not to spend effort: skill-player pickups for your own lineup "
          "(no gain found), kickers, defense-versus-position, late-week waiver chasing._"]
    return "\n".join(L) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, required=True, help="last completed week")
    ap.add_argument("--target-week", type=int, help="week being planned (default week + 1)")
    ap.add_argument("--roster", default=str(ROOT / "data" / "roster.yaml"))
    a = ap.parse_args(argv)
    tw = a.target_week or a.week + 1
    d = ROOT / "outputs" / "playoffs" / str(a.season)
    read = lambda p: pd.read_csv(p) if p.exists() else None
    ranges = read(d / f"roster_ranges_wk{a.week:02d}.csv")
    streamers = read(d / f"streamers_wk{tw:02d}.csv")
    insurance = read(d / f"wk{a.week:02d}_insurance.csv")
    import yaml
    roster = yaml.safe_load(Path(a.roster).read_text()).get("players", []) if Path(a.roster).exists() else []
    my_dst = next((p["name"] for p in roster if str(p.get("position", "")).upper() in ("DST", "D/ST", "D-ST")), None)
    my_k = next((p["name"] for p in roster if str(p.get("position", "")).upper() == "K"), None)
    games = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    locks = None
    if ranges is not None and "team" in ranges:
        g = games[(games["season"] == a.season) & (games["week"] == tw) & (games["game_type"] == "REG")]
        ranges["team_plays"] = ranges["team"].isin(set(g["home_team"]) | set(g["away_team"]))
        locks = kickoff_table(games, a.season, tw, ranges[["name", "team"]])
    lock_lines = []
    weekly = ROOT / "data" / "history" / "league" / f"espn_proj_{a.season}_wk14_17.csv"
    if locks is not None and weekly.exists() and 14 <= tw <= 17:
        e = pd.read_csv(weekly)
        e = e[e["team"] == 7][["player", f"espn_w{tw}"]].rename(columns={"player": "name", f"espn_w{tw}": "proj"})
        t = locks.merge(ranges[["name", "position"]], on="name").merge(e, on="name")
        lock_lines = lock_advice(t)
    wins, rem = standings(a.season)
    streamers_next = read(d / f"streamers_wk{tw + 1:02d}.csv") if tw in (14, 16) else None
    md = checklist(ranges, streamers, insurance, my_dst, my_k, tw, clinched=seed_clinched(wins, rem, 7), locks=locks,
                   streamers_next=streamers_next, lock_lines=lock_lines)
    missing = [n for n, x in (("roster ranges", ranges), ("streamers", streamers)) if x is None]
    if missing:
        md += f"\n_Missing inputs: {', '.join(missing)}. Run those tools first for a full checklist._\n"
    (d / f"edge_wk{tw:02d}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
