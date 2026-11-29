"""Weekly edge checklist: the six places this league's evidence says an edge comes from,
filled in with this week's facts. The playoff prompt puts it at the top of every report.

    python -m src.edge --season 2026 --week 11 --target-week 12
    python -m src.edge --season 2026 --week 13 --target-week 14 --opponent 10   # add the bracket opponent's holes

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


SLOT_ORDER = (("QB", ("QB",)), ("RB1", ("RB",)), ("RB2", ("RB",)), ("WR1", ("WR",)), ("WR2", ("WR",)),
              ("WR3", ("WR",)), ("TE", ("TE",)), ("FLEX", ("RB", "WR", "TE")))
BAR_SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}  # starters a team, for the last-starter bar
FLEX_POS = ("RB", "WR", "TE")


def best_lineup(t: pd.DataFrame, name: str = "name", pos: str = "position", proj: str = "proj") -> pd.DataFrame:
    """Best legal lineup by projection (QB, 2 RB, 3 WR, TE, FLEX from RB/WR/TE). Ties go to the earlier name; a blank
    projection counts as 0, and no one projected 0 or less starts (so a slot can be missing). Returns the starters'
    rows with a `slot` column, in slot order."""
    d = t.assign(_p=pd.to_numeric(t[proj], errors="coerce").fillna(0.0))
    d = d[d["_p"] > 0].sort_values(["_p", name], ascending=[False, True])
    used, out = set(), []
    for slot, ok in SLOT_ORDER:
        c = d[d[pos].isin(ok) & ~d.index.isin(used)]
        if len(c):
            used.add(c.index[0])
            out.append(c.iloc[[0]].assign(slot=slot))
    cols = list(t.columns) + ["slot"]
    return pd.concat(out)[cols] if out else pd.DataFrame(columns=cols)


def lock_advice(t: pd.DataFrame) -> list[str]:
    """Early-lock advice for every lineup slot. ESPN locks each player at his own kickoff. For each starter in the best
    legal lineup, the backup is the best bench player who fits the slot (any RB, WR, or TE for FLEX). If the backup's
    game kicks off first, the starter's status may not be known in time: start the starter only if his chance to play
    is at least backup / starter projection. If they play in the same game (same NFL team, or opponents), no early
    switch is possible. Red team RT-32; docs/rules/edge_tools.md.
    `t` columns: name, position, proj, gameday, gametime; optional team, game (from kickoff_table), status (ESPN)."""
    d = t.assign(proj=pd.to_numeric(t["proj"], errors="coerce").fillna(0.0))
    st = best_lineup(d)
    bench = d[~d["name"].isin(st["name"]) & (d["proj"] > 0)].sort_values(["proj", "name"], ascending=[False, True])
    ok = dict(SLOT_ORDER)
    L = []
    for s in st.itertuples():
        c = bench[bench["position"].isin(ok[s.slot])]
        if not len(c) or s.proj <= 0:
            continue
        b = c.iloc[0]
        flag = getattr(s, "status", None)
        flag = f" (ESPN status {flag})" if isinstance(flag, str) and flag not in ("", "ACTIVE") else ""
        same = ("team" in d and pd.notna(s.team) and s.team == b["team"]) or (
            "game" in d and pd.notna(s.game) and s.game == b["game"])
        if same:
            where = s.game if "game" in d and pd.notna(getattr(s, "game", None)) else s.team
            L.append(f"- {s.slot} {s.name}{flag}: no early switch possible. His backup {b['name']} plays in the same game "
                     f"({where}), so both lock at the same kickoff; settle it from the inactives list.")
        elif (b["gameday"], b["gametime"]) < (s.gameday, s.gametime):
            be = b["proj"] / s.proj
            L.append(f"- {s.slot} {s.name}{flag}: {b['name']} locks before {s.name} ({b['gameday']} {b['gametime']} against "
                     f"{s.gameday} {s.gametime}). If {s.name} is uncertain when {b['name']}'s game starts, start {s.name} only "
                     f"if his chance to play is at least {be:.2f} ({b['proj']:.1f} / {s.proj:.1f}).")
    return L


def lock_lines_for(locks: pd.DataFrame, positions: pd.DataFrame, espn: pd.DataFrame, team_id: int, week: int) -> list[str]:
    """Join kickoff_table output (name, team, gameday, gametime, game), positions (name, position), and the ESPN weekly
    projections file (team, player, espn_status, espn_w<week>) for one fantasy team by name key, then run lock_advice.
    If more than 1% of the players don't match, name them and give no advice."""
    from src.playoffs import name_key
    e = espn[espn["team"] == team_id]
    e = pd.DataFrame({"_k": name_key(e["player"]).values, "proj": e[f"espn_w{week}"].values,
                      "status": e["espn_status"].values if "espn_status" in e else None})
    t = locks.merge(positions[["name", "position"]], on="name")
    t = t.assign(_k=name_key(t["name"]).values)
    miss = t[~t["_k"].isin(set(e["_k"]))]
    if len(t) and len(miss) / len(t) > 0.01:
        return [f"- Lock advice skipped: {len(miss)} of {len(t)} players have no ESPN Week {week} projection "
                f"({', '.join(miss['name'])}). Fix the names, then rerun."]
    return lock_advice(t.merge(e, on="_k").drop(columns="_k"))


def _proj(d: pd.DataFrame, week: int) -> pd.Series:
    return pd.to_numeric(d[f"espn_w{week}"], errors="coerce").fillna(0.0)


def replacement_bars(espn_weekly: pd.DataFrame, week: int, teams: int = 12) -> dict:
    """Last-starter bar by slot type for one week, from every rostered player in the file (blank = 0): QB 12th-best QB,
    RB 24th, WR 36th, TE 12th (teams x starters); FLEX the 12th-best RB, WR, or TE left after those. A position with
    fewer players than the rank gets a bar of 0."""
    d = espn_weekly.assign(_p=_proj(espn_weekly, week)).sort_values("_p", ascending=False)
    bars, left = {}, []
    for p, k in BAR_SLOTS.items():
        v = d.loc[d["pos"] == p, "_p"].tolist()
        n = teams * k
        bars[p] = v[n - 1] if len(v) >= n else 0.0
        if p in FLEX_POS:
            left += v[n:]
    left.sort(reverse=True)
    bars["FLEX"] = left[teams - 1] if len(left) >= teams else 0.0
    return bars


def _bar_key(slot: str) -> str:
    return "FLEX" if slot == "FLEX" else slot.rstrip("123")


def opponent_holes(espn_weekly: pd.DataFrame, opp_team_id: int, weeks, free_agents: pd.DataFrame | None = None,
                   teams: int = 12) -> pd.DataFrame:
    """Weak spots in a bracket opponent's best lineup for the matchup weeks (docs/rules/edge_tools.md). One row per
    hole (week, slot, player, proj, bar, status = "empty" or "below bar"); a slot at or above the bar isn't listed.
    With a free-agent file (player, pos, espn_w<week> for each week), adds the best and next-best free agent for the
    hole's position by summed projection over `weeks`, the lead, and the verdict under the 3-point block rule:
    "block candidate" (lead >= 3), "no block", or "no comparison" (fewer than two free agents)."""
    o = espn_weekly[espn_weekly["team"] == opp_team_id]
    rows = []
    for w in weeks:
        bars = replacement_bars(espn_weekly, w, teams)
        st = best_lineup(o.assign(proj=_proj(o, w)), name="player", pos="pos").set_index("slot") if len(o) else None
        for slot, _ in SLOT_ORDER:
            bar = bars[_bar_key(slot)]
            if st is None or slot not in st.index:
                rows.append(dict(week=w, slot=slot, player=None, proj=0.0, bar=bar, status="empty"))
            elif st.loc[slot, "proj"] < bar:
                rows.append(dict(week=w, slot=slot, player=st.loc[slot, "player"], proj=float(st.loc[slot, "proj"]),
                                 bar=bar, status="below bar"))
    h = pd.DataFrame(rows, columns=["week", "slot", "player", "proj", "bar", "status"])
    h["player"] = h["player"].astype(object).where(h["player"].notna(), None)
    fa_cols = ["fa_best", "fa_best_2wk", "fa_next", "fa_next_2wk", "fa_lead", "fa_verdict"]
    for c in fa_cols:
        h[c] = None if c in ("fa_best", "fa_next", "fa_verdict") else float("nan")
    if free_agents is None or not len(h):
        return h
    f = free_agents.assign(_s=sum(_proj(free_agents, w) for w in weeks)).sort_values(["_s", "player"], ascending=[False, True])
    ok = dict(SLOT_ORDER)
    for i, r in h.iterrows():
        c = f[f["pos"].isin(ok[r["slot"]])]
        if len(c):
            h.at[i, "fa_best"], h.at[i, "fa_best_2wk"] = c.iloc[0]["player"], float(c.iloc[0]["_s"])
        if len(c) >= 2:
            lead = float(c.iloc[0]["_s"] - c.iloc[1]["_s"])
            h.at[i, "fa_next"], h.at[i, "fa_next_2wk"], h.at[i, "fa_lead"] = c.iloc[1]["player"], float(c.iloc[1]["_s"]), lead
            h.at[i, "fa_verdict"] = "block candidate" if lead >= 3 - 1e-9 else "no block"
        else:
            h.at[i, "fa_verdict"] = "no comparison"
    return h


def opponent_lines(h: pd.DataFrame, opp_team_id: int, weeks) -> list[str]:
    """Checklist item 4 lines from opponent_holes output."""
    wk = "–".join(str(w) for w in (min(weeks), max(weeks)))
    head = f"- Bracket opponent, team {opp_team_id}, Weeks {wk} (ESPN weekly projections; skill slots only, check D/ST and K by hand)"
    if len(h) == len(weeks) * len(SLOT_ORDER) and h["player"].isna().all():
        return [head + f": no players for team {opp_team_id} in the projections file."]
    if not len(h):
        return [head + ": no empty or below-bar slots."]
    L = [head + ". Holes against the last-starter bar (12th-best QB and TE, 24th RB, 36th WR, 12th FLEX league-wide):"]
    for r in h.itertuples():
        who = "empty" if r.status == "empty" else f"{r.player} {r.proj:.1f}"
        L.append(f"  - Week {r.week} {r.slot}: {who} (bar {r.bar:.1f})")
    if h["fa_verdict"].isna().all():
        L.append("  - Free-agent weekly projections aren't on file, so the block check (best free agent leads the next "
                 "by 3 or more over the two weeks) can't run.")
    else:
        for r in h.drop_duplicates("slot").itertuples():
            if r.fa_verdict == "no comparison":
                L.append(f"  - {r.slot}: best free agent {r.fa_best or 'none'}; no next-best to compare, so no block call.")
            else:
                L.append(f"  - {r.slot}: best free agent {r.fa_best} {r.fa_best_2wk:.1f} over the two weeks, next {r.fa_next} "
                         f"{r.fa_next_2wk:.1f} (lead {r.fa_lead:.1f}): {r.fa_verdict}.")
    return L


def kickoff_table(games: pd.DataFrame, season: int, week: int, roster: pd.DataFrame) -> pd.DataFrame:
    """When each rostered player's game locks in `week` (columns name, team), earliest first. Red team RT-23."""
    g = games[(games["season"] == season) & (games["week"] == week) & (games["game_type"] == "REG")]
    g = g.assign(game=g["away_team"] + "@" + g["home_team"])
    side = pd.concat([g.rename(columns={"home_team": "team"}), g.rename(columns={"away_team": "team"})])
    side = side[["team", "gameday", "weekday", "gametime", "game"]]
    t = roster.merge(side, on="team", how="inner")
    return t.sort_values(["gameday", "gametime"]).reset_index(drop=True)


def _f(v) -> str:
    return f"{v:.1f}"


def checklist(ranges: pd.DataFrame | None, streamers: pd.DataFrame | None, insurance: pd.DataFrame | None,
              my_dst: str | None, my_k: str | None, week: int, today: date | None = None,
              trade_deadline: date = TRADE_DEADLINE, clinched: bool = False,
              locks: pd.DataFrame | None = None, streamers_next: pd.DataFrame | None = None,
              lock_lines: list[str] | None = None, opponent_lines: list[str] | None = None) -> str:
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
          "using a dead-weight drop (a bench player you'd never start) and no waiver priority (red team RT-36)."]
    L += (opponent_lines or []) + [""]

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
    ap.add_argument("--opponent", type=int, help="bracket opponent's ESPN team id: list his lineup holes in item 4")
    ap.add_argument("--opponent-fa", help="free-agent file with player, pos, espn_w<week> columns for the block check")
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
    espn = pd.read_csv(weekly) if weekly.exists() else None
    if locks is not None and espn is not None and 14 <= tw <= 17:
        lock_lines = lock_lines_for(locks, ranges, espn, 7, tw)
    opp_lines = []
    if a.opponent is not None:
        weeks = (tw, tw + 1) if tw % 2 == 0 else (tw - 1, tw)  # matchups are Weeks 14-15 and 16-17
        fa = read(Path(a.opponent_fa)) if a.opponent_fa else None
        if fa is not None and not all(f"espn_w{w}" in fa for w in weeks):
            fa = None  # no weekly projections in it: the block check can't run
        if espn is None or not all(f"espn_w{w}" in espn for w in weeks):
            opp_lines = [f"- Bracket opponent, team {a.opponent}: no ESPN weekly projections on file for Weeks {weeks[0]}–{weeks[1]}."]
        else:
            opp_lines = opponent_lines(opponent_holes(espn, a.opponent, weeks, fa), a.opponent, weeks)
    wins, rem = standings(a.season)
    streamers_next = read(d / f"streamers_wk{tw + 1:02d}.csv") if tw in (14, 16) else None
    md = checklist(ranges, streamers, insurance, my_dst, my_k, tw, clinched=seed_clinched(wins, rem, 7), locks=locks,
                   streamers_next=streamers_next, lock_lines=lock_lines, opponent_lines=opp_lines)
    missing = [n for n, x in (("roster ranges", ranges), ("streamers", streamers)) if x is None]
    if missing:
        md += f"\n_Missing inputs: {', '.join(missing)}. Run those tools first for a full checklist._\n"
    (d / f"edge_wk{tw:02d}.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
