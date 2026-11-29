"""Grade a team's decisions for a completed week: lineup, claims, and the season to date.

    python -m src.grade --season 2026 --week 11 --team 7          # one week's report
    python -m src.grade --season 2025 --team 7 --write            # every week on file -> outputs/grades/team7_2025.csv

Lineup grade. Three lineups from the same roster (slots QB, 2 RB, 3 WR, TE, FLEX, K, D/ST):
  actual     the starters the manager set (ESPN lineup slots);
  ESPN order each slot filled by ESPN's projection, highest first; a player with no projection ranks below every
             projected player; a projection tie goes to the player who actually started;
  hindsight  each slot filled by the points scored.
Points are attributed by slot (actual slot points minus the ESPN order's), so the slot differences add up to the
week's gap. The actual starters are arranged into slots the way the comparison lineup would arrange them (by
projection against the ESPN order, by points against hindsight), so the FLEX slot holds the lowest-ranked
flex-eligible starter in both lineups. A player with no points recorded (no game, didn't play) counts 0.

Claim grade. For each executed add that week (transactions.csv), the added player's points over that week and the
next `horizon` - 1 weeks (only completed weeks with league data on file), against the player dropped in the same
transaction, and against the best free agent at the position over the same weeks. Free agents are rebuilt for QB,
RB, WR and TE only: players not on any league roster in the add week (rosters_weekly.csv), with points from the
nflverse panel (league scoring). There's no free-agent data for K and D/ST; the grade says so. The best free agent
is picked in hindsight, so it's an upper bound, not a missed decision.

A week where more than half the starters have an ESPN projection of 0 (2023 Week 1 in the league file) isn't
compared with the ESPN order: there the order is only a tie-break.

Weeks: a week is graded only if it's no later than `src.availability.last_completed_week` (REVIEW.md rule 2).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LEAGUE = ROOT / "data" / "history" / "league"
OUT = ROOT / "outputs" / "grades"

POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
SLOT_OF = {0: "QB", 2: "RB", 4: "WR", 6: "TE", 23: "FLEX", 17: "K", 16: "DST"}
BENCH_SLOTS = (20, 21)
NEED = (("QB", 1), ("RB", 2), ("WR", 3), ("TE", 1), ("K", 1), ("DST", 1))
FLEX_POS = ("RB", "WR", "TE")
SLOTS = ("QB", "RB", "WR", "TE", "FLEX", "K", "DST")
SKILL = ("QB", "RB", "WR", "TE")
HORIZON = 4
LAST_FANTASY_WEEK = 17
EPS = 0.005
# ESPN names that differ from nflverse display names (found by the unmatched-name count in LeagueData.load).
ALIASES = {"kenneth gainwell": "kenny gainwell", "chigoziem okonkwo": "chig okonkwo", "joshua palmer": "josh palmer",
           "hollywood brown": "marquise brown"}


@dataclass
class LeagueData:
    roster_points: pd.DataFrame  # every rostered player, every week: proj, lineup slot, pts
    transactions: pd.DataFrame
    rosters_weekly: pd.DataFrame
    panel: pd.DataFrame  # nflverse skill-player weeks: player_id, position, season, week, pts
    idmap: pd.DataFrame  # espn_player_id -> player_id (nflverse), name, position
    info: dict = field(default_factory=dict)

    @classmethod
    def load(cls, root: Path = ROOT) -> "LeagueData":
        from src.playoffs import name_key
        lg = root / "data" / "history" / "league"
        rp = pd.read_csv(lg / "roster_points_espn_proj.csv")
        if rp.duplicated(["season", "scoring_period", "team_id", "espn_player_id"]).any():
            raise ValueError("roster_points_espn_proj.csv has duplicate player-weeks")
        tx = pd.read_csv(lg / "transactions.csv")
        rw = pd.read_csv(lg / "rosters_weekly.csv")
        panel = pd.read_csv(root / "data" / "processed" / "panel.csv", low_memory=False,
                            usecols=["player_id", "player_display_name", "position", "season", "week", "pts"])
        names = pd.concat([rp[["season", "espn_player_id", "pos_id", "name"]],
                           pd.read_csv(lg / "roster_points.csv")[["season", "espn_player_id", "pos_id", "name"]]])
        names = names.sort_values("season").drop_duplicates("espn_player_id", keep="last")
        names["position"] = names["pos_id"].map(POS)
        names["key"] = name_key(names["name"]).replace(ALIASES).to_numpy()
        pn = panel.sort_values("season").drop_duplicates("player_id", keep="last")[["player_id", "player_display_name", "position"]]
        pn["key"] = name_key(pn["player_display_name"]).to_numpy()
        dup = pn.duplicated(["key", "position"], keep=False)
        m = names.merge(pn[~dup][["key", "position", "player_id"]], on=["key", "position"], how="left")
        e1 = ROOT / "outputs" / "experiments" / "round3" / "e1_rows.csv.gz"
        if e1.exists():
            e = pd.read_csv(e1, usecols=["espn_player_id", "player_id"]).drop_duplicates("espn_player_id")
            m = m.merge(e.rename(columns={"player_id": "pid_e1"}), on="espn_player_id", how="left")
            m["player_id"] = m["pid_e1"].combine_first(m["player_id"])
        skill = m[m["position"].isin(SKILL)]
        info = dict(skill_ids=int(len(skill)), skill_ids_unmatched=int(skill["player_id"].isna().sum()),
                    unmatched_names=sorted(skill.loc[skill["player_id"].isna(), "name"]))
        return cls(rp, tx, rw, panel, m[["espn_player_id", "player_id", "name", "position"]], info)


def completed_through(panel: pd.DataFrame, games: pd.DataFrame, season: int) -> int:
    """Last completed week (REVIEW.md rule 2: the one definition), capped at the last fantasy week."""
    from src.availability import last_completed_week
    return min(last_completed_week(panel, games, season), LAST_FANTASY_WEEK)


# --------------------------------------------------------------------------
# lineup
# --------------------------------------------------------------------------

def _fill(g: pd.DataFrame, value: pd.Series) -> dict[str, list]:
    """Slot -> row labels, filling each position's slots by `value` (high first), then FLEX from what's left.
    Ties go to the player who started, then by name."""
    order = g.assign(_v=value, _s=(~g["lineup_slot_id"].isin(BENCH_SLOTS)).astype(int))
    order = order.sort_values(["_v", "_s", "name"], ascending=[False, False, True], kind="stable")
    used: list = []
    out: dict[str, list] = {}
    for pos, n in NEED:
        pick = list(order[(order["pos"] == pos) & ~order.index.isin(used)].index[:n])
        out[pos] = pick
        used += pick
    out["FLEX"] = list(order[order["pos"].isin(FLEX_POS) & ~order.index.isin(used)].index[:1])
    return out


def lineup_grade(g: pd.DataFrame) -> dict:
    """Grade one team-week (rows of roster_points_espn_proj.csv for one team, season, week)."""
    g = g.copy()
    g["pos"] = g["pos_id"].map(POS)
    pts = g["pts"].fillna(0.0)
    espn = _fill(g, g["proj"].fillna(-np.inf))
    best = _fill(g, pts)
    started = g[~g["lineup_slot_id"].isin(BENCH_SLOTS) & g["lineup_slot_id"].isin(list(SLOT_OF))]
    # The actual starters, arranged the way each comparison lineup would arrange them, so that an RB sitting in the
    # FLEX slot instead of an RB slot isn't counted as an RB loss and a FLEX gain.
    actual = _fill(started, g["proj"].fillna(-np.inf)[started.index])
    actual_b = _fill(started, pts[started.index])
    tot = lambda d: float(sum(pts[i] for v in d.values() for i in v))
    slots, costs = {}, []
    for s in SLOTS:
        a, e, b, ab = (float(pts[d[s]].sum()) for d in (actual, espn, best, actual_b))
        slots[s] = dict(actual=a, espn=e, best=b, vs_espn=a - e, vs_best=ab - b)
        if a - e < -EPS:
            sa, se = set(actual[s]), set(espn[s])
            names = [g.at[i, "name"] for i in actual[s] if i not in se] or [g.at[i, "name"] for i in actual[s]]
            chosen = [g.at[i, "name"] for i in espn[s] if i not in sa] or [g.at[i, "name"] for i in espn[s]]
            costs.append(dict(slot=s, started=names, espn=chosen, delta=a - e))
    costs.sort(key=lambda c: c["delta"])
    miss = g[g["proj"].isna()]
    act_ids = {i for v in actual.values() for i in v}
    espn_ids = {i for v in espn.values() for i in v}
    A, E, B = tot(actual), tot(espn), tot(best)
    # ESPN's file has 0 for most starters in some weeks (2023 Week 1); there the ESPN order is only a tie-break.
    zero = int((started["proj"].fillna(0) == 0).sum())
    return dict(actual=A, espn=E, best=B, actual_minus_espn=A - E, best_minus_actual=B - A,
                deviated=act_ids != espn_ids, n_missing_proj=int(len(miss)), missing_proj=list(miss["name"]),
                n_starters_proj0=zero, espn_valid=zero * 2 <= len(started), slots=slots, costs=costs)


# --------------------------------------------------------------------------
# claims
# --------------------------------------------------------------------------

def _player_week_pts(data: LeagueData, season: int, espn_id: int, weeks: list[int]) -> float:
    """Points over `weeks`: from the league file when he's on any roster that week, else the nflverse panel
    (no row = didn't play = 0) for a mapped skill player, else unknown (NaN)."""
    rp = data.roster_points
    lg = rp[(rp["season"] == season) & (rp["espn_player_id"] == espn_id) & rp["scoring_period"].isin(weeks)]
    lg = lg.drop_duplicates("scoring_period").set_index("scoring_period")["pts"]
    pid = data.idmap.set_index("espn_player_id")["player_id"].get(espn_id, np.nan)
    pos = data.idmap.set_index("espn_player_id")["position"].get(espn_id, None)
    p = data.panel
    total = 0.0
    for w in weeks:
        if w in lg.index:
            total += 0.0 if pd.isna(lg[w]) else float(lg[w])
        elif isinstance(pid, str) and pos in SKILL:
            x = p[(p["player_id"] == pid) & (p["season"] == season) & (p["week"] == w)]["pts"]
            total += float(x.sum())
        else:
            return np.nan
    return total


def _name_pos(data: LeagueData, season: int, espn_id: int) -> tuple[str, str | None]:
    rp = data.roster_points
    r = rp[rp["espn_player_id"] == espn_id]
    if len(r):
        return str(r.iloc[-1]["name"]), POS.get(int(r.iloc[-1]["pos_id"]))
    m = data.idmap[data.idmap["espn_player_id"] == espn_id]
    if len(m):
        return str(m.iloc[0]["name"]), m.iloc[0]["position"]
    return str(espn_id), None


def _best_fa(data: LeagueData, season: int, week: int, pos: str, weeks: list[int], exclude: set) -> tuple[str | None, float]:
    rw = data.rosters_weekly
    held = set(rw[(rw["season"] == season) & (rw["scoring_period"] == week)]["espn_player_id"])
    held_pid = set(data.idmap[data.idmap["espn_player_id"].isin(held)]["player_id"].dropna()) | exclude
    p = data.panel
    pool = p[(p["season"] == season) & (p["position"] == pos) & p["week"].isin(weeks) & ~p["player_id"].isin(held_pid)]
    if pool.empty:
        return None, 0.0
    s = pool.groupby("player_id")["pts"].sum().sort_values(ascending=False)
    pid = s.index[0]
    nm = data.idmap[data.idmap["player_id"] == pid]["name"]
    if len(nm):
        name = str(nm.iloc[0])
    elif "player_display_name" in pool:
        name = str(pool[pool["player_id"] == pid]["player_display_name"].iloc[0])
    else:
        name = str(pid)
    return name, float(s.iloc[0])


CLAIM_COLS = ["season", "week", "team", "tx_id", "tx_type", "added", "position", "dropped", "first_week", "last_week",
              "n_weeks", "partial", "add_pts", "add_started_pts", "drop_pts", "add_minus_drop", "best_fa", "best_fa_pts",
              "add_minus_best_fa", "note"]


def claim_grades(data: LeagueData, season: int, week: int, team: int, last_complete: int, horizon: int = HORIZON) -> pd.DataFrame:
    tx = data.transactions
    t = tx[(tx["season"] == season) & (tx["scoring_period"] == week) & (tx["team_id"] == team) & (tx["status"] == "EXECUTED")]
    rp = data.roster_points
    on_file = rp[rp["season"] == season]["scoring_period"]
    last = min(week + horizon - 1, last_complete, int(on_file.max()) if len(on_file) else 0, LAST_FANTASY_WEEK)
    weeks = list(range(week, last + 1))
    rows = []
    for tx_id, g in t.groupby("tx_id", sort=False):
        adds = list(g[g["item_type"] == "ADD"]["espn_player_id"])
        drops = list(g[g["item_type"] == "DROP"]["espn_player_id"])
        for k, a in enumerate(adds):
            d = drops[k] if k < len(drops) else None
            an, pos = _name_pos(data, season, a)
            notes = []
            add_pts = _player_week_pts(data, season, a, weeks) if weeks else np.nan
            mine = rp[(rp["season"] == season) & (rp["team_id"] == team) & (rp["espn_player_id"] == a)
                      & rp["scoring_period"].isin(weeks) & ~rp["lineup_slot_id"].isin(BENCH_SLOTS)]
            started = float(mine["pts"].fillna(0).sum())
            if d is not None:
                dn, _ = _name_pos(data, season, d)
                drop_pts = _player_week_pts(data, season, d, weeks) if weeks else np.nan
                if weeks and np.isnan(drop_pts):
                    notes.append("dropped player's points not on file")
            else:
                dn, drop_pts = "", 0.0
                notes.append("no drop (open roster spot)")
            if pos in SKILL and weeks:
                ex = set(data.idmap[data.idmap["espn_player_id"] == a]["player_id"].dropna())
                fa, fa_pts = _best_fa(data, season, week, pos, weeks, ex)
            else:
                fa, fa_pts = None, np.nan
                if pos is None:
                    notes.append("added player isn't in the league files (no name, position or points)")
                elif pos not in SKILL:
                    notes.append(f"no free-agent data for {pos}")
            if weeks and np.isnan(add_pts) and pos is not None:
                notes.append("added player's points not on file for every week (off all rosters)")
            if not weeks:
                notes.append("no completed week yet")
            elif len(weeks) < horizon:
                notes.append(f"{len(weeks)} of {horizon} weeks complete")
            rows.append(dict(season=season, week=week, team=team, tx_id=tx_id, tx_type=g["tx_type"].iloc[0], added=an,
                             position=pos, dropped=dn, first_week=week, last_week=last if weeks else np.nan,
                             n_weeks=len(weeks), partial=len(weeks) < horizon, add_pts=add_pts, add_started_pts=started,
                             drop_pts=drop_pts, add_minus_drop=add_pts - drop_pts, best_fa=fa, best_fa_pts=fa_pts,
                             add_minus_best_fa=add_pts - fa_pts, note="; ".join(notes)))
    return pd.DataFrame(rows, columns=CLAIM_COLS)


# --------------------------------------------------------------------------
# week and season
# --------------------------------------------------------------------------

def grade_week(data: LeagueData, season: int, week: int, team: int, last_complete: int, horizon: int = HORIZON) -> dict:
    rp = data.roster_points
    g = rp[(rp["season"] == season) & (rp["scoring_period"] == week) & (rp["team_id"] == team)]
    if g.empty:
        return dict(season=season, week=week, team=team, status="no_data", lineup=None, claims=pd.DataFrame(columns=CLAIM_COLS))
    claims = claim_grades(data, season, week, team, last_complete, horizon)
    if week > last_complete:
        return dict(season=season, week=week, team=team, status="in_progress", lineup=None, claims=claims)
    return dict(season=season, week=week, team=team, status="graded", lineup=lineup_grade(g), claims=claims)


def week_row(w: dict) -> dict:
    r = dict(season=w["season"], week=w["week"], team=w["team"], status=w["status"])
    L = w["lineup"]
    if L is not None:
        rd = lambda v: round(v, 2) + 0.0  # no -0.0
        r.update(actual=rd(L["actual"]), espn=rd(L["espn"]), best=rd(L["best"]),
                 actual_minus_espn=rd(L["actual_minus_espn"]), best_minus_actual=rd(L["best_minus_actual"]),
                 deviated=L["deviated"], espn_valid=L["espn_valid"], n_starters_proj0=L["n_starters_proj0"],
                 n_missing_proj=L["n_missing_proj"], missing_proj="; ".join(L["missing_proj"]))
        for s in SLOTS:
            r[f"vs_espn_{s}"] = rd(L["slots"][s]["vs_espn"])
        for s in SLOTS:
            r[f"vs_best_{s}"] = rd(L["slots"][s]["vs_best"])
        r["costs"] = "; ".join(f"{c['slot']} {c['delta']:+.1f} (started {', '.join(c['started'])}; ESPN {', '.join(c['espn'])})"
                               for c in L["costs"])
    c = w["claims"]
    r["n_adds"] = int(len(c))
    for col in ("add_pts", "drop_pts", "add_minus_drop", "best_fa_pts", "add_minus_best_fa"):
        r[col] = round(float(c[col].sum(min_count=1)), 2) if len(c) else 0.0
    r["claims"] = "; ".join(f"+{x.added} / -{x.dropped or 'none'}" for x in c.itertuples())
    return r


def season_summary(w: pd.DataFrame) -> dict:
    g = w[w["status"] == "graded"]
    valid = g["espn_valid"].fillna(True).astype(bool) if "espn_valid" in g else pd.Series(True, index=g.index)
    e = g[valid]
    dev = e[e["deviated"].astype(bool)]
    d = e["actual"] - e["espn"]
    return dict(weeks_graded=int(len(g)), weeks_espn=int(len(e)), actual_minus_espn_total=float(d.sum()),
                actual_minus_espn_per_week=float(d.mean()) if len(e) else np.nan,
                best_minus_actual_per_week=float((g["best"] - g["actual"]).mean()) if len(g) else np.nan,
                weeks_deviated=int(len(dev)),
                deviated_actual_minus_espn_per_week=float((dev["actual"] - dev["espn"]).mean()) if len(dev) else np.nan,
                adds=int(w["n_adds"].sum()), add_minus_drop_total=float(w["add_minus_drop"].sum(min_count=1)))


def grade_season(data: LeagueData, season: int, team: int, last_complete: int, through: int | None = None,
                 horizon: int = HORIZON) -> tuple[pd.DataFrame, pd.DataFrame]:
    rp = data.roster_points
    weeks = sorted(rp[rp["season"] == season]["scoring_period"].unique())
    if through is not None:
        weeks = [x for x in weeks if x <= through]
    graded = [grade_week(data, season, int(x), team, last_complete, horizon) for x in weeks]
    rows = pd.DataFrame([week_row(x) for x in graded])
    claims = pd.concat([x["claims"] for x in graded if len(x["claims"])], ignore_index=True) if any(
        len(x["claims"]) for x in graded) else pd.DataFrame(columns=CLAIM_COLS)
    return rows, claims


def regular_season_last_week(season: int, root: Path = ROOT) -> int:
    m = pd.read_csv(root / "data" / "history" / "league" / "matchups.csv")
    m = m[(m["season"] == season) & (m["playoff_tier"] == "NONE")]
    return int(m["matchup_period"].max())


# --------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------

def report(w: dict, summary: dict) -> str:
    L = [f"## Decision grade: team {w['team']}, {w['season']} Week {w['week']}", ""]
    if w["status"] == "no_data":
        L += [f"No league data on file for Week {w['week']}. Pull the week's roster points first.", ""]
    elif w["status"] == "in_progress":
        L += [f"Week {w['week']} isn't complete (a game has no final score), so the lineup isn't graded.", ""]
    else:
        g = w["lineup"]
        L += ["**Lineup.**"]
        if not g["espn_valid"]:
            L += [f"- ESPN's file has no real projections this week ({g['n_starters_proj0']} starters at 0), so the "
                  "ESPN comparison is left out of the season numbers."]
        L += [
              f"- Actual starters {g['actual']:.1f}; ESPN-ordered lineup {g['espn']:.1f} ({g['actual_minus_espn']:+.1f}); "
              f"hindsight best {g['best']:.1f} ({g['best_minus_actual']:.1f} left on the bench).",
              "- " + ("The lineup differed from the ESPN order." if g["deviated"] else "The lineup matched the ESPN order.")]
        for c in g["costs"]:
            L += [f"- {c['slot']}: {c['delta']:+.1f} against ESPN's order (started {', '.join(c['started'])}; "
                  f"ESPN's order had {', '.join(c['espn'])})."]
        gains = [s for s, v in g["slots"].items() if v["vs_espn"] > EPS]
        if gains:
            L += ["- Beat ESPN's order at: " + ", ".join(f"{s} {g['slots'][s]['vs_espn']:+.1f}" for s in gains) + "."]
        if g["n_missing_proj"]:
            L += [f"- No ESPN projection for {g['n_missing_proj']}: {', '.join(g['missing_proj'])} (ranked last in the ESPN order)."]
        L += [""]
    c = w["claims"]
    L += ["**Claims.**"]
    if not len(c):
        L += ["- No adds this week."]
    for x in c.itertuples():
        f = lambda v: "n/a" if pd.isna(v) else f"{v:.1f}"
        wk = f"Weeks {x.first_week}-{int(x.last_week)}" if x.n_weeks else "no completed week"
        line = (f"- +{x.added} ({x.position}) / -{x.dropped or 'none'}, {wk}: added {f(x.add_pts)} "
                f"({f(x.add_started_pts)} started), dropped {f(x.drop_pts)}, net {f(x.add_minus_drop)}")
        if x.best_fa:
            line += f"; best free agent in hindsight {x.best_fa} {f(x.best_fa_pts)} ({f(x.add_minus_best_fa)})"
        L += [line + (f". {x.note}." if x.note else ".")]
    s = summary
    L += ["", "**Season to date.**",
          f"- {s['weeks_graded']} weeks graded ({s['weeks_espn']} with ESPN projections): {s['actual_minus_espn_total']:+.1f} against ESPN's order "
          f"({s['actual_minus_espn_per_week']:+.2f} a week); {s['best_minus_actual_per_week']:.1f} a week below hindsight.",
          f"- Lineup differed from ESPN's order in {s['weeks_deviated']} weeks"
          + (f" ({s['deviated_actual_minus_espn_per_week']:+.2f} a week in those weeks)." if s["weeks_deviated"] else "."),
          f"- {s['adds']} adds; added minus dropped {s['add_minus_drop_total']:+.1f} points over each add's window.", ""]
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int, required=True)
    ap.add_argument("--week", type=int, help="week to grade (omit with --write to grade every week on file)")
    ap.add_argument("--team", type=int, default=7)
    ap.add_argument("--horizon", type=int, default=HORIZON, help="weeks of points counted for each add")
    ap.add_argument("--write", action="store_true", help="write outputs/grades/team<t>_<season>.csv (and _claims.csv)")
    a = ap.parse_args(argv)
    data = LeagueData.load()
    games = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    last = completed_through(data.panel, games, a.season)
    rows, claims = grade_season(data, a.season, a.team, last, through=a.week, horizon=a.horizon)
    rows.insert(4, "phase", np.where(rows["week"] <= regular_season_last_week(a.season), "regular", "playoff"))
    if a.write:
        OUT.mkdir(parents=True, exist_ok=True)
        rows.to_csv(OUT / f"team{a.team}_{a.season}.csv", index=False)
        claims.to_csv(OUT / f"team{a.team}_{a.season}_claims.csv", index=False)
        print(f"wrote {OUT / f'team{a.team}_{a.season}.csv'} ({len(rows)} weeks, {len(claims)} adds)")
    if a.week is not None:
        w = grade_week(data, a.season, a.week, a.team, last, a.horizon)
        print(report(w, season_summary(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
