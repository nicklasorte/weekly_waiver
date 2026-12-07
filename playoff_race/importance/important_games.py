"""Rank the 2026 NCFOM regular-season games by how much they moved the playoff race.

Method (after FiveThirtyEight's "10 games that shaped the NFL playoff picture"):
  impact(g)   = sum over all 12 teams of |P_after - P_before| for making the playoffs,
                where P_before is the simulated odds at the start of g's week and
                P_after is the same simulation with g's actual score fixed in.
                Other games that week stay simulated, so the change is g's alone.
  leverage(g) = sum over teams of |P(if home wins) - P(if away wins)|, from the same
                simulation (inpredictable / Brian Burke's playoff leverage). This is
                what was at stake at kickoff, whichever way it went.
  flip(g)     = hindsight check: flip g's winner (points unchanged), replay the final
                standings, and see whether the four playoff teams change.

Team strength: each team's points per game through the prior week, shrunk toward the
2023-2025 league mean with a weight of K games. Weekly noise: pooled within-team SD
from 2023-2025. Seeding: wins, then total points for (league setting
TOTAL_POINTS_SCORED). Top 4 make it.

Week 13 is not final until Monday night (DAL at SEA). Week 13 scores use ESPN's live
points plus the pregame projection of each starter still to play (latest snapshot in
../live13/snapshots). Unpaid Interns vs Grim Keeper can still go either way, so it is
reported under both results and kept out of the ranking.

Usage: python important_games.py [--n 60000] [--seed 13]
Writes: matchups_2026.csv, game_importance_2026.csv, team_odds_by_week_2026.csv,
        playoff_field_scenarios_2026.csv
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
K = 6          # shrinkage weight, games (same as ../sim.py)
SEATS = 4
LAST_WEEK = 13
PENDING = (10, 5)   # Unpaid Interns vs Grim Keeper, decided Monday night


def load_teams_and_games():
    raw = json.load(open(os.path.join(HERE, "espn_schedule_2026_pull.json")))
    names = {t[0]: t[1] for t in raw["teams"]}
    snaps = sorted(glob.glob(os.path.join(ROOT, "live13", "snapshots", "*.json")))
    snap = json.load(open(snaps[-1]))
    # Week 13 points still to come: starters whose NFL game hadn't started.
    remaining = {}
    for r in snap["rows"]:
        if r["slot"] not in ("BE", "IR") and r["game_state"] == "SCHEDULED":
            remaining[r["team_id"]] = remaining.get(r["team_id"], 0.0) + r["projected"]
    games = []
    for wk, mid, h, hp, hl, a, ap, al, win in raw["rows"]:
        if wk < LAST_WEEK:
            status = "final"
            hs, as_ = hp, ap
            hr = ar = 0.0
        else:
            status = "pending" if {h, a} == set(PENDING) else "provisional"
            hr, ar = remaining.get(h, 0.0), remaining.get(a, 0.0)
            hs, as_ = hl + hr, al + ar
        games.append(dict(week=wk, matchup_id=mid, home_id=h, home=names[h], away_id=a,
                          away=names[a], home_pts=round(hs, 2), away_pts=round(as_, 2),
                          home_live=hl, away_live=al, home_left=round(hr, 2),
                          away_left=round(ar, 2), status=status))
    return names, games, raw["pulled"], snap["pulled"]


def history_params():
    d = json.load(open(os.path.join(ROOT, "sched.json")))
    reg = {"2023": 14, "2024": 14, "2025": 14}
    by_team = {}
    for s, n in reg.items():
        for w, h, hp, a, ap, _ in d[s]:
            if w <= n:
                by_team.setdefault((s, h), []).append(hp)
                by_team.setdefault((s, a), []).append(ap)
    allsc = [x for v in by_team.values() for x in v]
    sd = float(np.sqrt(np.mean([np.var(v, ddof=1) for v in by_team.values()])))
    return float(np.mean(allsc)), sd


def seed_top(wins, pf):
    """wins, pf: (..., 12) arrays for team ids 1..12. Returns bool mask of top-4."""
    key = wins * 1e5 + pf
    rank = (-key).argsort(-1).argsort(-1)
    return rank < SEATS


def standings(games, upto, override=None):
    W = np.zeros(13)
    PF = np.zeros(13)
    for g in games:
        if g["week"] > upto:
            continue
        hp, ap = g["home_pts"], g["away_pts"]
        if override and g["matchup_id"] in override:
            hp, ap = override[g["matchup_id"]]
        W[g["home_id"]] += hp > ap
        W[g["away_id"]] += ap > hp
        PF[g["home_id"]] += hp
        PF[g["away_id"]] += ap
    return W, PF


def run(n, seed):
    names, games, pulled, snap_pulled = load_teams_and_games()
    lg_mean, sd = history_params()
    rng = np.random.default_rng(seed)
    imp_rows, odds_rows = [], []
    pending_branch = {}
    for w in range(1, LAST_WEEK + 1):
        W0, PF0 = standings(games, w - 1)
        N0 = np.zeros(13)
        for g in games:
            if g["week"] < w:
                N0[g["home_id"]] += 1
                N0[g["away_id"]] += 1
        mu = (PF0 + K * lg_mean) / (N0 + K)
        fut = [g for g in games if g["week"] >= w]
        Ws = np.tile(W0, (n, 1))
        P = np.tile(PF0, (n, 1))
        sims = {}
        for g in fut:
            sh = rng.normal(mu[g["home_id"]], sd, n)
            sa = rng.normal(mu[g["away_id"]], sd, n)
            sims[g["matchup_id"]] = (sh, sa)
            Ws[:, g["home_id"]] += sh > sa
            Ws[:, g["away_id"]] += sa > sh
            P[:, g["home_id"]] += sh
            P[:, g["away_id"]] += sa
        top = seed_top(Ws[:, 1:], P[:, 1:])
        p_before = top.mean(0)
        for t in range(1, 13):
            odds_rows.append(dict(week_start=w, team_id=t, team=names[t],
                                  p_playoffs=round(float(p_before[t - 1]), 4)))
        for g in [x for x in fut if x["week"] == w]:
            h, a = g["home_id"], g["away_id"]
            sh, sa = sims[g["matchup_id"]]
            hwin = sh > sa
            p_home = top[hwin].mean(0)
            p_away = top[~hwin].mean(0)
            lev = float(np.abs(p_home - p_away).sum())
            outcomes = {"actual": (g["home_pts"], g["away_pts"])}
            if g["status"] == "pending":
                # Both results, each at its own expected score from ESPN's numbers.
                outcomes = {"home_wins": None, "away_wins": None}
            for label, sc in outcomes.items():
                if sc is None:
                    mask = hwin if label == "home_wins" else ~hwin
                    p_after = top[mask].mean(0)
                    winner = g["home"] if label == "home_wins" else g["away"]
                else:
                    W2 = Ws.copy()
                    P2 = P.copy()
                    W2[:, h] += float(sc[0] > sc[1]) - hwin.astype(float)
                    W2[:, a] += float(sc[1] > sc[0]) - (~hwin).astype(float)
                    P2[:, h] += sc[0] - sh
                    P2[:, a] += sc[1] - sa
                    p_after = seed_top(W2[:, 1:], P2[:, 1:]).mean(0)
                    winner = g["home"] if sc[0] > sc[1] else g["away"]
                delta = p_after - p_before
                impact = float(np.abs(delta).sum())
                order = np.argsort(-np.abs(delta))
                movers = "; ".join(f"{names[i + 1]} {100 * p_before[i]:.0f}->{100 * p_after[i]:.0f}"
                                   for i in order[:3] if abs(delta[i]) >= 0.005)
                row = dict(week=w, matchup_id=g["matchup_id"], home=g["home"], away=g["away"],
                           home_pts=g["home_pts"], away_pts=g["away_pts"], winner=winner,
                           status=g["status"] if label == "actual" else f"pending:{label}",
                           p_home_win_pregame=round(float(hwin.mean()), 3),
                           impact_pct_pts=round(100 * impact, 1),
                           leverage_pct_pts=round(100 * lev, 1),
                           home_before=round(100 * float(p_before[h - 1]), 1),
                           home_after=round(100 * float(p_after[h - 1]), 1),
                           away_before=round(100 * float(p_before[a - 1]), 1),
                           away_after=round(100 * float(p_after[a - 1]), 1),
                           biggest_movers=movers)
                if g["status"] == "pending":
                    pending_branch[label] = row
                imp_rows.append(row)
    return names, games, imp_rows, odds_rows, pulled, snap_pulled, lg_mean, sd


def flip_test(names, games, imp_rows):
    """Final field under each Interns-Grim result, then flip each other game."""
    pend = next(g for g in games if g["status"] == "pending")
    scen = {}
    exp_h, exp_a = pend["home_pts"], pend["away_pts"]
    # Interns win: ESPN-style expected finals. Grim win: Darnold scores far below.
    scen["Interns win"] = {pend["matchup_id"]: (max(exp_h, exp_a + 0.01), min(exp_h, exp_a))}
    scen["Grim Keeper wins"] = {pend["matchup_id"]: (pend["home_live"], max(exp_a, pend["home_live"] + 0.01))}
    fields, rows = {}, []
    for label, ov in scen.items():
        W, PF = standings(games, LAST_WEEK, ov)
        base = set(np.where(seed_top(W[1:], PF[1:]))[0] + 1)
        fields[label] = (base, W, PF)
        for g in games:
            if g["status"] == "pending":
                continue
            hp, ap = g["home_pts"], g["away_pts"]
            # Keep points, flip only the win.
            W2, PF2 = standings(games, LAST_WEEK, ov)
            W2[g["home_id"]] += (ap > hp) - (hp > ap)
            W2[g["away_id"]] += (hp > ap) - (ap > hp)
            f2 = set(np.where(seed_top(W2[1:], PF2[1:]))[0] + 1)
            if f2 != base:
                rows.append(dict(scenario=label, week=g["week"], matchup_id=g["matchup_id"],
                                 game=f"{g['home']} vs {g['away']}",
                                 in_if_flipped=", ".join(names[t] for t in sorted(f2 - base)),
                                 out_if_flipped=", ".join(names[t] for t in sorted(base - f2))))
    return fields, rows


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    names, games, imp, odds, pulled, snap_pulled, lg, sd = run(args.n, args.seed)
    fields, flips = flip_test(names, games, imp)
    flipped = {(r["scenario"], r["matchup_id"]) for r in flips}
    for r in imp:
        r["flip_changes_field_if_interns_win"] = ("Interns win", r["matchup_id"]) in flipped
        r["flip_changes_field_if_grim_wins"] = ("Grim Keeper wins", r["matchup_id"]) in flipped
    os.makedirs(args.out, exist_ok=True)
    write_csv(os.path.join(args.out, "matchups_2026.csv"),
              [{k: g[k] for k in ("week", "matchup_id", "home_id", "home", "home_pts", "away_id",
                                  "away", "away_pts", "home_live", "away_live", "home_left",
                                  "away_left", "status")} for g in games])
    write_csv(os.path.join(args.out, "game_importance_2026.csv"),
              sorted(imp, key=lambda r: -r["impact_pct_pts"]))
    write_csv(os.path.join(args.out, "team_odds_by_week_2026.csv"), odds)
    srows = []
    for label, (field, W, PF) in fields.items():
        order = sorted(range(1, 13), key=lambda t: (-W[t], -PF[t]))
        for i, t in enumerate(order):
            srows.append(dict(scenario=label, seed=i + 1, team=names[t], wins=int(W[t]),
                              losses=int(LAST_WEEK - W[t]), points_for=round(PF[t], 2),
                              in_playoffs=t in field))
    write_csv(os.path.join(args.out, "playoff_field_scenarios_2026.csv"), srows)
    write_csv(os.path.join(args.out, "flip_changes_field_2026.csv"),
              flips or [dict(scenario="", week="", matchup_id="", game="", in_if_flipped="", out_if_flipped="")])
    json.dump(dict(espn_pull=pulled, week13_snapshot=snap_pulled, n=args.n, seed=args.seed,
                   league_mean=round(lg, 2), weekly_sd=round(sd, 2), K=K),
              open(os.path.join(args.out, "run_meta.json"), "w"), indent=1)
    ranked = sorted([r for r in imp if not r["status"].startswith("pending")],
                    key=lambda r: -r["impact_pct_pts"])
    print(f"league mean {lg:.1f}  weekly SD {sd:.1f}")
    for r in ranked[:12]:
        print(f"wk{r['week']:>2} {r['winner']:<24} {r['home']:<24} {r['home_pts']:>6} - {r['away_pts']:<6} {r['away']:<24} "
              f"impact {r['impact_pct_pts']:5.1f} lev {r['leverage_pct_pts']:5.1f}  {r['biggest_movers']}")
    for r in imp:
        if r["status"].startswith("pending"):
            print("PENDING", r["status"], r["impact_pct_pts"], r["leverage_pct_pts"], r["biggest_movers"])
    print("flips that change the field:", len(flips))
    for r in flips:
        print(" ", r)


if __name__ == "__main__":
    main()
