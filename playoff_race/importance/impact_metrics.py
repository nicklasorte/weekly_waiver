"""Ten ways to measure how much a 2026 NCFOM game mattered, computed on every game.

Shares the simulation setup of important_games.py (same team-strength model,
weekly SD, seeding). For each week w it simulates the rest of the regular season
AND the playoffs (two-week semifinals 1v4 and 2v3, two-week final), then scores
each week-w game on ten measures. See IMPACT_METRICS.md for definitions.

The pending game (Unpaid Interns vs Grim Keeper) is left out of the rankings.
M9 needs one final playoff field and uses the "Interns win" scenario (ESPN's 81%
favorite, espn_winprob_2026-12-07T1124Z.json). M8 is reported under both results.

Usage: python impact_metrics.py [--n 60000] [--seed 13]
Writes: impact_metrics_2026.csv, impact_metrics_summary.csv
"""
import argparse
import csv
import os

import numpy as np

from important_games import HERE, LAST_WEEK, history_params, load_teams_and_games
from sim_core import SEATS, fix_score, seed_top, simulate_week, standings


def ranks(wins, pf):
    key = wins * 1e5 + pf
    return (-key).argsort(-1).argsort(-1)          # 0 = seed 1


def entropy(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def title_odds(rk, mu, sd, rng):
    """Champion per sim. rk: (n, 12) ranks for teams 1..12. Two-week rounds."""
    n = rk.shape[0]
    seed_team = np.argsort(rk, axis=1)[:, :4]     # column j = team index (0-based) holding seed j+1
    m = mu[1:][seed_team]                          # (n, 4) strengths
    two = lambda: rng.normal(2 * m, sd * np.sqrt(2))
    s1 = two()
    w14 = np.where(s1[:, 0] > s1[:, 3], seed_team[:, 0], seed_team[:, 3])
    w23 = np.where(s1[:, 1] > s1[:, 2], seed_team[:, 1], seed_team[:, 2])
    mf = np.stack([mu[1:][w14], mu[1:][w23]], 1)
    f = rng.normal(2 * mf, sd * np.sqrt(2))
    champ = np.where(f[:, 0] > f[:, 1], w14, w23)
    out = np.zeros((n, 12), bool)
    out[np.arange(n), champ] = True
    return out


def run(n, seed):
    names, games, *_ = load_teams_and_games()
    lg, sd = history_params()
    rng = np.random.default_rng(seed)
    pend = next(g for g in games if g["status"] == "pending")
    # Final standings under each Monday-night result. Interns win: ESPN-style expected
    # finals. Grim Keeper wins: Interns stay at their live score.
    scen = {"interns": {pend["matchup_id"]: (max(pend["home_pts"], pend["away_pts"] + 0.01),
                                             min(pend["home_pts"], pend["away_pts"]))},
            "grim": {pend["matchup_id"]: (pend["home_live"], max(pend["away_pts"], pend["home_live"] + 0.01))}}
    finals = {}
    for k, ov in scen.items():
        Wf, PFf = standings(games, LAST_WEEK, ov)
        finals[k] = (Wf, PFf, seed_top(Wf[1:], PFf[1:]))
    final_field = finals["interns"][2]                # M9 uses the likely result
    out = []
    for w in range(1, LAST_WEEK + 1):
        sim = simulate_week(games, w, n, rng, lg, sd)
        mu, Ws, P, sims, fut = sim["mu"], sim["Ws"], sim["P"], sim["sims"], sim["fut"]
        # One set of playoff draws per week, reused for every state below
        # (common random numbers), so differences come from seeding alone. Seeded from
        # (seed, week), not drawn from rng, so the season stream matches important_games.py.
        play_seed = [seed, w]

        def state(Wx, Px):
            rk = ranks(Wx[:, 1:], Px[:, 1:])
            top = rk < SEATS
            champ = title_odds(rk, mu, sd, np.random.default_rng(play_seed))
            match = (top == final_field).all(1)
            # M10 counts playoff seeds only: seeds 5-12 all count as 5 ("out").
            return dict(p=top.mean(0), seed=np.minimum(rk + 1, SEATS + 1).mean(0), title=champ.mean(0),
                        field=match.mean(), top=top)

        before = state(Ws, P)
        for g in [x for x in fut if x["week"] == w and x["status"] != "pending"]:
            h, a = g["home_id"], g["away_id"]
            sh, sa = sims[g["matchup_id"]]
            hwin = sh > sa
            hp, ap = g["home_pts"], g["away_pts"]
            hw_act = hp > ap

            def fix(hs, as_):
                return fix_score(Ws, P, sims, g, hs, as_)

            after = state(*fix(hp, ap))
            # M7: same result, each team at its own expected score. In an upset the
            # expectations would reverse the result, so the two values are swapped.
            eh, ea = mu[h], mu[a]
            if (eh > ea) != hw_act:
                eh, ea = (max(eh, ea) + 0.01, min(eh, ea)) if hw_act else (min(eh, ea), max(eh, ea) + 0.01)
            res_only = state(*fix(eh, ea))
            p_b, p_a = before["p"], after["p"]
            p_home = before["top"][hwin].mean(0)
            p_away = before["top"][~hwin].mean(0)
            pw = hwin.mean()
            lev = np.abs(p_home - p_away).sum()
            # M8 hindsight flip: final standings with this one result flipped, points kept.
            changed = {}
            for k, (Wf, PFf, ff) in finals.items():
                W3 = Wf.copy()
                W3[h] += (ap > hp) - (hp > ap)
                W3[a] += (hp > ap) - (ap > hp)
                changed[k] = int((seed_top(W3[1:], PFf[1:]) & ~ff).sum())
            winner = g["home"] if hw_act else g["away"]
            dt = np.abs(after["title"] - before["title"])
            dp = np.abs(p_a - p_b)
            out.append(dict(
                week=w, matchup_id=g["matchup_id"], home=g["home"], away=g["away"],
                home_pts=hp, away_pts=ap, winner=winner, status=g["status"],
                p_winner_pregame=round(float(pw if hw_act else 1 - pw), 3),
                m1_net_odds_change=round(100 * dp.sum(), 1),
                m2_leverage=round(100 * lev, 1),
                m3_expected_impact=round(100 * 2 * pw * (1 - pw) * lev, 1),
                m4_bits_resolved=round(float(entropy(p_b).sum() - entropy(p_a).sum()), 3),
                m5_title_odds_change=round(100 * dt.sum(), 1),
                m6_max_team_swing=round(100 * dp.max(), 1),
                m6_team=names[int(dp.argmax()) + 1],
                m7_points_impact=round(100 * np.abs(p_a - res_only["p"]).sum(), 1),
                m8_seats_change_if_flipped=changed["interns"],
                m8_seats_change_if_flipped_grim_wins=changed["grim"],
                m8_margin=round(abs(hp - ap), 2),
                m9_final_field_log2_gain=round(float(np.log2(max(after["field"], 1 / n) /
                                                             max(before["field"], 1 / n))), 2),
                m10_seed_change=round(float(np.abs(after["seed"] - before["seed"]).sum()), 2),
            ))
    return out, n


def summary(rows):
    keys = [("m1_net_odds_change", "Net odds change (538)", 1), ("m2_leverage", "Leverage at kickoff", 1),
            ("m3_expected_impact", "Expected impact", 1), ("m4_bits_resolved", "Uncertainty resolved (bits)", 1),
            ("m5_title_odds_change", "Title-odds change", 1), ("m6_max_team_swing", "Biggest one-team swing", 1),
            ("m7_points_impact", "Points impact (tiebreak)", 1), ("m9_final_field_log2_gain", "Progress toward final field", 1),
            ("m10_seed_change", "Seeding change (seeds 1-4)", 1)]
    base = np.array([r["m1_net_odds_change"] for r in rows])
    out = []
    for k, label, sign in keys:
        v = np.array([r[k] for r in rows]) * sign
        top = rows[int(v.argmax())]
        rho = np.corrcoef(np.argsort(np.argsort(-v)), np.argsort(np.argsort(-base)))[0, 1]
        t10 = set(np.argsort(-v)[:10]) & set(np.argsort(-base)[:10])
        out.append(dict(measure=label, column=k, top_game=f"Wk {top['week']}: {top['winner']} "
                        f"({top['home']} {top['home_pts']}-{top['away_pts']} {top['away']})",
                        top_value=top[k], spearman_vs_m1=round(float(rho), 2), top10_overlap_with_m1=len(t10)))
    for col, lab in (("m8_seats_change_if_flipped", "if the Interns win"),
                     ("m8_seats_change_if_flipped_grim_wins", "if Grim Keeper wins")):
        flips = [r for r in rows if r[col] > 0]
        close = min(flips, key=lambda r: r["m8_margin"])
        out.append(dict(measure=f"Closest call that decided a seat, {lab}", column="m8_margin",
                        top_game=f"Wk {close['week']}: {close['winner']} ({close['home']} {close['home_pts']}-"
                                 f"{close['away_pts']} {close['away']})", top_value=close["m8_margin"],
                        spearman_vs_m1="", top10_overlap_with_m1=f"{len(flips)} games change the field if flipped"))
    return out


def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=HERE)
    args = ap.parse_args()
    rows, n = run(args.n, args.seed)
    write(os.path.join(args.out, "impact_metrics_2026.csv"), rows)
    s = summary(rows)
    write(os.path.join(args.out, "impact_metrics_summary.csv"), s)
    for r in s:
        print(f"{r['measure']:<34} {r['top_value']!s:>7}  rho {r['spearman_vs_m1']!s:>5}  "
              f"top10 {r['top10_overlap_with_m1']!s:<3}  {r['top_game']}")
