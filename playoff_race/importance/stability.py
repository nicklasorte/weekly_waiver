"""How stable is the M1 ranking? Rerun important_games.run over random seeds and two
shrinkage weights, and flag games tied for first.

Tie rule: a game is tied for first if its highest impact across the seed runs is at
least the lowest impact across the seed runs of the seed-13 #1 game (the ranges overlap).
K = 2 and K = 12 are reported but don't enter the tie rule.

Writes impact_seed_range_2026.csv.
Usage: python stability.py [--n 60000]
"""
import argparse
import csv
import os

import important_games as ig
import sim_core

SEEDS = [13, 99, 1, 2, 3, 4, 5, 6]


def impacts(n, seed):
    rows = ig.run(n, seed)[2]
    return {r["matchup_id"]: r for r in rows if not r["status"].startswith("pending")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60000)
    ap.add_argument("--out", default=ig.HERE)
    args = ap.parse_args()
    runs = {s: impacts(args.n, s) for s in SEEDS}
    k_runs = {}
    k0 = sim_core.K
    for k in (2, 12):
        sim_core.K = k
        k_runs[k] = impacts(args.n, 13)
    sim_core.K = k0
    base = runs[13]
    ids = sorted(base, key=lambda m: -base[m]["impact_pct_pts"])
    lo = {m: min(runs[s][m]["impact_pct_pts"] for s in SEEDS) for m in ids}
    hi = {m: max(runs[s][m]["impact_pct_pts"] for s in SEEDS) for m in ids}
    top = ids[0]
    out = []
    for rank, m in enumerate(ids, 1):
        r = base[m]
        out.append(dict(rank_seed13=rank, week=r["week"], matchup_id=m, winner=r["winner"],
                        game=f"{r['home']} {r['home_pts']}-{r['away_pts']} {r['away']}",
                        impact_seed13=r["impact_pct_pts"], seed_min=lo[m], seed_max=hi[m],
                        times_ranked_first=sum(max(runs[s], key=lambda x: runs[s][x]["impact_pct_pts"]) == m
                                               for s in SEEDS),
                        impact_K2=k_runs[2][m]["impact_pct_pts"], impact_K12=k_runs[12][m]["impact_pct_pts"],
                        tied_for_first=hi[m] >= lo[top]))
    with open(os.path.join(args.out, "impact_seed_range_2026.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    for r in out[:6]:
        print(r["rank_seed13"], r["week"], r["winner"], r["impact_seed13"], r["seed_min"], r["seed_max"],
              r["times_ranked_first"], r["impact_K2"], r["impact_K12"], r["tied_for_first"])


if __name__ == "__main__":
    main()
