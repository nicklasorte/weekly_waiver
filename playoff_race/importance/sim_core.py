"""The one season simulation shared by important_games.py and impact_metrics.py.

Team strength: points per game through the prior week, shrunk toward the 2023-2025
league mean with a weight of K games. Weekly score ~ Normal(strength, SD).
Seeding: wins, then total points for; top SEATS make the playoffs.
"""
import numpy as np

K = 6          # shrinkage weight, games (same as ../sim.py)
SEATS = 4


def seed_top(wins, pf):
    """wins, pf: (..., 12) arrays for team ids 1..12. Returns bool mask of the top SEATS."""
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


def simulate_week(games, w, n, rng, lg_mean, sd):
    """Simulate weeks w..end from the standings before week w.

    Returns dict: W0, PF0 (standings before w), mu (strengths), Ws, P ((n, 13) final
    wins and points for), sims {matchup_id: (home_scores, away_scores)}, fut (games >= w).
    Draws exactly two normal vectors per future game, in schedule order, and nothing else
    from rng, so every caller sees the same stream.
    """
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
    return dict(W0=W0, PF0=PF0, mu=mu, Ws=Ws, P=P, sims=sims, fut=fut)


def fix_score(Ws, P, sims, g, hs, as_):
    """Copies of Ws, P with game g's simulated scores replaced by (hs, as_)."""
    h, a = g["home_id"], g["away_id"]
    sh, sa = sims[g["matchup_id"]]
    hwin = sh > sa
    W2, P2 = Ws.copy(), P.copy()
    W2[:, h] += float(hs > as_) - hwin
    W2[:, a] += float(as_ > hs) - (~hwin)
    P2[:, h] += hs - sh
    P2[:, a] += as_ - sa
    return W2, P2
