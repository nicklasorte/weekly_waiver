"""Tests for playoff_race/importance (game-importance model and the ten impact measures).

Written before the red-team fixes of reviews/red-team/2026-12-07-impact-metrics.md.
Expected values are worked out by hand in the comments.
"""
import csv
import json
import os
import sys

import numpy as np
import pytest

IMP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "playoff_race", "importance")
sys.path.insert(0, IMP)

import important_games as ig  # noqa: E402
import impact_metrics as im  # noqa: E402


def rows(name):
    return list(csv.DictReader(open(os.path.join(IMP, name))))


def test_seed_top_hand_case():
    # Teams 1..12 (index 0..11). Wins: team 3 has 9, teams 1 and 2 have 8, team 4 has 7, rest 5.
    # Team 1 PF 1400 beats team 2 PF 1500? No: tiebreak is PF, so team 2 (1500) ranks above team 1.
    # Seeds: 3, 2, 1, 4 -> top four = teams 1, 2, 3, 4. Team 5 (5 wins, PF 2000) is out despite most points.
    w = np.array([8, 8, 9, 7, 5, 5, 5, 5, 5, 5, 5, 5], float)
    pf = np.array([1400, 1500, 1300, 1200, 2000, 1, 2, 3, 4, 5, 6, 7], float)
    assert list(np.where(ig.seed_top(w, pf))[0] + 1) == [1, 2, 3, 4]
    # Ranks: team 3 seed 1 (rank 0), team 2 rank 1, team 1 rank 2, team 4 rank 3, team 5 rank 4.
    assert list(im.ranks(w, pf)[:5]) == [2, 1, 0, 3, 4]


def test_matchups_match_raw_pull():
    raw = json.load(open(os.path.join(IMP, "espn_schedule_2026_pull.json")))
    m = {int(r["matchup_id"]): r for r in rows("matchups_2026.csv")}
    assert len(m) == 78
    for wk, mid, h, hp, hl, a, ap, al, _ in raw["rows"]:
        r = m[mid]
        assert int(r["home_id"]) == h and int(r["away_id"]) == a
        if wk < 13:
            assert float(r["home_pts"]) == hp and float(r["away_pts"]) == ap
        else:
            # Week 13 provisional = ESPN live points + projections of starters yet to play.
            assert abs(float(r["home_pts"]) - (hl + float(r["home_left"]))) < 0.011
            assert abs(float(r["away_pts"]) - (al + float(r["away_left"]))) < 0.011


def test_odds_sum_to_four_seats():
    o = rows("team_odds_by_week_2026.csv")
    for w in range(1, 14):
        s = sum(float(x["p_playoffs"]) for x in o if int(x["week_start"]) == w)
        assert abs(s - 4) < 0.001, (w, s)


def test_m1_at_least_twice_m6():
    # Odds sum to 4 seats, so total gains = total losses and sum|d| >= 2 max|d|.
    # Each value is rounded to 0.1, so allow 0.15.
    for r in rows("impact_metrics_2026.csv"):
        assert float(r["m1_net_odds_change"]) >= 2 * float(r["m6_max_team_swing"]) - 0.15, r["matchup_id"]


def test_m10_ignores_eliminated_teams():
    # Pro Bowlers vs Anton's Haircut, Week 13 (matchup 74): both have 0% playoff odds before
    # the week, so with seeds 5..12 counted as "out" the seeding change must be 0.
    r = [x for x in rows("impact_metrics_2026.csv") if x["matchup_id"] == "74"][0]
    assert float(r["m1_net_odds_change"]) == 0.0
    assert float(r["m10_seed_change"]) == 0.0


def test_both_scripts_share_one_simulation():
    # Same seed and n: M1 from impact_metrics must equal impact from important_games for every game.
    # If either script's simulation drifts (K, week loop, draw order), this fails.
    a = {r["matchup_id"]: r["impact_pct_pts"] for r in ig.run(3000, 5)[2] if not r["status"].startswith("pending")}
    b = {r["matchup_id"]: r["m1_net_odds_change"] for r in im.run(3000, 5)[0]}
    assert a.keys() == b.keys()
    assert all(a[k] == b[k] for k in a)
    src_ig = open(os.path.join(IMP, "important_games.py")).read()
    src_im = open(os.path.join(IMP, "impact_metrics.py")).read()
    assert "simulate_week(" in src_ig and "simulate_week(" in src_im


def test_interns_win_prob_has_a_committed_source():
    path = os.path.join(IMP, "espn_winprob_2026-12-07T1124Z.json")
    d = json.load(open(path))
    p = d["matchups"]["10v5"]["home_win_prob"]
    assert p == 0.81
    import fig_team_paths
    assert fig_team_paths.P_INTERNS == p


def test_closest_call_given_for_both_monday_results():
    s = rows("impact_metrics_summary.csv")
    labels = [r["measure"] for r in s]
    assert any("if the Interns win" in x for x in labels)
    assert any("if Grim Keeper wins" in x for x in labels)


def test_top_game_tie_is_reported():
    # A seed sweep must exist, and the top M1 game must be flagged tied when another
    # game's seed range overlaps it (Wk 13 Fearsome-Hounds vs Mahomes-Zorpwave, Mahomes wk10).
    r = rows("impact_seed_range_2026.csv")
    tied = [x for x in r if x["tied_for_first"] == "True"]
    assert len(tied) >= 2


def test_regression_against_committed_results():
    # Rerun the committed configuration (n = 60,000, seed 13). Every game's impact and
    # leverage must match game_importance_2026.csv exactly; any change to the model,
    # the shared simulation, or the data shows up here.
    new = {r["matchup_id"]: r for r in ig.run(60000, 13)[2]}
    old = {int(r["matchup_id"]): r for r in rows("game_importance_2026.csv")}
    for mid, r in new.items():
        key = (mid, r["status"])
        o = [x for x in rows("game_importance_2026.csv") if int(x["matchup_id"]) == mid and x["status"] == r["status"]][0]
        assert float(o["impact_pct_pts"]) == r["impact_pct_pts"], key
        assert float(o["leverage_pct_pts"]) == r["leverage_pct_pts"], key
    assert len(old) == 78


def test_m3_is_leverage_times_coin_flip_factor():
    # M3 = 2p(1-p) x M2, p = pregame win probability (either side; 2p(1-p) is symmetric).
    # Example: p = 0.559, M2 = 143.1 -> 2 x 0.559 x 0.441 x 143.1 = 70.55 -> 70.6 (Mahomes-Zorpwave).
    for r in rows("impact_metrics_2026.csv"):
        p = float(r["p_winner_pregame"])
        assert abs(2 * p * (1 - p) * float(r["m2_leverage"]) - float(r["m3_expected_impact"])) < 0.25, r["matchup_id"]


def test_metrics_regression_against_committed_results():
    # Rerun impact_metrics (n = 60,000, seed 13); every measure must match the committed CSV.
    new = {str(r["matchup_id"]): r for r in im.run(60000, 13)[0]}
    for o in rows("impact_metrics_2026.csv"):
        r = new[o["matchup_id"]]
        for k, v in o.items():
            if k.startswith("m") and k[1].isdigit() and k != "m6_team":
                assert float(v) == float(r[k]), (o["matchup_id"], k)
