"""One picture per team: playoff odds after every week of 2026, every game marked.

Reads team_odds_by_week_2026.csv, game_importance_2026.csv, playoff_field_scenarios_2026.csv.
Writes ../out/teams/team_<slug>.png (+ pdf, svg, alt text).

Odds after week w = simulated odds at the start of week w+1. After Week 13, every
seat is set except Interns vs Grim Keeper: teams in under both results show 100%,
teams out under both show 0%, and the Interns and Hounds split ESPN's win
probability for that game (P_INTERNS).
"""
import csv
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_important_games import (ACCENT, DARK, GRAY, SHORT, OnePager, done, pending, rows,  # noqa: E402
                                 top)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "teams")
import json  # noqa: E402
WINPROB = json.load(open(os.path.join(HERE, "espn_winprob_2026-12-07T1124Z.json")))["matchups"]["10v5"]
P_INTERNS = WINPROB["home_win_prob"]   # ESPN win probability, Interns vs Grim Keeper
LOSS = "#5F656D"
STRIP = {"Grim Keeper": "Grim", "nondescript humans": "nondesc.", "Pro Bowlers": "ProBowl",
         "The Zorpwave Initiative": "Zorp", "Fearsome Creatures": "Fearsome"}

odds = rows("team_odds_by_week_2026.csv")
scen = rows("playoff_field_scenarios_2026.csv")
teams = sorted({o["team"] for o in odds})


def final_odds(team):
    a = [s for s in scen if s["team"] == team and s["scenario"] == "Interns win"][0]["in_playoffs"] == "True"
    b = [s for s in scen if s["team"] == team and s["scenario"] == "Grim Keeper wins"][0]["in_playoffs"] == "True"
    return 100 * (P_INTERNS * a + (1 - P_INTERNS) * b)


def team_games(team):
    g = []
    for r in sorted(done + [pending["home_wins"]], key=lambda r: r["week"]):
        if team not in (r["home"], r["away"]):
            continue
        side = "home" if r["home"] == team else "away"
        opp = r["away"] if side == "home" else r["home"]
        pts, opts = (r["home_pts"], r["away_pts"]) if side == "home" else (r["away_pts"], r["home_pts"])
        res = "?" if r["status"].startswith("pending") else ("W" if r["winner"] == team else "L")
        rank = top.index(r) + 1 if r in top else None
        g.append(dict(week=r["week"], opp=opp, res=res, pts=pts, opts=opts, rank=rank,
                      before=r[f"{side}_before"], after=r[f"{side}_after"]))
    return g


def make(team):
    ys = [100 * float(o["p_playoffs"]) for w in range(1, 14) for o in odds
          if int(o["week_start"]) == w and o["team"] == team] + [final_odds(team)]
    xs = list(range(0, 14))
    games = team_games(team)
    wins = sum(g["res"] == "W" for g in games)
    losses = sum(g["res"] == "L" for g in games)
    known = [g for g in games if g["res"] != "?"]
    big = max(known, key=lambda g: abs(g["after"] - g["before"]))
    fin = ys[-1]
    status = ("in the playoffs" if fin >= 99.5 else "out" if fin <= 0.5 else
              f"{fin:.0f}% to make it, waiting on Monday night")
    peak = max(range(14), key=lambda i: ys[i])
    head = (f"{SHORT[team]} ({wins}-{losses}{', 1 pending' if len(known) < len(games) else ''}): {status}. "
            f"Biggest swing: Week {big['week']} {'win over' if big['res'] == 'W' else 'loss to'} "
            f"{SHORT[big['opp']]}, {big['before']:.0f}% → {big['after']:.0f}%")
    p = OnePager(headline=head,
                 subhead=f"{team}: chance of making the playoffs after each week, %. "
                         f"Below: each week's result. #N = one of the season's 10 most important games",
                 source="Source: ESPN league API, Weeks 1-13; 60,000-run season simulation, seeding by wins then "
                        f"points for. After Week 13: Interns vs Grim Keeper split at ESPN's {100 * P_INTERNS:.0f}% win probability. "
                        "Week 13 provisional until Monday night.",
                 theme="modern", layout="hero", marking=False, margin_right=0.6, size=(11, 6.5),
                 alt=f"Line chart of {team}'s playoff odds after each week of 2026 with each game's result marked.")
    ax = p.panel(0)
    ax.plot(xs, ys, color=ACCENT, lw=2.4, marker="o", ms=5, zorder=3)
    ax.annotate(f"{ys[-1]:.0f}%", (13, ys[-1]), xytext=(8, 0), textcoords="offset points",
                va="center", fontsize=11, fontweight="bold", color=ACCENT, annotation_clip=False)
    if 0 < peak < 13 and ys[peak] - ys[-1] > 15:
        ax.annotate(f"Peak {ys[peak]:.0f}%", (peak, ys[peak]), xytext=(0, 9), textcoords="offset points",
                    ha="center", fontsize=9, color=DARK)
    for g in games:
        w = g["week"]
        c = ACCENT if g["res"] == "W" else LOSS if g["res"] == "L" else DARK
        ax.text(w - 0.5, -6, f"{g['res']}", ha="center", va="top", fontsize=10, fontweight="bold", color=c)
        ax.text(w - 0.5, -14, STRIP.get(g["opp"], SHORT[g["opp"]]), ha="center", va="top", fontsize=8, color=DARK)
        if g["rank"]:
            y0, y1 = ys[w - 1], ys[w]
            ax.annotate(f"#{g['rank']}", (w - 0.5, (y0 + y1) / 2), xytext=(-9 if y1 >= y0 else 9, 0),
                        textcoords="offset points", ha="right" if y1 >= y0 else "left", va="center",
                        fontsize=9, fontweight="bold", color=ACCENT)
    ax.text(-0.45, -6, "Result", ha="right", va="top", fontsize=8.5, color=DARK)
    ax.text(-0.45, -14, "vs", ha="right", va="top", fontsize=8.5, color=DARK)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.set_xticks(xs, ["Start"] + [str(w) for w in range(1, 13)] + ["13"])
    ax.set_xlim(-0.5, 13.6)
    ax.set_ylim(-23, 108)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.tick_params(axis="x", pad=2)
    ax.set_xlabel("After week")
    ax.spines["bottom"].set_visible(False)
    slug = re.sub(r"[^a-z0-9]+", "_", team.lower()).strip("_")
    p.save(os.path.join(OUT, f"team_{slug}"))
    return slug


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for t in teams:
        print(make(t))
