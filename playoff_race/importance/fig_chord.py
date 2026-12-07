"""Chord diagram of the season's 10 most important games (fig36).

Every team is an arc on the ring. Each top-10 game is a curved arrow from the loser to
the winner, colored by the winner, width by impact. Teams in no top-10 game stay on the
ring so the whole league is visible.

Reads game_importance_2026.csv. Writes ../out/fig36_top10_chord.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.patches import FancyArrowPatch, PathPatch, Wedge
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_important_games import DARK, OUT, SHORT, OnePager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# Ring order spreads each team's opponents across the circle so arrows sweep through the middle.
# Arc length grows with a team's number of top-10 games; teams with none get a thin arc.
RING = ["Fearsome Creatures", "Unpaid Interns", "Hounds of Higgins", "nondescript humans",
        "Mahomes Cookin", "Chancellor's Chumps", "The Zorpwave Initiative", "Anton's Haircut",
        "NONE"]
NONE = ["Always Call Tails", "Grim Keeper", "Pro Bowlers", "Rather be skiing"]   # no top-10 game
# One color per team. Darker shades so arrows and labels read on white.
COL = {"Fearsome Creatures": "#9A5408", "Chancellor's Chumps": "#8E5B8C", "Hounds of Higgins": "#1B7F5A",
       "The Zorpwave Initiative": "#B0457E", "Mahomes Cookin": "#C2410C", "Unpaid Interns": "#1F5FA8",
       "Anton's Haircut": "#6B6B6B", "NONE": "#7A8089", "nondescript humans": "#5B6BBF"}
R_IN, R_OUT = 0.90, 1.0
GAP = 2.5      # degrees between team arcs


def main():
    g = [r for r in csv.DictReader(open(os.path.join(HERE, "game_importance_2026.csv")))
         if not r["status"].startswith("pending")]
    for r in g:
        r["impact_pct_pts"] = float(r["impact_pct_pts"])
    top = sorted(g, key=lambda r: -r["impact_pct_pts"])[:10]
    assert set(RING) >= {t for r in top for t in (r["home"], r["away"])}
    cnt = {t: sum(t in (r["home"], r["away"]) for r in top) for t in RING}
    assert sum(t in (r["home"], r["away"]) for r in top for t in NONE) == 0
    wts = {t: cnt[t] + 0.6 if t != "NONE" else 1.6 for t in RING}
    tot = sum(wts.values())
    spans = {t: 360 * wts[t] / tot for t in RING}
    start, a = {}, 90.0
    for t in RING:                                                   # clockwise from the top
        start[t] = a
        a -= spans[t]

    most = max(cnt.values())
    lead = [SHORT[t] for t in RING if cnt[t] == most]
    none = NONE
    p = OnePager(headline=f"The 10 games that shaped the race: {' and '.join(lead)} played in {most}; "
                          f"{len(none)} teams played in none",
                 subhead="Each arrow is one top-10 game, pointing from the loser to the winner and colored by the "
                         "winner. Thicker = bigger swing in playoff odds. #1-#3 are tied",
                 source="Source: ESPN league API, Weeks 1-13; 60,000-run season simulation. Importance = total change "
                        "in all teams' playoff odds (FiveThirtyEight method). Week 13 provisional until Monday night.",
                 theme="modern", layout="hero", marking=False, margin_right=3.5, size=(11, 7.5),
                 alt="Chord diagram: the twelve teams around a ring, with curved arrows for the ten most important "
                     "games, each from the loser to the winner.")
    ax = p.panel(0, grid=None)
    ax.set_aspect("equal")
    ax.axis("off")

    # Team arcs and outside labels.
    for t in RING:
        span = spans[t]
        a0 = start[t] - span + GAP / 2
        a1 = start[t] - GAP / 2
        ax.add_patch(Wedge((0, 0), R_OUT, a0, a1, width=R_OUT - R_IN, facecolor=COL[t],
                           alpha=1.0 if cnt[t] else 0.35, edgecolor="white", lw=1))
        mid = np.deg2rad((a0 + a1) / 2)
        x, y = 1.05 * np.cos(mid), 1.05 * np.sin(mid)
        ha = "left" if x > 0.15 else ("right" if x < -0.15 else "center")
        va = "bottom" if y > 0.6 else ("top" if y < -0.6 else "center")
        lab = SHORT[t] + f" ({cnt[t]})" if t != "NONE" else "No top-10 games:\n" + ", ".join(SHORT[x] for x in NONE[:2]) + ",\n" + ", ".join(SHORT[x] for x in NONE[2:])
        ax.text(x, y, lab, ha=ha, va=va,
                fontsize=11 if cnt[t] else 9, fontweight="bold" if cnt[t] else "normal",
                color="#1d1d1f" if cnt[t] else DARK)

    # Endpoint slots: spread each team's games across its arc.
    slot = {t: 0 for t in RING}

    def endpoint(t):
        k, n = slot[t], cnt[t]
        slot[t] += 1
        a = start[t] - spans[t] * (k + 1) / (n + 1)
        a = np.deg2rad(a)
        return np.array([R_IN * np.cos(a), R_IN * np.sin(a)])

    wmax = top[0]["impact_pct_pts"]
    for k, r in enumerate(sorted(top, key=lambda r: r["impact_pct_pts"])):   # biggest drawn last
        rank = top.index(r) + 1
        win = r["winner"]
        lose = r["away"] if win == r["home"] else r["home"]
        p0, p2 = endpoint(lose), endpoint(win)
        chord = np.linalg.norm(p2 - p0)
        p1 = (p0 + p2) / 2 * 0.35                                              # pull toward the center
        lw = 1.6 + 4.2 * (r["impact_pct_pts"] / wmax) ** 2
        arrow = FancyArrowPatch(path=Path([p0, p1, p2], [Path.MOVETO, Path.CURVE3, Path.CURVE3]),
                                arrowstyle=f"-|>,head_length={4 + lw * 0.9:.1f},head_width={2.5 + lw * 0.6:.1f}",
                                color=COL[win], lw=lw, alpha=0.95, zorder=3, shrinkA=0, shrinkB=1)
        ax.add_patch(arrow)
        m = 0.25 * p0 + 0.5 * p1 + 0.25 * p2                                   # Bezier midpoint
        ax.text(m[0], m[1], f"#{rank}", ha="center", va="center", fontsize=9.5, fontweight="bold",
                color=COL[win], zorder=5, bbox=dict(fc="white", ec=COL[win], lw=0.8, pad=1.4,
                                                     boxstyle="round,pad=0.25"))

    for k, r in enumerate(top):
        win = r["winner"]
        lose = r["away"] if win == r["home"] else r["home"]
        ws, ls = (r["home_pts"], r["away_pts"]) if win == r["home"] else (r["away_pts"], r["home_pts"])
        ax.text(1.14, 0.98 - 0.098 * k, f"#{k + 1}", transform=ax.transAxes, fontsize=10.5, fontweight="bold",
                color=COL[win], va="top")
        ax.text(1.22, 0.98 - 0.098 * k, f"Wk {r['week']}: {SHORT[win]} beat {SHORT[lose]} "
                f"{float(ws):.0f}-{float(ls):.0f}", transform=ax.transAxes, fontsize=10,
                fontweight="bold" if k < 3 else "normal", color="#1d1d1f", va="top")
    ax.set_xlim(-1.55, 1.55)
    ax.set_ylim(-1.22, 1.22)
    p.save(os.path.join(OUT, "fig36_top10_chord"))


if __name__ == "__main__":
    main()
