"""Meaningful games: per team (fig34) and the top-10 games by team (fig35).

A game is meaningful to a team when at least STAKE percentage points of that team's
playoff odds rode on it at kickoff: P(in | team wins) - P(in | team loses), from the
season simulation (home_stake / away_stake in game_importance_2026.csv). "The rest of
the league" counts when the other ten teams' odds together had at least STAKE points
riding on the game (others_stake).

Reads game_importance_2026.csv. Writes ../out/fig34_meaningful_by_team, fig35_top10_by_team.
"""
import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_important_games import ACCENT, DARK, OUT, SHORT, OnePager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
STAKE = 10.0
LOSS = "#8A939D"
SRC = ("Source: ESPN league API, Weeks 1-13; 60,000-run season simulation. Meaningful = at least "
       f"{STAKE:.0f} percentage points of playoff odds at stake at kickoff. Week 13 provisional until Monday night.")

g = list(csv.DictReader(open(os.path.join(HERE, "game_importance_2026.csv"))))
for r in g:
    for k in ("home_stake", "away_stake", "others_stake"):
        r[k] = float(r[k])
    r["week"] = int(r["week"])
pending = [r for r in g if r["status"].startswith("pending")][:1]   # one row per game
done = [r for r in g if not r["status"].startswith("pending")]
games = done + pending


def fig34():
    teams = sorted({r["home"] for r in games})
    c = {t: dict(W=0, L=0, P=0, last=0) for t in teams}
    for r in games:
        for side, opp in (("home", "away"), ("away", "home")):
            t = r[side]
            if r[f"{side}_stake"] >= STAKE:
                key = "P" if r["status"].startswith("pending") else ("W" if r["winner"] == t else "L")
                c[t][key] += 1
                c[t]["last"] = max(c[t]["last"], r["week"])
    order = sorted(teams, key=lambda t: (c[t]["W"] + c[t]["L"] + c[t]["P"], c[t]["last"]))
    tot = {t: c[t]["W"] + c[t]["L"] + c[t]["P"] for t in teams}
    most = max(teams, key=lambda t: tot[t])
    least = min(teams, key=lambda t: tot[t])
    tops = [SHORT[t] for t in reversed(order) if tot[t] == tot[most]]
    names = ", ".join(tops[:-1]) + " and " + tops[-1] if len(tops) > 1 else tops[0]
    p = OnePager(headline=f"Every game mattered for {names} ({tot[most]} of 13); {SHORT[least]}'s "
                          f"season stopped mattering after Week {c[least]['last']}",
                 subhead=f"Games per team with at least {STAKE:.0f} points of that team's playoff odds at stake, "
                         "split by result (hatched = Monday night, undecided). Right: the last week a game was meaningful",
                 source=SRC, theme="modern", layout="hero", marking=False, margin_right=1.2, size=(11, 6.5),
                 alt="Stacked horizontal bars of meaningful games per team, split into wins and losses.")
    ax = p.panel(0, grid="x")
    y = np.arange(len(order))
    w = [c[t]["W"] for t in order]
    l = [c[t]["L"] for t in order]
    pe = [c[t]["P"] for t in order]
    ax.barh(y, w, color=ACCENT, height=0.66)
    ax.barh(y, l, left=w, color=LOSS, height=0.66)
    ax.barh(y, pe, left=np.add(w, l), color="white", edgecolor=DARK, hatch="//", height=0.66, lw=0.8)
    for i, t in enumerate(order):
        n = tot[t]
        ax.text(n + 0.2, i, f"{n}", va="center", fontsize=10, fontweight="bold", color="#1d1d1f")
        ax.text(13.6, i, f"Wk {c[t]['last']}" if c[t]["last"] else "none", va="center", ha="left",
                fontsize=9, color=DARK)
    ax.set_yticks(y, [SHORT[t] for t in order], fontsize=10)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 13.5)
    ax.set_xticks(range(0, 14, 2))
    ax.set_xlabel("Meaningful games (of 13)")
    ax.text(13.6, len(order) - 0.2, "Last", va="bottom", fontsize=9, fontweight="bold", color=DARK)
    top_i = len(order) - 1
    ax.text(w[top_i] / 2, top_i + 0.42, "Won", ha="center", va="bottom", fontsize=9, color=ACCENT,
            fontweight="bold")
    ax.text(w[top_i] + l[top_i] / 2, top_i + 0.42, "Lost", ha="center", va="bottom", fontsize=9, color=DARK,
            fontweight="bold")
    p.save(os.path.join(OUT, "fig34_meaningful_by_team"))
    return c


def fig35():
    """Top-10 games as links between the two teams that played them: a Venn of shared games."""
    top = sorted(done, key=lambda r: -float(r["impact_pct_pts"]))[:10]
    cnt = {}
    for r in top:
        for t in (r["home"], r["away"]):
            cnt[t] = cnt.get(t, 0) + 1
    # Circle order chosen so most links join neighbors (few crossings).
    ring = ["Fearsome Creatures", "Chancellor's Chumps", "Hounds of Higgins", "The Zorpwave Initiative",
            "Mahomes Cookin", "Unpaid Interns", "Anton's Haircut", "nondescript humans"]
    assert set(ring) == set(cnt), set(cnt) ^ set(ring)
    ang = {t: np.pi / 2 - 2 * np.pi * i / len(ring) for i, t in enumerate(ring)}
    xy = {t: (np.cos(a_), np.sin(a_)) for t, a_ in ang.items()}
    most = max(cnt.values())
    leaders = [SHORT[t] for t in ring if cnt[t] == most]
    p = OnePager(headline=f"The 10 biggest games ran through {len(cnt)} teams; {' and '.join(leaders)} "
                          f"played in {most} of them",
                 subhead="Each line is one of the season's 10 most important games, joining the two teams that "
                         "played it (#1 = biggest; #1-#3 are tied). Dot size = that team's number of top-10 games",
                 source=SRC.replace(f"Meaningful = at least {STAKE:.0f} percentage points of playoff odds at stake "
                                    "at kickoff. ", "Importance = total change in all teams' playoff odds "
                                    "(FiveThirtyEight method). "),
                 theme="modern", layout="hero", marking=False, margin_right=3.6, size=(11, 6.5),
                 alt="Network diagram: teams as circles sized by their number of top-ten games, "
                     "lines for each top-ten game between the two teams.")
    ax = p.panel(0, grid=None)
    ax.set_aspect("equal")
    ax.axis("off")
    for k, r in enumerate(top):
        (x1, y1), (x2, y2) = xy[r["home"]], xy[r["away"]]
        ax.plot([x1, x2], [y1, y2], color=ACCENT if k < 3 else "#7FA3CF", lw=3.2 if k < 3 else 2, zorder=1,
                solid_capstyle="round")
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        ax.text(mx, my, f"#{k + 1}", ha="center", va="center", fontsize=10, fontweight="bold",
                color="#1d1d1f", zorder=4, bbox=dict(fc="white", ec="none", pad=1.2))
        w_, l_ = (r["home"], r["away"]) if r["winner"] == r["home"] else (r["away"], r["home"])
        ax.text(1.12, 0.97 - 0.095 * k, f"#{k + 1}  Wk {r['week']}: {SHORT[w_]} beat {SHORT[l_]}",
                transform=ax.transAxes, fontsize=10.5, fontweight="bold" if k < 3 else "normal",
                color="#1d1d1f", va="top")
    for t in ring:
        x, y = xy[t]
        rad = 0.035 + 0.022 * cnt[t]
        ax.add_patch(Circle((x, y), rad, facecolor=ACCENT, edgecolor="white", lw=1.5, zorder=2))
        lx, ly = 1.0 + rad + 0.06, 0
        tx, ty = x * (1 + rad + 0.08), y * (1 + rad + 0.08)
        ha = "center" if abs(x) < 0.2 else ("left" if x > 0 else "right")
        va = "bottom" if y > 0.5 else ("top" if y < -0.5 else "center")
        ax.text(tx, ty, f"{SHORT[t]}\n{cnt[t]} game{'s' if cnt[t] > 1 else ''}", ha=ha, va=va,
                fontsize=11, fontweight="bold", color="#1d1d1f", zorder=3, linespacing=1.15)
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.45, 1.45)
    p.save(os.path.join(OUT, "fig35_top10_by_team"))
    return cnt


if __name__ == "__main__":
    c = fig34()
    print(fig35())
    for t, v in sorted(c.items(), key=lambda kv: -(kv[1]["W"] + kv[1]["L"] + kv[1]["P"])):
        print(f"{t:<26} W {v['W']:>2} L {v['L']:>2} pending {v['P']}  last wk {v['last']}")
