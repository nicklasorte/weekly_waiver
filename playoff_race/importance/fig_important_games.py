"""Five ways to show the games that shaped the 2026 NCFOM playoff race, plus a
Darnold watch for the one game still open.

Reads game_importance_2026.csv and team_odds_by_week_2026.csv (from
important_games.py). Writes ../out/fig28..fig33 (png, pdf, svg, alt text).
Headline numbers come from the data, never typed.
"""
import csv
import os
import sys
from math import erf, sqrt

import matplotlib
matplotlib.use("Agg")
import numpy as np

sys.path.insert(0, os.environ.get(
    "DATAVIZ_SCRIPTS",
    "/root/.claude/skills/synced/8fe34e78-4e2f-41c4-ad4f-1934b3a49ad2_af1203e0-6009-4b64-aaf5-d5acde13fb8d/dataviz-resources/scripts"))
from onepager import OnePager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
SHORT = {"Always Call Tails": "Tails", "Fearsome Creatures": "Fearsome", "Mahomes Cookin": "Mahomes",
         "Unpaid Interns": "Interns", "Hounds of Higgins": "Hounds", "The Zorpwave Initiative": "Zorpwave",
         "nondescript humans": "nondescript", "Chancellor's Chumps": "Chumps", "Grim Keeper": "Grim Keeper",
         "Anton's Haircut": "Anton's", "Rather be skiing": "Skiing", "Pro Bowlers": "Pro Bowlers"}
RACE = ["Mahomes Cookin", "Unpaid Interns", "Hounds of Higgins", "The Zorpwave Initiative"]
COLOR = {"Unpaid Interns": "#0072B2", "Mahomes Cookin": "#D55E00",
         "Hounds of Higgins": "#009E73", "The Zorpwave Initiative": "#CC79A7"}
TEXTC = {"Unpaid Interns": "#0072B2", "Mahomes Cookin": "#A8440A",
         "Hounds of Higgins": "#006B4E", "The Zorpwave Initiative": "#9C4579"}
GRAY, DARK, ACCENT = "#B8BEC6", "#4A4F57", "#1F5FA8"
SOURCE = ("Source: ESPN league API, Weeks 1-13. Impact = total change in all 12 teams' playoff odds "
          "from that one result (FiveThirtyEight method), from a 60,000-run season simulation. "
          "Week 13 provisional until Monday night.")


def rows(name):
    return list(csv.DictReader(open(os.path.join(HERE, name))))


imp = rows("game_importance_2026.csv")
for r in imp:
    for k in ("impact_pct_pts", "leverage_pct_pts", "home_before", "home_after", "away_before",
              "away_after", "home_pts", "away_pts", "p_home_win_pregame"):
        r[k] = float(r[k])
    r["week"] = int(r["week"])
done = [r for r in imp if not r["status"].startswith("pending")]
pending = {r["status"].split(":")[1]: r for r in imp if r["status"].startswith("pending")}
top = sorted(done, key=lambda r: -r["impact_pct_pts"])[:10]
TIED = {r["matchup_id"] for r in rows("impact_seed_range_2026.csv") if r["tied_for_first"] == "True"}
N_SEEDS = 8   # seeds in stability.py
odds = rows("team_odds_by_week_2026.csv")


def label(r, scores=True):
    w, l = (r["home"], r["away"]) if r["winner"] == r["home"] else (r["away"], r["home"])
    ws, ls = (r["home_pts"], r["away_pts"]) if r["winner"] == r["home"] else (r["away_pts"], r["home_pts"])
    s = f"Wk {r['week']}: {SHORT[w]} beat {SHORT[l]}"
    return s + (f" {ws:.0f}-{ls:.0f}" if scores else "")


def mover(r):
    """The team in the game whose odds moved most, with before and after."""
    h = (abs(r["home_after"] - r["home_before"]), r["home"], r["home_before"], r["home_after"])
    a = (abs(r["away_after"] - r["away_before"]), r["away"], r["away_before"], r["away_after"])
    return max(h, a)


def page(name, headline, subhead, alt, layout="hero", margin_right=0.6, size=(11, 6.5), source=SOURCE):
    return OnePager(headline=headline, subhead=subhead, source=source, theme="modern", layout=layout,
                    alt=alt, marking=False, margin_right=margin_right, size=size)


def fig28_top10():
    """1. Ranked bars: the ten biggest swings, with the main mover's odds."""
    n_tied = sum(r["matchup_id"] in TIED for r in top)
    p = page("fig28", f"{n_tied} games are tied for the biggest swing in the playoff race, "
             f"each moving about {min(r['impact_pct_pts'] for r in top if r['matchup_id'] in TIED):.0f} points of odds",
             "The 10 games that changed the playoff picture most. Impact = sum of every team's change in playoff odds, "
             f"percentage points. Blue = tied for first across {N_SEEDS} simulation runs",
             "Horizontal bar chart ranking the ten regular-season games with the largest total change in playoff odds.",
             margin_right=0.4)
    ax = p.panel(0, grid="x")
    ys = np.arange(len(top))[::-1]
    vals = [r["impact_pct_pts"] for r in top]
    ax.barh(ys, vals, color=[ACCENT if r["matchup_id"] in TIED else GRAY for r in top], height=0.68)
    ax.set_yticks(ys, [label(r) for r in top], fontsize=9.5)
    for y, r in zip(ys, top):
        _, team, b, a = mover(r)
        ax.text(r["impact_pct_pts"] + 1, y, f"{SHORT[team]} {b:.0f}% → {a:.0f}%",
                va="center", ha="left", fontsize=9, color=DARK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(vals) * 1.32)
    ax.set_xlabel("Impact on the playoff race (percentage points of odds, all teams)")
    p.save(os.path.join(OUT, "fig28_top10_games"))


def fig29_timeline():
    """2. Season timeline: every game as a dot; the top 10 labeled."""
    by_week = {}
    for r in done:
        by_week.setdefault(r["week"], []).append(r["impact_pct_pts"])
    n_late = sum(r["week"] >= 9 for r in top)
    p = page("fig29", ("All 10" if n_late == 10 else f"{n_late} of the 10") + " games that mattered most came in Weeks 9-13, as the race tightened",
             "Every regular-season game, by week. Height = impact on all teams' playoff odds, percentage points. Top 10 numbered",
             "Dot plot of all regular-season games by week with impact on the vertical axis; the ten largest are numbered.",
             margin_right=4.3)
    ax = p.panel(0)
    topids = {r["matchup_id"] for r in top}
    rng = np.random.default_rng(1)
    for r in done:
        x = r["week"] + rng.uniform(-0.18, 0.18)
        r["_x"] = x
        ax.scatter(x, r["impact_pct_pts"], s=130 if r["matchup_id"] in topids else 24,
                   color=ACCENT if r["matchup_id"] in topids else GRAY, zorder=3, edgecolor="white", lw=0.6)
    ax.plot(sorted(by_week), [np.mean(by_week[w]) for w in sorted(by_week)], color=DARK, lw=1.4, zorder=2)
    ax.text(3.2, np.mean(by_week[3]) + 4, "Weekly average", color=DARK, fontsize=9)
    ax.axvspan(8.5, 13.6, color="#EAF1FA", zorder=0, lw=0)
    ax.text(10.6, max(r["impact_pct_pts"] for r in done) * 1.1, "Weeks 9-13", fontsize=10,
            fontweight="bold", color=ACCENT, va="top")
    first_wk13 = True
    for k, r in enumerate(top):
        off = (-10, 0)
        ha, va = "right", "center"
        if r["week"] == 13:
            off, ha, va = ((0, 9), "center", "bottom") if first_wk13 else ((0, -9), "center", "top")
            first_wk13 = False
        ax.annotate(str(k + 1), (r["_x"], r["impact_pct_pts"]), xytext=off, textcoords="offset points",
                    ha=ha, va=va, fontsize=12, fontweight="bold", color=ACCENT)
        y = 1.0 - 0.1 * k
        ax.text(1.03, y, f"{k + 1}", transform=ax.transAxes, fontsize=13, fontweight="bold",
                color=ACCENT, va="top")
        ax.text(1.088, y, label(r).replace(": ", "  "), transform=ax.transAxes,
                fontsize=12, fontweight="bold", color="#1d1d1f", va="top")
    ax.set_xticks(range(1, 14))
    ax.set_xlim(0.4, 13.6)
    ax.set_ylim(0, max(r["impact_pct_pts"] for r in done) * 1.12)
    ax.set_xlabel("Week")
    ax.set_ylabel("Impact (percentage points)")
    p.save(os.path.join(OUT, "fig29_impact_timeline"))


def fig30_paths():
    """3. Small multiples: each contender's odds path, with its top-10 games marked."""
    p = page("fig30", "Four teams, two seats: where each contender's season turned",
             "Playoff odds at the start of each week, %. Numbered dots = that team's games in the top 10 (#1 = biggest), placed at the odds after the game",
             "Four small line charts, one per contending team, showing playoff odds by week with key games marked.",
             layout="grid2x2")
    weeks = list(range(1, 14))
    for i, team in enumerate(RACE):
        ax = p.panel(i, title=SHORT[team], grid="y")
        ys = [100 * float(o["p_playoffs"]) for w in weeks for o in odds if int(o["week_start"]) == w and o["team"] == team]
        # After Week 13: Interns' result is still open, so show the range.
        a = pending["home_wins"]
        b = pending["away_wins"]
        fin = {"home": (a["home_after"] if team == a["home"] else None)}
        x = weeks
        ax.step(x, ys, where="post", color=COLOR[team], lw=2)
        lab = []
        mine = [r for r in sorted(top, key=lambda r: r["week"]) if team in (r["home"], r["away"])]
        for n_, r in enumerate(mine):
            if True:
                bf = r["home_before"] if team == r["home"] else r["away_before"]
                af = r["home_after"] if team == r["home"] else r["away_after"]
                ax.plot([r["week"] + 0.5, r["week"] + 0.5], [bf, af], color=COLOR[team], lw=1, ls=":")
                ax.scatter([r["week"] + 0.5], [af], color=COLOR[team], s=30, zorder=4)
                opp = r["away"] if team == r["home"] else r["home"]
                won = r["winner"] == team
                rank = top.index(r) + 1
                lab.append(f"#{rank} Wk {r['week']} {'W' if won else 'L'} vs {SHORT[opp]}")
                ax.annotate(f"#{rank}", (r["week"] + 0.5, af), xytext=(0, 6 if af >= bf else -6),
                            textcoords="offset points", ha="center", va="bottom" if af >= bf else "top",
                            fontsize=8, fontweight="bold", color=TEXTC[team])
        ax.text(0.02, 0.97, "\n".join(lab), transform=ax.transAxes, va="top", fontsize=8, color=TEXTC[team],
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=1.5), zorder=5)
        ax.set_ylim(-4, 108)
        ax.set_xlim(0.8, 14)
        ax.set_xticks([1, 4, 7, 10, 13])
        ax.set_yticks([0, 50, 100])
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        del fin, a, b
    p.save(os.path.join(OUT, "fig30_contender_paths"))


def fig31_heatmap():
    """4. Heat map: each team's odds change from its own game, by week."""
    teams = sorted({r["home"] for r in done} | {r["away"] for r in done},
                   key=lambda t: -max(abs(r["home_after"] - r["home_before"]) if r["home"] == t else
                                      abs(r["away_after"] - r["away_before"]) for r in done if t in (r["home"], r["away"])))
    M = np.full((len(teams), 13), np.nan)
    for r in done:
        M[teams.index(r["home"]), r["week"] - 1] = r["home_after"] - r["home_before"]
        M[teams.index(r["away"]), r["week"] - 1] = r["away_after"] - r["away_before"]
    i, j = np.unravel_index(np.nanargmax(np.abs(M)), M.shape)
    p = page("fig31", f"Every team's season in one grid: the biggest single-game swing was "
             f"{SHORT[teams[i]]} in Week {j + 1} ({M[i, j]:+.0f} points)",
             "Change in each team's own playoff odds from its game that week, percentage points. Blue = helped, red = hurt. Blank = Interns vs Grim Keeper, decided Monday night",
             "Heat map of teams by week, colored by the change in each team's playoff odds from its own game.",
             margin_right=0.5)
    ax = p.panel(0, grid=None)
    lim = 50
    im = ax.imshow(M, cmap=p.theme.diverging_cmap(), vmin=-lim, vmax=lim, aspect="auto")
    for a in range(M.shape[0]):
        for b in range(M.shape[1]):
            v = M[a, b]
            if abs(v) >= 10:
                ax.text(b, a, f"{v:+.0f}", ha="center", va="center", fontsize=8,
                        color="#1d1d1f")
    ax.set_yticks(range(len(teams)), [SHORT[t] for t in teams])
    ax.set_xticks(range(13), [str(w) for w in range(1, 14)])
    ax.set_xlabel("Week (numbers shown where the swing is 10 points or more)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = p.fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.set_ticks([-50, -25, 0, 25, 50])
    cb.outline.set_visible(False)
    p.save(os.path.join(OUT, "fig31_swing_heatmap"))


def fig32_dumbbell():
    """5. Before and after: winner and loser odds for each top-10 game."""
    p = page("fig32", "Winners up, losers down: what each of the 10 biggest games did to both teams",
             "Playoff odds before and after each game, %. Arrows run from before to after; blue = winner, gray = loser",
             "Arrow chart showing each top-ten game's effect on the winner's and loser's playoff odds.",
             margin_right=0.4)
    ax = p.panel(0, grid="x")
    for k, r in enumerate(top):
        y = len(top) - 1 - k
        for side in ("home", "away"):
            team = r[side]
            b, a = r[f"{side}_before"], r[f"{side}_after"]
            won = r["winner"] == team
            c = ACCENT if won else "#7A8089"
            ax.annotate("", (a, y), (b, y), arrowprops=dict(arrowstyle="-|>", color=c, lw=2, shrinkA=0, shrinkB=0))
            ax.scatter([b], [y], color=c, s=14, zorder=3)
            ax.text(a + (1.2 if a >= b else -1.2), y + 0.22, SHORT[team], fontsize=8.5,
                    ha="left" if a >= b else "right", color=c if won else DARK)
        ax.text(-12, y, f"Wk {r['week']}", ha="right", va="center", fontsize=9, color=DARK)
    ax.set_yticks([])
    ax.set_xlim(-20, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.set_xlabel("Chance of making the playoffs")
    p.save(os.path.join(OUT, "fig32_before_after"))


def fig33_darnold(need, p_espn, proj):
    """6. Darnold watch: the last open seat comes down to one QB."""
    sd = (proj - need) / (sqrt(2) * _erfinv(2 * p_espn - 1))
    hw, aw = pending["home_wins"], pending["away_wins"]
    p = page("fig33", f"It comes down to Sam Darnold: {need:.2f} points or more Monday night and the Interns are in",
             "Unpaid Interns trail Grim Keeper 85.40 to 96.50 with only Darnold left (SEA vs DAL, 8:15 PM ET). "
             "Darnold's likely points, spread set to ESPN's win probability",
             "Bell curve of Sam Darnold's likely fantasy points with the threshold that decides the last playoff seat.",
             layout="hero-right2", margin_right=0.4,
             source="Source: ESPN league API, Mon Dec 7, 2026, 6:24 AM ET (scores, Darnold projection, 81% win probability). "
                    "Bell curve: normal, mean = ESPN projection, spread set so the chance of beating the line matches ESPN. "
                    "An exact tie goes to ESPN's slot-points tiebreak.")
    ax = p.panel(0, grid=None)
    x = np.linspace(0, 40, 400)
    y = np.exp(-0.5 * ((x - proj) / sd) ** 2)
    ax.fill_between(x, y, where=x < need, color="#009E73", alpha=0.35, lw=0)
    ax.fill_between(x, y, where=x >= need, color="#0072B2", alpha=0.35, lw=0)
    ax.plot(x, y, color=DARK, lw=1.4)
    ax.axvline(need, color="#1d1d1f", lw=1.2)
    ax.text(need - 0.4, 1.06, f"{need:.2f} points", fontsize=9.5, fontweight="bold", ha="right")
    ax.text(need - 1, 0.32, f"Hounds in\n{100 * (1 - p_espn):.0f}%", ha="right", fontsize=11,
            fontweight="bold", color=TEXTC["Hounds of Higgins"])
    ax.text(proj + 1.5, 0.5, f"Interns in\n{100 * p_espn:.0f}%", ha="left", fontsize=11,
            fontweight="bold", color=TEXTC["Unpaid Interns"])
    ax.text(proj, 1.03, f"ESPN projection {proj:.1f}", ha="center", fontsize=8.5, color=DARK)
    ax.set_yticks([])
    ax.set_ylim(0, 1.15)
    ax.set_xlim(0, 40)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Darnold's fantasy points Monday night")
    for i, (title, seeds, c) in enumerate([
            ("If Darnold gets there", ["Tails 11-2", "Fearsome 9-4", "Interns 8-5", "Mahomes 7-6"], "Unpaid Interns"),
            ("If he falls short", ["Tails 11-2", "Fearsome 9-4", "Mahomes 7-6", "Hounds 7-6"], "Hounds of Higgins")]):
        a2 = p.panel(i + 1, title=title, grid=None)
        a2.axis("off")
        for k, s in enumerate(seeds):
            a2.text(0.02, 0.86 - 0.2 * k, f"{k + 1}  {s}", fontsize=11,
                    fontweight="bold" if s.split()[0] in ("Interns", "Hounds") else "normal",
                    color=TEXTC[c] if s.split()[0] in ("Interns", "Hounds") else "#1d1d1f", transform=a2.transAxes)
        a2.text(0.02, 0.02, f"Semis: {seeds[0].split()[0]} v {seeds[3].split()[0]}, "
                f"{seeds[1].split()[0]} v {seeds[2].split()[0]}", fontsize=9, color=DARK, transform=a2.transAxes)
    del hw, aw
    p.save(os.path.join(OUT, "fig33_darnold_watch"))


def _erfinv(y):
    lo, hi = -6.0, 6.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if erf(mid) < y:
            lo = mid
        else:
            hi = mid
    return mid


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig28_top10()
    fig29_timeline()
    fig30_paths()
    fig31_heatmap()
    fig32_dumbbell()
    import json
    wp = json.load(open(os.path.join(HERE, "espn_winprob_2026-12-07T1124Z.json")))["matchups"]["10v5"]
    fig33_darnold(need=round(wp["away_live"] - wp["home_live"] + 0.01, 2), p_espn=wp["home_win_prob"],
                  proj=wp["remaining"]["Sam Darnold"])
