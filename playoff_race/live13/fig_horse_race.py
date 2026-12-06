"""Five ways to show the Week 13 playoff race as a horse race over time.

Reads odds_history.csv (from upd13.py) and the latest snapshot (for plays).
Writes out/fig23..fig27_*.png (+ pdf, svg, alt text) using the dataviz-resources
toolkit (onepager.py), whose folder is given by DATAVIZ_SCRIPTS or the default path.

Headline numbers are computed here from the data, never typed.
"""

import csv
import glob
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import numpy as np

sys.path.insert(0, os.environ.get(
    "DATAVIZ_SCRIPTS",
    "/root/.claude/skills/synced/8fe34e78-4e2f-41c4-ad4f-1934b3a49ad2_af1203e0-6009-4b64-aaf5-d5acde13fb8d/dataviz-resources/scripts"))
from onepager import OnePager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
ET = timezone(timedelta(hours=-5))
FOCUS = "Hounds of Higgins"
RACE = ["Unpaid Interns", "Mahomes Cookin", "Hounds of Higgins", "The Zorpwave Initiative"]
SHORTN = {"Unpaid Interns": "Interns", "Mahomes Cookin": "Mahomes", "Hounds of Higgins": "Hounds",
          "The Zorpwave Initiative": "Zorpwave"}
SOURCE = ("Source: ESPN league API play-by-play and live projections; model simulation "
          "(upd13.py), tiebreak by points for. Through {t} ET, Sun Dec 6, 2026.")


def load():
    s = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(HERE, "odds_history.csv"))):
        t = datetime.fromisoformat(r["time_utc"].replace("Z", "+00:00")).astimezone(ET).replace(tzinfo=None)
        s[r["team"]].append((t, float(r["p_playoffs_pct"]), float(r["score_so_far"]), float(r["proj_final"])))
    for k in s:
        s[k].sort()
    times = [p[0] for p in s[RACE[0]]]
    odds = {k: np.array([p[1] for p in s[k]]) for k in RACE}
    for k in RACE:
        assert len(odds[k]) == len(times), k
    return times, odds, s


def fmt_time(ax):
    ax.xaxis.set_major_locator(mdates.HourLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%-I %p"))


def page(name, headline, subhead, alt, t_last, layout="hero", margin_right=1.4):
    return OnePager(headline=headline, subhead=subhead, source=SOURCE.format(t=f"{t_last:%-I:%M %p}"),
                    theme="modern", layout=layout, alt=alt, marking=False, margin_right=margin_right,
                    size=(11, 6.5))


def fig23_lines(times, odds):
    """1. Classic race lines: gray field, Hounds in the accent."""
    t_last = times[-1]
    start, end = odds[FOCUS][0], odds[FOCUS][-1]
    lo_i = int(np.argmin(odds[FOCUS]))
    p = page("fig23", f"The Hounds started at {start:.0f}% and are at {end:.0f}%, after bottoming at "
             f"{odds[FOCUS][lo_i]:.0f}% at {times[lo_i]:%-I:%M}",
             "Chance of making the playoffs, %, every 5 minutes",
             "Line chart of playoff odds over Sunday afternoon for four teams; the Hounds line is highlighted.",
             t_last)
    ax = p.panel(0)
    ax.set_ylim(0, 100)
    fmt_time(ax)
    p.lines(ax, times, {SHORTN[k]: odds[k] for k in RACE}, highlight=SHORTN[FOCUS], fmt="{:.0f}%")
    p.save(os.path.join(OUT, "fig23_race_lines"), quiet=False)


def fig24_seats(times, odds):
    """2. Two seats, stacked: each team's share of the two open playoff seats."""
    t_last = times[-1]
    total = sum(odds[k] for k in RACE) / 100
    other = np.clip(2 - total, 0, None)
    leader = max(RACE, key=lambda k: odds[k][-1])
    p = page("fig24", f"Of the two open seats, {SHORTN[leader]} now holds {odds[leader][-1] / 100:.2f} "
             f"and the Hounds {odds[FOCUS][-1] / 100:.2f}",
             "Expected playoff seats held, stacked to the 2 open seats (seeds 3 and 4)",
             "Stacked area chart of each team's expected share of the two open playoff seats over time.",
             t_last, margin_right=1.6)
    ax = p.panel(0)
    order = [k for k in RACE if k != FOCUS] + [FOCUS]
    shades = ["#d9d9d9", "#bdbdbd", "#a0a0a0"]
    cols = {k: shades[i] for i, k in enumerate([k for k in RACE if k != FOCUS])}
    cols[FOCUS] = p.theme.accent
    ys = [odds[FOCUS] / 100] + [odds[k] / 100 for k in order[:-1]] + [other]
    names = [FOCUS] + order[:-1] + ["Others"]
    colors = [cols[FOCUS]] + [cols[k] for k in order[:-1]] + ["#efefef"]
    ax.stackplot(times, *ys, colors=colors, edgecolor="white", linewidth=0.6)
    ax.set_ylim(0, 2)
    ax.set_yticks([0, 0.5, 1, 1.5, 2])
    fmt_time(ax)
    cum = 0
    for y, n in zip(ys, names):
        mid = cum + y[-1] / 2
        cum += y[-1]
        if y[-1] > 0.06:
            ax.annotate(f"{SHORTN.get(n, n)}  {y[-1]:.2f}", (times[-1], mid), xytext=(7, 0),
                        textcoords="offset points", va="center", fontsize=p.theme.label_pt,
                        fontweight="bold" if n == FOCUS else "normal",
                        color=p.theme.accent if n == FOCUS else p.theme.text, annotation_clip=False)
    p.save(os.path.join(OUT, "fig24_two_seats_stacked"), quiet=False)


def fig25_running_order(times, odds):
    """3. Running order: rank by playoff odds over time (bump chart). Top two = in the seats."""
    t_last = times[-1]
    M = np.vstack([odds[k] for k in RACE])
    ranks = (-M).argsort(axis=0).argsort(axis=0) + 1
    fi = RACE.index(FOCUS)
    in_seat = (ranks[fi] <= 2).mean() * 100
    p = page("fig25", f"The Hounds ran in a playoff seat (top 2 of 4) for {in_seat:.0f}% of the afternoon",
             "Running order by playoff odds; positions 1 and 2 would take seeds 3 and 4",
             "Bump chart of each team's rank by playoff odds over time; the Hounds are highlighted.", t_last)
    ax = p.panel(0, grid=None)
    ax.axhspan(0.5, 2.5, color=p.theme.panel, zorder=0)
    ax.text(times[0], 0.62, "In the seats", fontsize=p.theme.label_pt, color=p.theme.text, va="top")
    for i, k in enumerate(RACE):
        hi = k == FOCUS
        ax.plot(times, ranks[i], drawstyle="steps-post", lw=3 if hi else 1.6,
                color=p.theme.accent if hi else p.theme.context, zorder=3 if hi else 2)
        ax.annotate(f"{SHORTN[k]}  {odds[k][-1]:.0f}%", (times[-1], ranks[i][-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=p.theme.label_pt,
                    fontweight="bold" if hi else "normal",
                    color=p.theme.accent if hi else p.theme.text, annotation_clip=False)
    ax.set_ylim(4.5, 0.5)
    ax.set_yticks([1, 2, 3, 4], labels=["1st", "2nd", "3rd", "4th"])
    fmt_time(ax)
    p.save(os.path.join(OUT, "fig25_running_order"), quiet=False)


def fig26_track(times, odds):
    """4. The track: one lane per team, a dot at the current odds, a trail of the last hour."""
    t_last = times[-1]
    p = page("fig26", f"On the track: {SHORTN[max(RACE, key=lambda k: odds[k][-1])]} leads the field "
             f"at {max(odds[k][-1] for k in RACE):.0f}%; the Hounds are at {odds[FOCUS][-1]:.0f}%",
             "Playoff odds, %. Dot = now; faded trail = the last 60 minutes; ring = 1 PM kickoff",
             "Dot plot with one horizontal lane per team showing current playoff odds, a trail for the last hour, "
             "and the 1 PM starting point.", t_last, margin_right=0.4)
    ax = p.panel(0, grid="x")
    order = sorted(RACE, key=lambda k: odds[k][-1])
    n_trail = 12
    for lane, k in enumerate(order):
        hi = k == FOCUS
        c = p.theme.accent if hi else p.theme.muted
        ax.plot([0, 100], [lane, lane], color=p.theme.grid, lw=6, solid_capstyle="round", zorder=1)
        tr = odds[k][-n_trail:]
        ax.scatter(tr[:-1], [lane] * (len(tr) - 1), s=18, color=c,
                   alpha=np.linspace(0.12, 0.5, len(tr) - 1), zorder=2)
        ax.scatter([odds[k][0]], [lane], s=70, facecolor="none", edgecolor=c, lw=1.4, zorder=2)
        ax.scatter([odds[k][-1]], [lane], s=150, color=c, zorder=3)
        ax.text(odds[k][-1], lane + 0.32, f"{odds[k][-1]:.0f}%", ha="center", va="bottom",
                fontsize=p.theme.label_pt, fontweight="bold" if hi else "normal",
                color=p.theme.accent if hi else p.theme.text)
    ax.set_yticks(range(len(order)), labels=[SHORTN[k] for k in order])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.axvline(100, color=p.theme.text, lw=1.2, ls=(0, (4, 3)))
    ax.text(100, len(order) - 0.35, "Clinched ", ha="right", va="top", fontsize=p.theme.label_pt,
            color=p.theme.text)
    p.save(os.path.join(OUT, "fig26_race_track"), quiet=False)


def fig27_swings(times, odds):
    """5. What moved the Hounds: change in odds each 5 minutes, with the biggest plays named."""
    t_last = times[-1]
    snaps = [p for p in sorted(glob.glob(os.path.join(HERE, "snapshots", "*.json")))]
    snap = [json.load(open(x)) for x in snaps]
    snap = [x for x in snap if "plays" in x][-1]
    name = {(r["team_id"], r["player_id"]): (r["player"], r["team"]) for r in snap["rows"]}
    relevant = {11, 2, 10, 5, 6, 12}  # matchups that bear on the Hounds
    d = np.diff(odds[FOCUS])
    tms = times[1:]
    # attribute each window to its biggest single play among the relevant teams
    plays = [(datetime.fromtimestamp(w / 1000, ET).replace(tzinfo=None), t, pid, pts)
             for t, pid, pts, w, g in snap["plays"] if t in relevant]
    labels = {}
    for i in np.argsort(-np.abs(d))[:5]:
        a, b = times[i], times[i + 1]
        win = [x for x in plays if a < x[0] <= b]
        if win:
            _, t, pid, pts = max(win, key=lambda x: abs(x[3]))
            pl, tm = name.get((t, pid), ("?", "?"))
            labels[i] = f"{pl.split()[-1]} {pts:+.1f} ({SHORTN.get(tm, tm.split()[0])})"
    big = int(np.argmax(np.abs(d)))
    p = page("fig27", f"The Hounds' biggest 5-minute swing was {d[big]:+.0f} points of playoff odds "
             f"at {tms[big]:%-I:%M}",
             "Change in the Hounds' playoff odds per 5 minutes, percentage points; labels name the biggest "
             "play in the window",
             "Bar chart of 5-minute changes in the Hounds' playoff odds, with the five biggest swings labeled by play.",
             t_last, margin_right=0.4)
    ax = p.panel(0)
    cols = [p.theme.accent if v >= 0 else p.theme.context for v in d]
    ax.bar(tms, d, width=timedelta(minutes=4), color=cols, zorder=2)
    ax.axhline(0, color=p.theme.text, lw=0.8)
    lim = max(abs(d).max() * 1.35, 5)
    ax.set_ylim(-lim, lim)
    for j, (i, txt) in enumerate(sorted(labels.items())):
        off = 6 + 13 * (j % 2)  # stagger neighbors so labels don't collide
        ax.annotate(txt, (tms[i], d[i]), xytext=(0, off if d[i] >= 0 else -off), textcoords="offset points",
                    ha="center", va="bottom" if d[i] >= 0 else "top", fontsize=p.theme.min_pt + 0.5,
                    color=p.theme.text)
    fmt_time(ax)
    p.save(os.path.join(OUT, "fig27_hounds_swings"), quiet=False)


if __name__ == "__main__":
    times, odds, _ = load()
    fig23_lines(times, odds)
    fig24_seats(times, odds)
    fig25_running_order(times, odds)
    fig26_track(times, odds)
    fig27_swings(times, odds)
