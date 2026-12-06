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


def plt_fmt(pattern):
    """Axis date labels without a leading zero, portable (no %-I)."""
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: mdates.num2date(v).strftime(pattern).lstrip("0"))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out")
ET = timezone(timedelta(hours=-5))
RACE = ["Unpaid Interns", "Mahomes Cookin", "Hounds of Higgins", "The Zorpwave Initiative"]
SHORTN = {"Unpaid Interns": "Interns", "Mahomes Cookin": "Mahomes", "Hounds of Higgins": "Hounds",
          "The Zorpwave Initiative": "Zorpwave"}
# One fixed, color-blind-safe color per team (Okabe-Ito), the same in every figure.
COLOR = {"Unpaid Interns": "#0072B2", "Mahomes Cookin": "#D55E00",
         "Hounds of Higgins": "#009E73", "The Zorpwave Initiative": "#CC79A7"}
# Darker shades of the same hues for text, so labels pass 4.5:1 contrast on white.
TEXTC = {"Unpaid Interns": "#0072B2", "Mahomes Cookin": "#A8440A",
         "Hounds of Higgins": "#006B4E", "The Zorpwave Initiative": "#9C4579"}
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
    ax.xaxis.set_major_formatter(plt_fmt('%I %p'))


def page(name, headline, subhead, alt, t_last, layout="hero", margin_right=1.4):
    return OnePager(headline=headline, subhead=subhead, source=SOURCE.format(t=f"{t_last.strftime('%I:%M %p').lstrip('0')}"),
                    theme="modern", layout=layout, alt=alt, marking=False, margin_right=margin_right,
                    size=(11, 6.5))


def end_labels(p, ax, times, vals, fmt="{:.0f}%"):
    """Direct labels at line ends, nudged apart, in each team's color."""
    ends = sorted([[vals[k][-1], k] for k in RACE])
    for i in range(1, len(ends)):
        if ends[i][0] - ends[i - 1][0] < 5:
            ends[i][0] = ends[i - 1][0] + 5
    for y, k in ends:
        ax.annotate(f"{SHORTN[k]}  " + fmt.format(vals[k][-1]), (times[-1], y), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=p.theme.label_pt,
                    fontweight="bold", color=TEXTC[k], annotation_clip=False)


def seat_holders(odds):
    """The two teams with the highest odds now (would take seeds 3 and 4)."""
    return sorted(RACE, key=lambda k: -odds[k][-1])[:2]


def fig23_lines(times, odds):
    """1. Race lines: one color per team, labeled at the line ends."""
    t_last = times[-1]
    a, b = seat_holders(odds)
    p = page("fig23", f"{SHORTN[a]} ({odds[a][-1]:.0f}%) and {SHORTN[b]} ({odds[b][-1]:.0f}%) hold the two open "
             f"seats as the 4 PM games start",
             "Chance of making the playoffs, %, every 5 minutes",
             "Line chart of playoff odds over Sunday afternoon for the four teams chasing the last two playoff seats.",
             t_last)
    ax = p.panel(0)
    ax.set_ylim(0, 100)
    fmt_time(ax)
    for k in RACE:
        ax.plot(times, odds[k], color=COLOR[k], lw=2.4, solid_capstyle="round")
    end_labels(p, ax, times, odds)
    p.save(os.path.join(OUT, "fig23_race_lines"), quiet=False)


def fig24_seats(times, odds):
    """2. Two seats, stacked: each team's expected share of the two open seats."""
    t_last = times[-1]
    total = sum(odds[k] for k in RACE) / 100
    other = np.clip(2 - total, 0, None)
    a, b = seat_holders(odds)
    p = page("fig24", f"Of the two open seats, {SHORTN[a]} holds {odds[a][-1] / 100:.2f} and "
             f"{SHORTN[b]} {odds[b][-1] / 100:.2f}; the other teams split the rest",
             "Expected playoff seats held, stacked to the 2 open seats (seeds 3 and 4)",
             "Stacked area chart of each team's expected share of the two open playoff seats over time.",
             t_last, margin_right=1.6)
    ax = p.panel(0)
    ys = [odds[k] / 100 for k in RACE] + [other]
    names = RACE + ["Others"]
    ax.stackplot(times, *ys, colors=[COLOR[k] for k in RACE] + ["#d0d0d0"], edgecolor="white", linewidth=0.6)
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
                        fontweight="bold", color=TEXTC.get(n, p.theme.text), annotation_clip=False)
    p.save(os.path.join(OUT, "fig24_two_seats_stacked"), quiet=False)


def fig25_running_order(times, odds):
    """3. Running order: rank by playoff odds over time (bump chart). Top two = in the seats."""
    t_last = times[-1]
    M = np.vstack([odds[k] for k in RACE])
    ranks = (-M).argsort(axis=0, kind="stable").argsort(axis=0) + 1
    changes = int(((ranks[:, 1:] <= 2) != (ranks[:, :-1] <= 2)).any(axis=0).sum())
    share = {k: (ranks[i] <= 2).mean() * 100 for i, k in enumerate(RACE)}
    top = max(RACE, key=lambda k: share[k])
    p = page("fig25", f"The two seats changed hands {changes} times; {SHORTN[top]} held one for "
             f"{share[top]:.0f}% of the afternoon",
             "Running order by playoff odds; positions 1 and 2 would take seeds 3 and 4",
             "Bump chart of each team's rank by playoff odds over time.", t_last)
    ax = p.panel(0, grid=None)
    ax.axhspan(0.5, 2.5, color=p.theme.panel, zorder=0)
    ax.text(times[0], 0.62, "In the seats", fontsize=p.theme.label_pt, color=p.theme.text, va="top")
    for i, k in enumerate(RACE):
        ax.plot(times, ranks[i] + (i - 1.5) * 0.04, drawstyle="steps-post", lw=2.4, color=COLOR[k], zorder=3)
        ax.annotate(f"{SHORTN[k]}  {odds[k][-1]:.0f}%", (times[-1], ranks[i][-1]), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=p.theme.label_pt,
                    fontweight="bold", color=TEXTC[k], annotation_clip=False)
    ax.set_ylim(4.5, 0.5)
    ax.set_yticks([1, 2, 3, 4], labels=["1st", "2nd", "3rd", "4th"])
    fmt_time(ax)
    p.save(os.path.join(OUT, "fig25_running_order"), quiet=False)


def fig26_track(times, odds):
    """4. The track: one lane per team, a dot at the current odds, a trail of the last hour."""
    t_last = times[-1]
    lead = max(RACE, key=lambda k: odds[k][-1])
    gain = {k: odds[k][-1] - odds[k][0] for k in RACE}
    mover = max(RACE, key=lambda k: abs(gain[k]))
    p = page("fig26", f"On the track: {SHORTN[lead]} leads at {odds[lead][-1]:.0f}%; {SHORTN[mover]} moved most "
             f"since 12:45, {gain[mover]:+.0f} points",
             "Playoff odds, %. Dot = now; faded trail = the last 60 minutes; ring = 12:45 PM",
             "Dot plot with one horizontal lane per team showing current playoff odds, a trail for the last hour, "
             "and the 12:45 PM starting point.", t_last, margin_right=0.4)
    ax = p.panel(0, grid="x")
    order = sorted(RACE, key=lambda k: odds[k][-1])
    n_trail = 12
    for lane, k in enumerate(order):
        c = COLOR[k]
        ax.plot([0, 100], [lane, lane], color=p.theme.grid, lw=6, solid_capstyle="round", zorder=1)
        tr = odds[k][-n_trail:]
        ax.scatter(tr[:-1], [lane] * (len(tr) - 1), s=18, color=c,
                   alpha=np.linspace(0.12, 0.5, len(tr) - 1), zorder=2)
        ax.scatter([odds[k][0]], [lane], s=70, facecolor="none", edgecolor=c, lw=1.4, zorder=2)
        ax.scatter([odds[k][-1]], [lane], s=150, color=c, zorder=3)
        ax.text(odds[k][-1], lane + 0.32, f"{odds[k][-1]:.0f}%", ha="center", va="bottom",
                fontsize=p.theme.label_pt, fontweight="bold", color=TEXTC[k])
    ax.set_yticks(range(len(order)), labels=[SHORTN[k] for k in order])
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(order) - 0.3)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
    ax.axvline(100, color=p.theme.text, lw=1.2, ls=(0, (4, 3)))
    ax.text(100, len(order) - 0.35, "Clinched ", ha="right", va="top", fontsize=p.theme.label_pt,
            color=p.theme.text)
    p.save(os.path.join(OUT, "fig26_race_track"), quiet=False)


def fig27_swings(times, odds):
    """5. What moved the odds: each team's change per 5 minutes, same scale, biggest play named."""
    t_last = times[-1]
    snap = [json.load(open(x)) for x in sorted(glob.glob(os.path.join(HERE, "snapshots", "*.json")))]
    snap = [x for x in snap if "plays" in x][-1]
    name = {(r["team_id"], r["player_id"]): (r["player"], r["team"]) for r in snap["rows"]}
    plays = [(datetime.fromtimestamp(w / 1000, ET).replace(tzinfo=None), t, pid, pts)
             for t, pid, pts, w, g in snap["plays"]]
    tms = times[1:]
    d = {k: np.diff(odds[k]) for k in RACE}
    big_k = max(RACE, key=lambda k: np.abs(d[k]).max())
    bi = int(np.argmax(np.abs(d[big_k])))
    lim = max(max(np.abs(v).max() for v in d.values()) * 1.45, 5)
    poss = SHORTN[big_k] + ("'" if SHORTN[big_k].endswith("s") else "'s")
    p = OnePager(headline=f"The biggest 5-minute swing was {poss} {d[big_k][bi]:+.0f} points at "
                 f"{tms[bi].strftime('%I:%M').lstrip('0')}",
                 subhead="Change in playoff odds per 5 minutes, percentage points; label = biggest fantasy play "
                 "in that team's largest window",
                 source=SOURCE.format(t=f"{t_last.strftime('%I:%M %p').lstrip('0')}"), theme="modern", layout="grid2x2",
                 alt="Four small bar charts, one per team, of 5-minute changes in playoff odds on a shared scale.",
                 marking=False, size=(11, 7.5))
    for i, k in enumerate(RACE):
        ax = p.panel(i, title=SHORTN[k])
        ax.bar(tms, d[k], width=timedelta(minutes=4), color=COLOR[k], zorder=2)
        ax.axhline(0, color=p.theme.text, lw=0.8)
        ax.set_ylim(-lim, lim)
        fmt_time(ax)
        j = int(np.argmax(np.abs(d[k])))
        win = [x for x in plays if times[j] < x[0] <= times[j + 1]]
        if win:
            _, t, pid, pts = max(win, key=lambda x: abs(x[3]))
            pl, tm = name.get((t, pid), ("?", "?"))
            tshort = SHORTN.get(tm, SHORTN.get("The " + tm, tm.split()[0]))
            ax.annotate(f"{pl.split()[-1]} {pts:+.1f} ({tshort})", (tms[j], d[k][j]),
                        xytext=(0, 6 if d[k][j] >= 0 else -6), textcoords="offset points", ha="center",
                        va="bottom" if d[k][j] >= 0 else "top", fontsize=p.theme.min_pt + 0.5, color=p.theme.text)
    p.save(os.path.join(OUT, "fig27_swings_by_team"), quiet=False)


if __name__ == "__main__":
    times, odds, _ = load()
    fig23_lines(times, odds)
    fig24_seats(times, odds)
    fig25_running_order(times, odds)
    fig26_track(times, odds)
    fig27_swings(times, odds)
