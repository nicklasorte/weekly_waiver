"""Playoff odds over Sunday, Week 13, for the teams chasing the last two spots.
Reads odds_history.csv (from upd13.py); writes out/fig22_playoff_odds_today_wk13.png."""

import csv
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt


def plt_fmt(pattern):
    """Axis date labels without a leading zero, portable (no %-I)."""
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: mdates.num2date(v).strftime(pattern).lstrip("0"))

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "out", "fig22_playoff_odds_today_wk13.png")
ET = timezone(timedelta(hours=-5))
TEAMS = {  # name: color
    "Unpaid Interns": "#0072B2",
    "Mahomes Cookin": "#D55E00",
    "Hounds of Higgins": "#009E73",
    "The Zorpwave Initiative": "#CC79A7",
}

series = defaultdict(list)
for r in csv.DictReader(open(os.path.join(HERE, "odds_history.csv"))):
    if r["team"] in TEAMS:
        t = datetime.fromisoformat(r["time_utc"].replace("Z", "+00:00")).astimezone(ET).replace(tzinfo=None)
        series[r["team"]].append((t, float(r["p_playoffs_pct"])))

fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200)
for spine in ("top", "right"):
    ax.spines[spine].set_visible(False)
last_t = max(t for s in series.values() for t, _ in s)
ends = []
for name, color in TEAMS.items():
    pts = sorted(series[name])
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=2.4, solid_capstyle="round")
    ax.scatter([xs[-1]], [ys[-1]], color=color, s=28, zorder=3)
    ends.append([ys[-1], name, color, ys[-1]])
# label line ends, nudged apart
ends.sort()
for i in range(1, len(ends)):
    if ends[i][0] - ends[i - 1][0] < 6:
        ends[i][0] = ends[i - 1][0] + 6
for y, name, color, val in ends:
    ax.annotate(f"{name.replace('The ', '')}  {val:.0f}%",
                (last_t, y), xytext=(8, 0), textcoords="offset points", va="center",
                color=color, fontsize=10, fontweight="bold")

for hh, mm, label in [(13, 0, "1 PM kickoffs"), (16, 5, "4 PM kickoffs")]:
    x = last_t.replace(hour=hh, minute=mm, second=0, microsecond=0)
    ax.axvline(x, color="#999", lw=0.8, ls=":")
    ax.text(x, 2, " " + label, ha="left", va="bottom", fontsize=8.5, color="#666")

ax.set_ylim(0, 100)
ax.set_yticks(range(0, 101, 25))
ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
ax.xaxis.set_major_formatter(plt_fmt('%I:%M'))
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
ax.set_xlim(right=last_t + timedelta(minutes=55))
ax.set_ylabel("Chance of making the playoffs")
ax.set_xlabel(f"Sunday, Dec 6 (ET), through {last_t.strftime('%I:%M %p').lstrip('0')}")
part = "afternoon" if last_t.hour < 18 else "evening"
fig.suptitle(f"Two playoff spots, four teams: Week 13 odds through Sunday {part}",
             x=0.06, ha="left", fontsize=14, fontweight="bold")
ax.set_title("Always Call Tails and Fearsome Creatures are locked in. Odds rebuilt every 5 minutes "
             "from ESPN play-by-play and projections.", loc="left", fontsize=9.5, color="#555")
fig.text(0.06, 0.01, "Source: ESPN league API (plays, projections, matchup win odds). "
         "Model: weekly scatter fit to ESPN's matchup win probabilities; tiebreak by points for.",
         fontsize=7.5, color="#777")
fig.tight_layout(rect=(0, 0.03, 1, 0.97))
os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT)
print(OUT)
