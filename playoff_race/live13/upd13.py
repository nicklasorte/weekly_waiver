"""Live Week 13 playoff odds for the last two NCFOM playoff spots.

Reads every snapshot in snapshots/*.json (pulled from the ESPN league API and
NFL scoreboard in a signed-in browser), and for each one:

- estimates each starter's final score: actual points plus ESPN's projection
  scaled by the share of his NFL game still to play (0 once the game is final);
- simulates the Week 13 matchups that decide the last two spots;
- seeds by wins, then points for.

Writes:
  players_latest.csv  per-player rows for the bubble matchups, latest snapshot
  odds_latest.csv     per-team live score, projected final, win and playoff odds
  odds_history.csv    playoff odds per team per snapshot (plus earlier team-level runs)

Run: python upd13.py
"""

import csv
import glob
import json
import os
import random
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
N = 200_000
SD_FULL = 24.0  # weekly SD of a full lineup's score, points
STARTERS = {"QB", "RB", "WR", "TE", "FLEX", "D/ST", "K"}
# Week 13 matchups that bear on seeds 3-4 (team ids).
MATCHUPS = [(11, 2), (10, 5), (12, 6), (7, 1), (4, 8), (9, 3)]
BUBBLE = [11, 10, 6, 12, 1, 4]  # teams still alive for the last two spots
SHORT = {1: "Chancellor's Chumps", 2: "Fearsome Creatures", 3: "Anton's Haircut",
         4: "nondescript humans", 5: "Grim Keeper", 6: "Mahomes Cookin",
         7: "Always Call Tails", 8: "Rather be skiing", 9: "Pro Bowlers",
         10: "Unpaid Interns", 11: "Hounds of Higgins", 12: "The Zorpwave Initiative"}

# Earlier runs today, kept as team-level history (no player snapshot saved).
EARLIER = [
    ("2026-12-06T17:07:00Z", "ESPN projections, pre-kickoff (Thursday KC game final)",
     {11: 50.3, 10: 54.7, 6: 48.7, 12: 35.6, 1: 7.3, 4: 0.0}),
]


def remaining_share(r):
    state = r["game_state"]
    if state in ("FINAL", "BYE"):
        return 0.0
    if state == "SCHEDULED":
        return 1.0
    # in progress: quarters of 15 minutes
    try:
        m, s = r["clock"].split(":")
        left_q = (int(m) * 60 + int(s)) / 900
    except ValueError:
        left_q = 0.0
    q = max(int(r["period"]), 1)
    return max(0.0, min(1.0, ((4 - q) + left_q) / 4))


def player_rows(snap):
    out = []
    for r in snap["rows"]:
        share = remaining_share(r)
        rem = max(r["projected"] - r["actual"], 0) if share > 0 else 0.0
        # never project more than the pregame projection scaled by time left
        rem = min(rem, r["projected"] * share) if share < 1 else r["projected"]
        r = dict(r, share_left=round(share, 3), est_remaining=round(rem, 2),
                 est_final=round(r["actual"] + rem, 2),
                 starter=r["slot"] in STARTERS)
        out.append(r)
    return out


def team_state(rows):
    t = defaultdict(lambda: {"actual": 0.0, "rem": 0.0})
    meta = {}
    for r in rows:
        meta[r["team_id"]] = (r["wins"], r["pf"])
        if r["starter"]:
            t[r["team_id"]]["actual"] += r["actual"]
            t[r["team_id"]]["rem"] += r["est_remaining"]
    return t, meta


def simulate(t, meta, n=N, seed=13):
    rng = random.Random(seed)
    made = defaultdict(int)
    won = defaultdict(int)
    for _ in range(n):
        w = {k: v[0] for k, v in meta.items()}
        pf = {k: v[1] for k, v in meta.items()}
        for a, b in MATCHUPS:
            s = {}
            for k in (a, b):
                rem = t[k]["rem"]
                sd = SD_FULL * (rem / 110) ** 0.5 if rem > 0 else 0.0
                s[k] = t[k]["actual"] + max(0.0, rng.gauss(rem, sd))
            pf[a] += s[a]
            pf[b] += s[b]
            win = a if s[a] > s[b] else b
            w[win] += 1
            won[win] += 1
        for k in sorted(meta, key=lambda k: (w[k], pf[k]), reverse=True)[:4]:
            made[k] += 1
    return {k: made[k] / n * 100 for k in meta}, {k: won[k] / n * 100 for k in meta}


def opponent(k):
    for a, b in MATCHUPS:
        if k == a:
            return b
        if k == b:
            return a
    return None


def main():
    snaps = sorted(glob.glob(os.path.join(HERE, "snapshots", "*.json")))
    hist = [[ts, SHORT[k], round(p, 1), how] for ts, how, d in EARLIER for k, p in d.items()]
    for path in snaps:
        snap = json.load(open(path))
        rows = player_rows(snap)
        t, meta = team_state(rows)
        po, wp = simulate(t, meta)
        for k in BUBBLE:
            hist.append([snap["pulled"][:19] + "Z", SHORT[k], round(po[k], 1),
                         "Live: actual + ESPN projection x share of game left"])

    # latest snapshot detail
    keep = set()
    for k in BUBBLE:
        keep |= {k, opponent(k)}
    with open(os.path.join(HERE, "players_latest.csv"), "w", newline="") as f:
        cols = ["team", "slot", "player", "nfl", "game_state", "period", "clock",
                "actual", "projected", "share_left", "est_remaining", "est_final"]
        w = csv.writer(f)
        w.writerow(["snapshot_utc"] + cols)
        order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FLEX": 4, "D/ST": 5, "K": 6}
        for r in sorted((r for r in rows if r["team_id"] in keep and r["starter"]),
                        key=lambda r: (r["team"], order[r["slot"]])):
            w.writerow([snap["pulled"][:19] + "Z"] + [r[c] for c in cols])
    with open(os.path.join(HERE, "odds_latest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snapshot_utc", "team", "record_before_wk13", "points_for_before",
                    "opponent", "live_score", "est_remaining", "proj_final",
                    "opp_proj_final", "p_win_wk13_pct", "p_playoffs_pct"])
        for k in sorted(keep, key=lambda k: -po[k]):
            o = opponent(k)
            wins, pfb = meta[k]
            w.writerow([snap["pulled"][:19] + "Z", SHORT[k], f"{wins}-{12 - wins}", pfb,
                        SHORT[o], round(t[k]["actual"], 1), round(t[k]["rem"], 1),
                        round(t[k]["actual"] + t[k]["rem"], 1),
                        round(t[o]["actual"] + t[o]["rem"], 1),
                        round(wp[k], 1), round(po[k], 1)])
    with open(os.path.join(HERE, "odds_history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "team", "p_playoffs_pct", "method"])
        w.writerows(sorted(hist))
    for k in sorted(BUBBLE, key=lambda k: -po[k]):
        print(f"{SHORT[k]:24s} live {t[k]['actual']:6.1f} +{t[k]['rem']:5.1f}  "
              f"win {wp[k]:5.1f}%  playoffs {po[k]:5.1f}%")


if __name__ == "__main__":
    main()
