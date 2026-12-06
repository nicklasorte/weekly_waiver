"""Live Week 13 playoff odds for the last two NCFOM playoff spots.

Input: snapshots/*.json, each a pull13.js result (ESPN league API + NFL scoreboard):
  rows   per rostered player: slot, ESPN projection, actual points, NFL game state
  plays  every fantasy-scoring play: [team_id, player_id, points, wallClock ms, NFL game id]
  espn_win_prob  ESPN's own win probability for each Week 13 matchup at pull time

Model, at any moment T:
  - each starter's points so far = his plays with wallClock <= T (they match ESPN's
    actual points to within 0.05, the rounding of each play);
  - points still to come = pre-game ESPN projection x share of his NFL game left,
    which is how ESPN computes its live projection (checked against the app:
    Gibbs 21 + 26.28 x 0:39/60 = 21.29). At the latest pull the share comes from
    the scoreboard's game clock; for earlier times it is interpolated on wall time
    between kickoff and the game's last play;
  - the deciding Week 13 matchups are simulated (scatter SD 34 x sqrt(points left / 110))
    and teams are seeded by wins, then points for; top 4 make the playoffs.

The odds are rebuilt every 5 minutes from 12:45 PM ET Sunday to the latest pull,
using the latest snapshot's plays. Every point but the last uses the formula above;
the last point (the pull itself) uses ESPN's team live projections, so it can step
from the point before (the size of each team's step is in check_formula_vs_espn.csv).

Writes:
  players_latest.csv      starters in the deciding matchups, latest pull
  odds_latest.csv         per team: live score, projected final, win and playoff odds,
                          and ESPN's matchup win probability
  odds_history.csv        rebuilt playoff and matchup-win odds, every 5 minutes
  espn_win_history.csv    ESPN's matchup win probability at each pull

Run: python upd13.py
"""

import csv
import glob
import json
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = 40_000
SD_FULL = 34.0  # fit to ESPN matchup win probabilities at 4:15 PM ET (least squares, 6 matchups)
STARTERS = {"QB", "RB", "WR", "TE", "FLEX", "D/ST", "K"}
MATCHUPS = [(11, 2), (10, 5), (12, 6), (7, 1), (4, 8), (9, 3)]
BUBBLE = [11, 10, 6, 12, 1, 4]
SHORT = {1: "Chancellor's Chumps", 2: "Fearsome Creatures", 3: "Anton's Haircut",
         4: "nondescript humans", 5: "Grim Keeper", 6: "Mahomes Cookin",
         7: "Always Call Tails", 8: "Rather be skiing", 9: "Pro Bowlers",
         10: "Unpaid Interns", 11: "Hounds of Higgins", 12: "The Zorpwave Initiative"}
TEAMS = sorted(SHORT)
START = datetime(2026, 12, 6, 17, 45, tzinfo=timezone.utc)  # 12:45 PM ET
STEP = timedelta(minutes=5)
ET = timezone(timedelta(hours=-5))


def ms(dtm):
    return int(dtm.timestamp() * 1000)


def fmt_et(t):
    """12-hour ET clock without a leading zero, portable (no %-I)."""
    return t.astimezone(ET).strftime("%I:%M %p").lstrip("0")


def parse_iso(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def game_clock_model(snap):
    """For each NFL game id: (kickoff ms, end ms or None, expected length ms)."""
    pulled = ms(parse_iso(snap["pulled"]))
    last = defaultdict(int)
    for _, _, _, w, g in snap["plays"]:
        last[g] = max(last[g], w)
    out = {}
    for g in snap["games"]:
        kick = ms(parse_iso(g["kickoff_utc"]))
        if g["state"] == "FINAL":
            end = last.get(g["id"], kick + 190 * 60_000)
            out[g["id"]] = (kick, end, max(end - kick, 1))
        elif g["state"] != "SCHEDULED":  # IN_PROGRESS, HALFTIME, END_PERIOD, ...
            try:
                m, s = g["clock"].split(":")
                left_q = (int(m) * 60 + int(s)) / 900
            except ValueError:
                left_q = 0.0
            done = min(max(((int(g["period"]) - 1) + (1 - left_q)) / 4, 0.02), 0.995)
            length = max((pulled - kick) / done, (pulled - kick) + 60_000)
            out[g["id"]] = (kick, None, length)
        else:
            out[g["id"]] = (kick, None, 190 * 60_000)
    return out


def share_left(gid, t, clock):
    if not gid or gid not in clock:
        return 0.0  # bye
    kick, end, length = clock[gid]
    if t < kick:
        return 1.0
    if end is not None and t >= end:
        return 0.0
    return float(min(max(1 - (t - kick) / length, 0.0), 1.0))


def exact_shares(snap):
    """Share of each NFL game left at pull time, from the scoreboard's game clock."""
    out = {}
    for g in snap["games"]:
        if g["state"] == "FINAL":
            out[g["id"]] = 0.0
        elif g["state"] == "SCHEDULED":
            out[g["id"]] = 1.0
        else:
            try:
                m, s = g["clock"].split(":")
                left_q = (int(m) * 60 + int(s)) / 900
            except ValueError:
                left_q = 0.0
            q = int(g["period"])
            out[g["id"]] = max(0.0, min(1.0, ((4 - q) + left_q) / 4)) if q <= 4 else 0.0
    return out


def state_at(snap, t, clock, plays_by_player, exact=None):
    """Per team (points so far, points still to come) at time t (ms); and player rows."""
    act = defaultdict(float)
    rem = defaultdict(float)
    rows = []
    for r in snap["rows"]:
        if r["slot"] not in STARTERS:
            continue
        a = sum(p for w, p in plays_by_player.get((r["team_id"], r["player_id"]), []) if w <= t)
        sh = exact.get(r["nfl_game_id"]) if exact is not None else None
        if sh is None:
            sh = share_left(r["nfl_game_id"], t, clock)
        # ESPN's live projection: points so far + pre-game projection x share of game left.
        # Exception, D/ST: ESPN credits the points-allowed bonus (+10) at kickoff and takes
        # points back as the defense allows them, so once its game starts the points so far
        # already stand in for the projection; adding projection x share double-counts it
        # (red team RT-01). After kickoff a D/ST adds nothing more.
        if r["slot"] == "D/ST" and sh < 1:
            left = 0.0
        else:
            left = r["projected"] * sh
        act[r["team_id"]] += a
        rem[r["team_id"]] += left
        rows.append(dict(r, so_far=round(a, 2), share_left=round(sh, 3),
                         est_remaining=round(left, 2), est_final=round(a + left, 2)))
    return act, rem, rows


def simulate(act, rem, meta, n=N, seed=13, sd_full=SD_FULL):
    rng = np.random.default_rng(seed)
    idx = {k: i for i, k in enumerate(TEAMS)}
    wins = np.array([meta[k][0] for k in TEAMS], float)[None, :].repeat(n, 0)
    pf = np.array([meta[k][1] for k in TEAMS], float)[None, :].repeat(n, 0)
    won = np.zeros(len(TEAMS))
    for a, b in MATCHUPS:
        s = {}
        for k in (a, b):
            sd = sd_full * np.sqrt(rem[k] / 110) if rem[k] > 0 else 0.0
            s[k] = act[k] + np.maximum(0.0, rng.normal(rem[k], sd, n)) if sd else np.full(n, act[k] + rem[k])
        aw = s[a] > s[b]
        wins[:, idx[a]] += aw
        wins[:, idx[b]] += ~aw
        pf[:, idx[a]] += s[a]
        pf[:, idx[b]] += s[b]
        won[idx[a]] += aw.mean()
        won[idx[b]] += 1 - aw.mean()
    key = wins * 1e5 + pf
    top = np.argsort(-key, axis=1)[:, :4]
    made = np.bincount(top.ravel(), minlength=len(TEAMS)) / n
    return ({k: made[idx[k]] * 100 for k in TEAMS}, {k: won[idx[k]] * 100 for k in TEAMS})


def opponent(k):
    for a, b in MATCHUPS:
        if k in (a, b):
            return b if k == a else a


def main():
    paths = sorted(glob.glob(os.path.join(HERE, "snapshots", "*.json")))
    snaps = [json.load(open(p)) for p in paths]
    snap = [s for s in snaps if "plays" in s][-1]
    meta = {}
    for r in snap["rows"]:
        meta[r["team_id"]] = (r["wins"], r["pf"])
    clock = game_clock_model(snap)
    pbp = defaultdict(list)
    for t, p, pts, w, g in snap["plays"]:
        pbp[(t, p)].append((w, pts))
    pulled = parse_iso(snap["pulled"])

    # rebuilt history on a 5-minute grid
    hist = []
    t = START
    times = []
    while t <= pulled - STEP / 2:  # no grid point within 2.5 minutes of the pull (red team RT-10)
        times.append(t)
        t += STEP
    times.append(pulled)
    for t in times:
        act, rem, _ = state_at(snap, ms(t), clock, pbp)
        po, wp = simulate(act, rem, meta)
        for k in BUBBLE:
            hist.append([t.strftime("%Y-%m-%dT%H:%M:%SZ"), fmt_et(t),
                         SHORT[k], round(po[k], 1), round(wp[k], 1),
                         round(act[k], 1), round(act[k] + rem[k], 1)])

    act, rem, rows = state_at(snap, ms(pulled), clock, pbp, exact_shares(snap))
    # Check: the formula's team totals should match ESPN's team live projections.
    checks = []
    for k, v in (snap.get("espn_proj_live") or {}).items():
        if v is None:
            continue
        gap = act[int(k)] + rem[int(k)] - v
        checks.append([SHORT[int(k)], round(act[int(k)] + rem[int(k)], 2), round(v, 2), round(gap, 2),
                       "ok" if abs(gap) <= 2.0 else "CHECK"])
    for c in checks:
        if c[-1] != "ok":
            print(f"WARNING formula vs ESPN live projection differs by {c[3]:+.1f} for {c[0]}")
    # At the pull itself, use ESPN's own live score and live projection for each team
    # (what the app shows); the player rows keep the formula.
    if snap.get("espn_proj_live"):
        for k, v in snap["espn_proj_live"].items():
            live = (snap.get("espn_live") or {}).get(k)
            if v is None or live is None:
                continue
            k = int(k)
            act[k] = live
            rem[k] = max(v - act[k], 0.0)
    po, wp = simulate(act, rem, meta, n=200_000)
    # The history's last point is this same 200,000-run result, so figures and odds_latest.csv
    # agree (red team RT-11).
    hist = [h for h in hist if h[0] != pulled.strftime("%Y-%m-%dT%H:%M:%SZ")]
    for k in BUBBLE:
        hist.append([pulled.strftime("%Y-%m-%dT%H:%M:%SZ"), fmt_et(pulled), SHORT[k], round(po[k], 1),
                     round(wp[k], 1), round(act[k], 1), round(act[k] + rem[k], 1)])
    # The SD is weakly pinned down by six matchups (fit loss is nearly flat from 30 to 38),
    # so report the odds at SD 26 and 42 too (red team).
    po_lo, _ = simulate(act, rem, meta, sd_full=26.0)
    po_hi, _ = simulate(act, rem, meta, sd_full=42.0)
    stamp = snap["pulled"][:19] + "Z"
    ewp = {int(k): v for k, v in snap.get("espn_win_prob", {}).items()}

    keep = set()
    for k in BUBBLE:
        keep |= {k, opponent(k)}
    order = {"QB": 0, "RB": 1, "WR": 2, "TE": 3, "FLEX": 4, "D/ST": 5, "K": 6}
    with open(os.path.join(HERE, "players_latest.csv"), "w", newline="") as f:
        cols = ["team", "slot", "player", "nfl", "game_state", "period", "clock",
                "so_far", "projected", "share_left", "est_remaining", "est_final"]
        w = csv.writer(f)
        w.writerow(["snapshot_utc"] + cols)
        for r in sorted((r for r in rows if r["team_id"] in keep),
                        key=lambda r: (r["team"], order[r["slot"]])):
            w.writerow([stamp] + [r[c] for c in cols])
    with open(os.path.join(HERE, "odds_latest.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["snapshot_utc", "team", "record_before_wk13", "points_for_before",
                    "opponent", "live_score", "est_remaining", "proj_final", "opp_proj_final",
                    "p_win_wk13_pct", "espn_win_prob_pct", "p_playoffs_pct",
                    "p_playoffs_sd26_pct", "p_playoffs_sd42_pct"])
        for k in sorted(keep, key=lambda k: -po[k]):
            o = opponent(k)
            w.writerow([stamp, SHORT[k], f"{meta[k][0]}-{12 - meta[k][0]}", meta[k][1], SHORT[o],
                        round(act[k], 1), round(rem[k], 1), round(act[k] + rem[k], 1),
                        round(act[o] + rem[o], 1), round(wp[k], 1),
                        round(ewp[k] * 100) if k in ewp and ewp[k] is not None else "",
                        round(po[k], 1), round(po_lo[k], 1), round(po_hi[k], 1)])
    with open(os.path.join(HERE, "odds_history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time_utc", "time_et", "team", "p_playoffs_pct", "p_win_wk13_pct",
                    "score_so_far", "proj_final"])
        w.writerows(hist)
    with open(os.path.join(HERE, "check_formula_vs_espn.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["team", "formula_proj_final", "espn_proj_live", "gap", "status"])
        w.writerows(checks)
    with open(os.path.join(HERE, "espn_win_history.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pulled_utc", "team", "opponent", "espn_win_prob_pct"])
        for s in snaps:
            for k, v in sorted(s.get("espn_win_prob", {}).items(), key=lambda x: int(x[0])):
                if v is not None:
                    w.writerow([s["pulled"][:19] + "Z", SHORT[int(k)], SHORT[opponent(int(k))], round(v * 100)])
    for k in sorted(BUBBLE, key=lambda k: -po[k]):
        print(f"{SHORT[k]:24s} live {act[k]:6.1f} +{rem[k]:5.1f}  win {wp[k]:5.1f}% "
              f"(ESPN {(ewp.get(k) or 0) * 100:3.0f}%)  playoffs {po[k]:5.1f}%")
    print(len(times), "history points")


if __name__ == "__main__":
    main()
