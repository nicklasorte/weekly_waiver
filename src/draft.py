"""2027 draft model (plan and pass rules: docs/draft_model.md).

    python -I -c "import sys; sys.path.insert(0, '.'); from src.draft import main; main(['d1'])"

Steps: d1 (season projection backtest), d2 (VOR board), d4 (simulator test), d6 (assistant replay), keepers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.paths import DP, EXTERNAL, require  # noqa: F401

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "draft"
LEAGUE = ROOT / "data" / "history" / "league"
FPECR = DP / "fpecr.parquet"          # untrusted download, read with python -I
IDS = EXTERNAL / "ids" / "db_playerids.csv"
POOL = {"QB": 36, "RB": 72, "WR": 96, "TE": 36}
TEST = (2022, 2023, 2024, 2025)
LAST_COMPLETE = 2025  # latest season with all of Weeks 1-17 played; later seasons never train D1
N_TEAMS = 12


# --------------------------------------------------------------------------
# deterministic helpers (unit-tested)
# --------------------------------------------------------------------------

def snake_slot(pick: int, n: int = N_TEAMS) -> int:
    rnd, i = (pick - 1) // n, (pick - 1) % n + 1
    return i if rnd % 2 == 0 else n + 1 - i


def replacement_levels(board: pd.DataFrame, starters: dict) -> dict:
    """Projected points of the last starter the league fields at each position."""
    out = {}
    for pos, k in starters.items():
        p = board.loc[board["pos"] == pos, "proj"].sort_values(ascending=False).to_numpy()
        out[pos] = float(p[int(round(k)) - 1]) if len(p) >= round(k) else float(p[-1])
    return out


def vona(candidate_vor: float, next_best_vor: float) -> float:
    return float(candidate_vor - next_best_vor)


def keeper_surplus(keeper_vor: float, slot_vor: float) -> float:
    return float(keeper_vor - slot_vor)


def position_offsets(picks: pd.DataFrame) -> dict:
    """Median of (league pick - ECR overall rank), by position."""
    return {k: float(v) for k, v in (picks["pick"] - picks["ecr"]).groupby(picks["pos"]).median().items()}


SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1}


def lineup_points(r: pd.DataFrame, col: str = "pts") -> float:
    """Best lineup (QB, 2 RB, 3 WR, TE, FLEX from RB/WR/TE) from a roster's season totals."""
    tot, left = 0.0, []
    for p, k in SLOTS.items():
        v = sorted(r.loc[r["pos"] == p, col].tolist(), reverse=True)
        tot += sum(v[:k])
        if p != "QB":
            left += v[k:]
    return float(tot + (max(left) if left else 0.0))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def ids() -> pd.DataFrame:
    return pd.read_csv(require(IDS), usecols=["fantasypros_id", "gsis_id", "espn_id", "birthdate", "name", "position"], dtype=str)


def preseason_ecr() -> pd.DataFrame:
    """Last PPR redraft consensus scrape before each season's first kickoff."""
    g = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    first = pd.to_datetime(g[g["game_type"] == "REG"].groupby("season")["gameday"].min())
    e = pd.read_parquet(require(FPECR), columns=["fp_page", "ecr_type", "scrape_date", "player", "id", "pos", "team", "ecr", "sd"])
    e = e[(e["ecr_type"] == "ro") & e["fp_page"].str.contains("ppr-cheatsheets") & e["pos"].isin(POOL)].copy()
    e["d"] = pd.to_datetime(e["scrape_date"])
    rows = []
    for s, k in first.items():
        x = e[(e["d"] < k) & (e["d"] > k - pd.Timedelta(days=60))]
        if x.empty:
            continue
        x = x[x["d"] == x["d"].max()].copy()
        x["season"] = int(s)
        rows.append(x)
    e = pd.concat(rows, ignore_index=True).sort_values(["season", "ecr"]).drop_duplicates(["season", "id"])
    e["ecr_overall"] = e.groupby("season")["ecr"].rank(method="first")
    e["pos_rank"] = e.groupby(["season", "pos"])["ecr"].rank(method="first")
    m = ids().dropna(subset=["fantasypros_id"]).drop_duplicates("fantasypros_id")
    e["id"] = e["id"].astype(str)
    e = e.merge(m[["fantasypros_id", "gsis_id", "espn_id", "birthdate"]], left_on="id", right_on="fantasypros_id", how="left")
    return e[["season", "player", "pos", "team", "ecr", "sd", "ecr_overall", "pos_rank", "gsis_id", "espn_id", "birthdate"]]


def panel() -> pd.DataFrame:
    cols = ["player_id", "position", "season", "week", "pts", "snap", "tgt_share", "carry_share"]
    a = pd.read_csv(ROOT / "data" / "processed" / "panel_2013_2022.csv", usecols=cols)
    b = pd.read_csv(ROOT / "data" / "processed" / "panel.csv", usecols=cols)
    p = pd.concat([a[a["season"] < 2022], b], ignore_index=True)
    return p[p["week"] <= 17]


def stats_weeks() -> pd.DataFrame:
    """nflverse weekly stats, regular season Weeks 1-17, league points. Unlike the panel, no snap join drops rows."""
    from src.features import league_points
    nfl = ROOT / "data" / "history" / "nfl"
    s = pd.concat([pd.read_csv(nfl / f, low_memory=False) for f in
                   ("player_week_stats_2013_2021.csv", "player_week_stats_2022_2026.csv")], ignore_index=True)
    s = s[(s["season_type"] == "REG") & (s["week"] <= 17) & s["position"].isin(POOL)].copy()
    s["pts"] = league_points(s)
    return s.drop_duplicates(["player_id", "season", "week"])


def season_table(p: pd.DataFrame) -> pd.DataFrame:
    """Season totals and per-game rates from weekly stats; snap share from the panel where it has the player."""
    st = stats_weeks()
    t = st.groupby(["player_id", "season"], as_index=False).agg(
        g=("pts", "size"), total=("pts", "sum"), ppg=("pts", "mean"), tgt=("target_share", "mean"),
        car=("carries", "mean"))
    snap = p.groupby(["player_id", "season"], as_index=False).agg(snap=("snap", "mean"))
    return t.merge(snap, on=["player_id", "season"], how="left")


MAX_UNMAPPED = 0.01  # review check, Nov 28, 2026


def pool_coverage_gate(d: pd.DataFrame) -> None:
    """Fail if more than 1% of a season's draftable pool can't be matched to nflverse IDs (it would score as 0)."""
    p = d[d["in_pool"]]
    share = p["gsis_id"].isna().groupby(p["season"]).mean()
    bad = share[share > MAX_UNMAPPED]
    if len(bad):
        raise ValueError(f"pool players without an nflverse ID: {bad.round(3).to_dict()} (limit {MAX_UNMAPPED:.0%})")


def frame() -> pd.DataFrame:
    e = preseason_ecr()
    s = season_table(panel())
    d = e.merge(s[["player_id", "season", "total", "g"]], left_on=["gsis_id", "season"], right_on=["player_id", "season"], how="left")
    d["y"] = d["total"].fillna(0.0)  # ranked but never played: 0 points
    prev = s.assign(season=s["season"] + 1).rename(columns={c: f"prev_{c}" for c in ["g", "total", "ppg", "snap", "tgt", "car"]})
    d = d.drop(columns=["player_id", "total", "g"]).merge(prev, left_on=["gsis_id", "season"], right_on=["player_id", "season"], how="left")
    d["age"] = d["season"] - pd.to_datetime(d["birthdate"], errors="coerce").dt.year
    d["log_pos_rank"] = np.log(d["pos_rank"])
    d["in_pool"] = d["pos_rank"] <= d["pos"].map(POOL)
    pool_coverage_gate(d)
    return d.drop(columns=["player_id"])


# --------------------------------------------------------------------------
# D1
# --------------------------------------------------------------------------

F_B = ["ecr_overall", "pos_rank", "log_pos_rank", "sd", "prev_g", "prev_ppg", "prev_total", "prev_snap", "prev_tgt", "prev_car", "age"]
F_C = ["prev_g", "prev_ppg", "prev_total", "prev_snap", "prev_tgt", "prev_car", "age"]


def _iso(tr, te):
    from sklearn.isotonic import IsotonicRegression
    return IsotonicRegression(increasing=False, out_of_bounds="clip").fit(tr["log_pos_rank"], tr["y"]).predict(te["log_pos_rank"])


def _hgb(f):
    from sklearn.ensemble import HistGradientBoostingRegressor
    def fit(tr, te):
        m = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, max_iter=200, learning_rate=0.05,
                                          min_samples_leaf=15, random_state=0)
        return m.fit(tr[f], tr["y"]).predict(te[f])
    return fit


def project(d: pd.DataFrame, season: int, how: str) -> pd.Series:
    """Season projections for `season`, trained on pool rows of earlier seasons only."""
    fn = {"A": _iso, "B": _hgb(F_B), "C": _hgb(F_C)}[how]
    out = pd.Series(np.nan, index=d.index)
    for pos in POOL:
        tr = d[(d["season"] < season) & (d["season"] <= LAST_COMPLETE) & (d["pos"] == pos) & d["in_pool"]]
        te = d[(d["season"] == season) & (d["pos"] == pos)]
        if len(tr) and len(te):
            out.loc[te.index] = fn(tr, te)
    return out


def _boot(diff, groups, n=2000, seed=0):
    by = diff.groupby(groups).agg(["sum", "size"])
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(by), (n, len(by)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def d1() -> dict:
    from scipy.stats import spearmanr
    d = frame()
    res = {"map_rate": round(float(d["gsis_id"].notna().mean()), 3),
           "pool_rows_by_season": {int(k): int(v) for k, v in d[d["in_pool"]].groupby("season").size().items()}}
    for h in "ABC":
        d[h] = np.nan
        for s in TEST:
            m = d["season"] == s
            d.loc[m, h] = project(d, s, h)[m]
    t = d[d["in_pool"] & d["season"].isin(TEST)].copy()
    res["rows"] = int(len(t))
    for h in "ABC":
        err = (t["y"] - t[h]).abs()
        res[h] = dict(mae=round(float(err.mean()), 2), by_season={int(k): round(float(v), 2) for k, v in err.groupby(t["season"]).mean().items()},
                      rank_corr={p: round(float(np.mean([spearmanr(x[h], x["y"]).correlation for _, x in t[t["pos"] == p].groupby("season")])), 3)
                                 for p in POOL})
    key = t["gsis_id"].fillna(t["player"])
    for a, b in [("B", "A"), ("C", "A")]:
        diff = (t["y"] - t[a]).abs() - (t["y"] - t[b]).abs()
        lo, hi = _boot(diff, key)
        bys = {int(k): round(float(v), 2) for k, v in diff.groupby(t["season"]).mean().items()}
        res[f"{a}_vs_{b}"] = dict(diff=round(float(diff.mean()), 2), ci_lo=round(lo, 2), ci_hi=round(hi, 2), by_season=bys,
                                  passes=bool(sum(v < 0 for v in bys.values()) >= 3 and hi < 0))
    res["board_model"] = "B" if res["B_vs_A"]["passes"] else "A"
    OUT.mkdir(parents=True, exist_ok=True)
    t[["season", "player", "pos", "pos_rank", "ecr_overall", "y", "A", "B", "C"]].to_csv(OUT / "d1_rows.csv.gz", index=False)
    return res


# --------------------------------------------------------------------------
# D2: VOR board
# --------------------------------------------------------------------------

def starters() -> dict:
    """League starters by position: 12 QB, 24 RB, 36 WR, 12 TE, plus FLEX split by 2023-2026 usage."""
    rp = pd.read_csv(LEAGUE / "roster_points.csv", usecols=["lineup_slot_id", "pos_id"])
    flex = rp[rp["lineup_slot_id"] == 23]["pos_id"].map({2: "RB", 3: "WR", 4: "TE"}).value_counts(normalize=True)
    base = {"QB": 12, "RB": 24, "WR": 36, "TE": 12}
    return {p: base[p] + N_TEAMS * float(flex.get(p, 0.0)) for p in base}, {k: round(float(v), 3) for k, v in flex.items()}


def board(d: pd.DataFrame, season: int, proj_col: str = "A") -> pd.DataFrame:
    b = d[d["season"] == season].copy()
    b["proj"] = b[proj_col]
    st, _ = starters()
    rep = replacement_levels(b, st)
    b["rep"] = b["pos"].map(rep)
    b["vor"] = b["proj"] - b["rep"]
    return b.sort_values("vor", ascending=False)


def d2() -> dict:
    d = frame()
    for s in list(TEST) + [2026]:
        m = d["season"] == s
        d.loc[m, "A"] = project(d, s, "A")[m]
    st, flex = starters()
    res = {"starters": {k: round(v, 2) for k, v in st.items()}, "flex_share": flex, "replacement": {}}
    for s in list(TEST) + [2026]:
        b = board(d, s)
        res["replacement"][s] = {p: round(float(b.loc[b["pos"] == p, "rep"].iloc[0]), 2) for p in POOL}
        # check: recompute by hand
        for p in POOL:
            v = b.loc[b["pos"] == p, "proj"].sort_values(ascending=False).to_numpy()[int(round(st[p])) - 1]
            assert abs(v - res["replacement"][s][p]) < 0.01
        b[["season", "player", "pos", "team", "ecr_overall", "pos_rank", "proj", "vor", "y"]].to_csv(OUT / f"board_{s}.csv", index=False)
    res["check_replacement_by_hand"] = "passed"
    return res


# --------------------------------------------------------------------------
# D4: simulator
# --------------------------------------------------------------------------

def league_picks() -> pd.DataFrame:
    """League draft picks joined to that season's preseason ECR and position."""
    dr = pd.read_csv(LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    i = ids().dropna(subset=["espn_id"]).drop_duplicates("espn_id")
    dr = dr.merge(i[["espn_id", "position"]], left_on="espn_player_id", right_on="espn_id", how="left")
    dr["pos"] = dr["position"].replace({"PK": "K"})
    dr.loc[dr["espn_player_id"].str.startswith("-"), "pos"] = "DST"
    e = preseason_ecr().dropna(subset=["espn_id"])
    dr = dr.merge(e[["season", "espn_id", "ecr_overall", "player", "pos"]].rename(columns={"pos": "ecr_pos"}),
                  on=["season", "espn_id"], how="left")
    dr["pos"] = dr["ecr_pos"].fillna(dr["pos"])  # the ID map has some wrong positions ("XX"); FantasyPros' is current
    return dr.drop(columns=["espn_id", "position", "ecr_pos"])


def fit_sim(picks: pd.DataFrame, offsets: bool = True) -> dict:
    sk = picks[(picks["keeper"] == 0) & picks["pos"].isin(POOL) & picks["ecr_overall"].notna()]
    off = position_offsets(sk.rename(columns={"ecr_overall": "ecr"})) if offsets else {p: 0.0 for p in POOL}
    resid = sk["pick"] - (sk["ecr_overall"] + sk["pos"].map(off).fillna(0))
    grp = pd.cut(sk["round"], [0, 3, 8, 15])
    sd = {str(k): float(1.4826 * (v - v.median()).abs().median()) for k, v in resid.groupby(grp, observed=True)}
    nonskill = picks.assign(ns=~picks["pos"].isin(POOL)).groupby("round")["ns"].mean().to_dict()
    return dict(off=off, sd=sd, kdst=nonskill, cap={"QB": 3, "TE": 3})


def _sd_for(rnd, sd):
    for k, v in sd.items():
        lo, hi = [float(x) for x in k.strip("(]").split(",")]
        if lo < rnd <= hi:
            return max(v, 1.0)
    return max(list(sd.values())[-1], 1.0)


def simulate_window(pool: pd.DataFrame, picks_between: list, team_counts: dict, fit: dict, rng, n_sims=400) -> np.ndarray:
    """Probability each pool player is taken by other teams during `picks_between` [(pick, round, team_id)]."""
    base = (pool["ecr_overall"] + pool["pos"].map(fit["off"]).fillna(0)).to_numpy(float)
    posa = pool["pos"].to_numpy()
    taken = np.zeros(len(pool))
    for _ in range(n_sims):
        avail = np.ones(len(pool), bool)
        cnt = {t: dict(c) for t, c in team_counts.items()}
        for pk, rnd, team in picks_between:
            if rng.random() < fit["kdst"].get(rnd, 0.0):
                continue
            score = base + rng.normal(0, _sd_for(rnd, fit["sd"]), len(pool))
            ok = avail.copy()
            for p, c in fit["cap"].items():
                if cnt.get(team, {}).get(p, 0) >= c:
                    ok &= posa != p
            if not ok.any():
                continue
            j = np.flatnonzero(ok)[np.argmin(score[ok])]
            avail[j] = False
            cnt.setdefault(team, {})
            cnt[team][posa[j]] = cnt[team].get(posa[j], 0) + 1
        taken += ~avail
    return taken / n_sims


def live_windows(dr: pd.DataFrame, team: int = 7):
    """For each of `team`'s live (non-keeper) picks: other teams' live picks since his previous live pick."""
    live = dr[dr["keeper"] == 0]
    mine = live[live["team_id"] == team]["pick"].tolist()
    out, prev = [], 0
    for p in mine:
        out.append((prev, p, live[(live["pick"] > prev) & (live["pick"] < p)]))
        prev = p
    return out


def _state(dr: pd.DataFrame, upto: int):
    """Players gone and per-team position counts once picks <= upto are made. Keepers are set before the draft."""
    done = dr[(dr["keeper"] == 1) | (dr["pick"] <= upto)]
    counts = done.groupby(["team_id", "pos"]).size()
    tc = {t: counts[t].to_dict() for t in counts.index.get_level_values(0).unique()}
    return set(done["espn_player_id"]), tc


def d4(n_sims=300) -> dict:
    picks = league_picks()
    e = preseason_ecr()
    res = {"coverage_skill_picks_with_ecr": round(float(picks[picks["pos"].isin(POOL)]["ecr_overall"].notna().mean()), 3), "seasons": {}}
    rng = np.random.default_rng(0)
    for s in (2023, 2024, 2025, 2026):
        tr, dr = picks[picks["season"] != s], picks[picks["season"] == s].sort_values("pick")
        fits = {"league": fit_sim(tr, True), "baseline": fit_sim(tr, False)}
        ll = {k: [] for k in fits}
        pool_all = e[(e["season"] == s) & (e["ecr_overall"] <= 200)].copy()
        for prev, p, live in live_windows(dr):
            between = list(zip(live["pick"], live["round"], live["team_id"]))
            if not between:
                continue
            gone, tc = _state(dr, prev)
            pool = pool_all[~pool_all["espn_id"].isin(gone)].reset_index(drop=True)
            y = pool["espn_id"].isin(set(live["espn_player_id"])).to_numpy()
            for k, f in fits.items():
                q = np.clip(simulate_window(pool, between, tc, f, rng, n_sims), 0.005, 0.995)
                ll[k].extend(list(-(y * np.log(q) + (1 - y) * np.log(1 - q))))
        res["seasons"][s] = {k: round(float(np.mean(v)), 4) for k, v in ll.items()}
        res["seasons"][s]["league_better"] = res["seasons"][s]["league"] < res["seasons"][s]["baseline"]
    wins = sum(v["league_better"] for v in res["seasons"].values())
    res["league_wins"] = f"{wins} of 4"
    res["simulator"] = "league" if wins >= 3 else "baseline"
    res["fit_all_seasons"] = fit_sim(picks, True)
    res["note"] = "All keepers are removed from the pool before the draft starts (review fix, Nov 28)."
    return res


# --------------------------------------------------------------------------
# D5/D6: assistant and replay
# --------------------------------------------------------------------------

def _expected_best(v: np.ndarray, g: np.ndarray) -> float:
    """Expected best value still there, players sorted best first, each gone with prob g (independent)."""
    surv, e = 1.0, 0.0
    for vi, gi in zip(v, g):
        e += surv * (1 - gi) * vi
        surv *= gi
    return e


def next_best_excluding(pool: pd.DataFrame, gone: np.ndarray, col: str) -> np.ndarray:
    """For each candidate: expected best `col` at his position at my next pick, if I take him now."""
    out = np.zeros(len(pool))
    for p in pool["pos"].unique():
        idx = np.flatnonzero((pool["pos"] == p).to_numpy())
        order = idx[np.argsort(-pool[col].to_numpy()[idx], kind="stable")]
        v, g = pool[col].to_numpy()[order], gone[order]
        for k, i in enumerate(order):
            out[i] = _expected_best(np.delete(v, k), np.delete(g, k))
    return out


def recommend(pool: pd.DataFrame, between_next: list, team_counts: dict, my_counts: dict, fit: dict, rng, n_sims=200) -> pd.DataFrame:
    """VONA: candidate VOR minus expected best same-position VOR left at my next pick."""
    pool = pool.reset_index(drop=True)
    gone = simulate_window(pool, between_next, team_counts, fit, rng, n_sims) if between_next else np.zeros(len(pool))
    out = pool.copy()
    out["next_best"] = next_best_excluding(pool, gone, "vor")
    out["vona"] = [vona(a, b) for a, b in zip(out["vor"], out["next_best"])]
    for p in ("QB", "TE"):  # the assistant itself rosters at most 2 QBs and 2 TEs
        if my_counts.get(p, 0) >= 2:
            out = out[out["pos"] != p]
    return out.sort_values("vona", ascending=False)


def recommend_lineup(pool, between_next, team_counts, roster, fit, rng, n_sims=200) -> pd.DataFrame:
    """D7: gain in projected best-lineup points, minus the expected gain from the best same-position player at my next pick."""
    pool = pool.reset_index(drop=True)
    gone = simulate_window(pool, between_next, team_counts, fit, rng, n_sims) if between_next else np.zeros(len(pool))
    base = lineup_points(roster, "proj") if len(roster) else 0.0
    gain = lambda pos, proj: lineup_points(pd.concat([roster, pd.DataFrame(dict(pos=[pos], proj=[proj]))]), "proj") - base
    out = pool.copy()
    out["gain"] = [gain(p, v) for p, v in zip(out["pos"], out["proj"])]
    # expected projection of the best same-position player left at my next pick, the candidate excluded
    nb = next_best_excluding(pool, gone, "proj")
    out["next_gain"] = [gain(p, v) if v > 0 else 0.0 for p, v in zip(out["pos"], nb)]
    out["score"] = [vona(a, b) for a, b in zip(out["gain"], out["next_gain"])]
    for p in ("QB", "TE"):
        if (roster["pos"] == p).sum() >= 2 if len(roster) else False:
            out = out[out["pos"] != p]
    # Ties (isotonic projections share values within rank blocks) go to the better consensus rank.
    return out.sort_values(["score", "gain", "ecr_overall"], ascending=[False, False, True])


def _use_offsets() -> bool:
    """D4's registered choice: league position offsets only if the league-fit simulator won."""
    f = OUT / "d4.json"
    return f.exists() and json.loads(f.read_text())["simulator"] == "league"


def _replay_boards():
    d = frame()
    for s in (2023, 2024, 2025):
        m = d["season"] == s
        d.loc[m, "A"] = project(d, s, "A")[m]
    st, _ = starters()
    out = {}
    for s in (2023, 2024, 2025):
        b = board(d, s)
        b["espn_id"] = d.loc[b.index, "espn_id"]
        real_rep = replacement_levels(b.assign(proj=b["y"]), st)
        b["real_vor"] = b["y"] - b["pos"].map(real_rep)
        out[s] = b
    return out


def replay(n_sims=200, seed=2) -> tuple[dict, pd.DataFrame]:
    """D6 and D7 replays of Nick's 2023-2025 drafts. Keepers sit on rosters and off the pool from the start."""
    picks = league_picks()
    boards = _replay_boards()
    rng = np.random.default_rng(seed)
    res, rows = {"simulator_offsets": _use_offsets(), "seasons": {}}, []
    for s, b in boards.items():
        fit = fit_sim(picks[picks["season"] != s], _use_offsets())
        dr = picks[picks["season"] == s].sort_values("pick")
        info = lambda pid: b[b["espn_id"] == pid]
        def entry(pid, pos):
            x = info(pid)
            return dict(pos=pos, proj=float(x["proj"].iloc[0]) if len(x) else 0.0, pts=float(x["y"].iloc[0]) if len(x) else 0.0,
                        real_vor=float(x["real_vor"].iloc[0]) if len(x) else 0.0)
        my_keep = dr[(dr["team_id"] == 7) & (dr["keeper"] == 1) & (dr["round"] <= 13) & dr["pos"].isin(POOL)]
        keep_rows = [entry(r.espn_player_id, r.pos) for r in my_keep.itertuples()]
        ros = {k: pd.DataFrame(keep_rows, columns=["pos", "proj", "pts", "real_vor"]) for k in ("d5", "d7", "nick")}
        took = {"d5": set(), "d7": set()}
        vor_sum = {"d5": 0.0, "nick": 0.0, "best_ecr": 0.0}
        wins = live_windows(dr)
        for k, (prev, p, _) in enumerate(wins):
            me = dr[dr["pick"] == p].iloc[0]
            if me["round"] >= 14:
                continue
            nxt = wins[k + 1] if k + 1 < len(wins) else None
            between = [] if nxt is None else list(zip(nxt[2]["pick"], nxt[2]["round"], nxt[2]["team_id"]))
            gone, tc = _state(dr, p - 1)
            n = entry(me["espn_player_id"], me["pos"])
            if me["pos"] in POOL:
                ros["nick"] = pd.concat([ros["nick"], pd.DataFrame([n])], ignore_index=True)
            vor_sum["nick"] += n["real_vor"] if me["pos"] in POOL else 0.0
            base_pool = b[~b["espn_id"].isin(gone) & b["espn_id"].notna()]
            vor_sum["best_ecr"] += float(base_pool.sort_values("ecr_overall").iloc[0]["real_vor"])
            for a in ("d5", "d7"):
                pool = base_pool[~base_pool["espn_id"].isin(took[a])]
                if a == "d5":
                    rec = recommend(pool, between, tc, ros[a]["pos"].value_counts().to_dict(), fit, rng, n_sims)
                else:
                    rec = recommend_lineup(pool, between, tc, ros[a][["pos", "proj"]], fit, rng, n_sims)
                c = rec.iloc[0]
                # review check: never draft a player already kept or picked
                assert c["espn_id"] not in gone and c["espn_id"] not in took[a], f"{a} drafted unavailable {c['player']}"
                took[a].add(c["espn_id"])
                ros[a] = pd.concat([ros[a], pd.DataFrame([dict(pos=c["pos"], proj=c["proj"], pts=c["y"], real_vor=c["real_vor"])])], ignore_index=True)
                if a == "d5":
                    vor_sum["d5"] += float(c["real_vor"])
                rows.append(dict(season=s, round=int(me["round"]), assistant=a, player=c["player"], pos=c["pos"],
                                 proj=round(float(c["proj"]), 1), vor=round(float(c["vor"]), 1), real=round(float(c["y"]), 1),
                                 nick_player=me["player"], nick_pos=me["pos"]))
        res["seasons"][s] = dict(lineup={a: round(lineup_points(ros[a]), 1) for a in ros},
                                 vor_sum={k: round(v, 1) for k, v in vor_sum.items()},
                                 qbs={a: int((ros[a]["pos"] == "QB").sum()) for a in ros})
    return res, pd.DataFrame(rows)


def unit_gap(early: pd.Series, late: pd.Series, n=2000, seed=0) -> dict:
    """Mean early minus mean late, with a bootstrap 95% interval over units."""
    rng = np.random.default_rng(seed)
    e, l = early.to_numpy(float), late.to_numpy(float)
    b = [rng.choice(e, len(e)).mean() - rng.choice(l, len(l)).mean() for _ in range(n)] if len(e) and len(l) else [np.nan]
    return dict(gap=float(e.mean() - l.mean()) if len(e) and len(l) else float("nan"), ci_lo=float(np.percentile(b, 2.5)),
                ci_hi=float(np.percentile(b, 97.5)), n_early=int(len(e)), n_late=int(len(l)))


def d8() -> dict:
    """K and D/ST timing: points per rostered week (Weeks 1-13) of units drafted early (R1-13) against late (R14-15)."""
    dr = pd.read_csv(LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    rp = pd.read_csv(LEAGUE / "roster_points_espn_proj.csv", dtype={"espn_player_id": str},
                     usecols=["season", "scoring_period", "espn_player_id", "pos_id", "pts"])
    rp = rp[(rp["scoring_period"] <= 13) & rp["pos_id"].isin([5, 16])].drop_duplicates(["season", "scoring_period", "espn_player_id"])
    ppw = rp.groupby(["season", "espn_player_id"]).agg(ppw=("pts", "mean"), weeks=("pts", "size"), pos_id=("pos_id", "first")).reset_index()
    u = dr.merge(ppw, on=["season", "espn_player_id"], how="inner")
    u["pos"] = u["pos_id"].map({5: "K", 16: "DST"})
    res = {"units": int(len(u)), "by_round": {}}
    for pos in ("K", "DST"):
        x = u[u["pos"] == pos]
        r = unit_gap(x[x["round"] <= 13]["ppw"], x[x["round"] >= 14]["ppw"])
        r["passes"] = bool(r["gap"] >= 1.0 and r["ci_lo"] > 0)
        res[pos] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}
        res["by_round"][pos] = {int(k): round(float(v), 2) for k, v in x.groupby("round")["ppw"].mean().items()}
    k, d = res["K"]["passes"], res["DST"]["passes"]
    res["rule"] = ("K and D/ST may go in Rounds 12-13" if k and d else "D/ST may go in Round 13; K waits for Rounds 14-15" if d
                   else "K may go in Round 13; D/ST waits for Rounds 14-15" if k else "keep Rounds 14-15 for K and D/ST")
    res["note"] = "Points per week while rostered by any team in Weeks 1-13; dropped units leave the sample after the drop."
    return res


def d6(n_sims=200) -> dict:
    r, rows = replay(n_sims)
    S = r["seasons"]
    T = {k: round(sum(v["vor_sum"][k] for v in S.values()), 1) for k in ("d5", "nick", "best_ecr")}
    w = sum(v["vor_sum"]["d5"] > v["vor_sum"]["nick"] for v in S.values())
    rows[rows["assistant"] == "d5"].to_csv(OUT / "d6_picks.csv", index=False)
    return dict(seasons={s: v["vor_sum"] for s, v in S.items()}, total=T, assistant_beats_nick=f"{w} of 3",
                passes=bool(w >= 2 and T["d5"] > T["nick"]), simulator_offsets=r["simulator_offsets"],
                note="Realized VOR summed over Rounds 1-13 non-keeper picks, bench included.")


def d7(n_sims=200) -> dict:
    r, rows = replay(n_sims)
    S = r["seasons"]
    T = {a: round(sum(v["lineup"][a] for v in S.values()), 1) for a in ("d5", "d7", "nick")}
    w = sum(v["lineup"]["d7"] > v["lineup"]["d5"] for v in S.values())
    win = "d7" if (w >= 2 and T["d7"] > T["d5"]) else "d5"
    wn = sum(v["lineup"][win] > v["lineup"]["nick"] for v in S.values())
    rows.to_csv(OUT / "d7_picks.csv", index=False)
    return dict(seasons={s: dict(**v["lineup"], qbs=v["qbs"]) for s, v in S.items()}, total=T, d7_beats_d5=f"{w} of 3",
                assistant=win, winner_beats_nick=f"{wn} of 3", winner_beats_nick_total=bool(T[win] > T["nick"]),
                simulator_offsets=r["simulator_offsets"],
                note="Realized lineup points: best season-total lineup from Rounds 1-13 skill picks plus keepers. Review fixes applied Nov 28.")


# --------------------------------------------------------------------------
# D3: keepers (interim 2027 values from the latest dynasty consensus)
# --------------------------------------------------------------------------

def interim_2027() -> pd.DataFrame:
    """2027 board from the latest FantasyPros dynasty consensus, mapped to points with model A. Replace in July."""
    e = pd.read_parquet(require(FPECR), columns=["fp_page", "ecr_type", "scrape_date", "player", "id", "pos", "team", "ecr", "sd"])
    e = e[(e["ecr_type"] == "do") & e["pos"].isin(POOL)]
    e = e[e["scrape_date"] == e["scrape_date"].max()].sort_values("ecr").drop_duplicates("id").copy()
    e["season"] = 2027
    e["ecr_overall"] = e["ecr"].rank(method="first")
    e["pos_rank"] = e.groupby("pos")["ecr"].rank(method="first")
    e["log_pos_rank"] = np.log(e["pos_rank"])
    e["in_pool"] = e["pos_rank"] <= e["pos"].map(POOL)
    m = ids().dropna(subset=["fantasypros_id"]).drop_duplicates("fantasypros_id")
    e["id"] = e["id"].astype(str)
    e = e.merge(m[["fantasypros_id", "espn_id"]], left_on="id", right_on="fantasypros_id", how="left")
    d = pd.concat([frame(), e], ignore_index=True)
    d["A"] = project(d, 2027, "A")
    b = board(d, 2027)
    b["scrape_date"] = str(e["scrape_date"].iloc[0])
    return b


def keepers(team: int = 7) -> dict:
    rp = pd.read_csv(LEAGUE / "roster_points_espn_proj.csv", dtype={"espn_player_id": str})
    rp = rp[(rp["season"] == 2026) & (rp["team_id"] == team)]
    wk = int(rp["scoring_period"].max())
    roster = rp[rp["scoring_period"] == wk][["espn_player_id", "name"]].drop_duplicates()
    dr = pd.read_csv(LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    d26 = dr[dr["season"] == 2026].set_index("espn_player_id")
    b = interim_2027()
    # Slot value: projected VOR of the winning assistant's pick in that round (D7 if it won, else D5).
    win = json.loads((OUT / "d7.json").read_text())["assistant"] if (OUT / "d7.json").exists() else "d5"
    if win == "d7":
        slot = pd.read_csv(OUT / "d7_picks.csv").query("assistant == 'd7'").groupby("round")["vor"].mean()
    else:
        slot = pd.read_csv(OUT / "d6_picks.csv").groupby("round")["vor"].mean()
    out = []
    for r in roster.itertuples():
        if r.espn_player_id.startswith("-"):
            continue
        drafted = r.espn_player_id in d26.index
        rnd = int(d26.loc[r.espn_player_id, "round"]) if drafted else 15
        kept26 = bool(drafted and d26.loc[r.espn_player_id, "keeper"] == 1)
        x = b[b["espn_id"] == r.espn_player_id]
        vor = float(x["vor"].iloc[0]) if len(x) else np.nan
        sv = float(slot.get(rnd, slot.loc[slot.index.max()]))
        out.append(dict(player=r.name, round_cost=rnd, eligible=not kept26, proj_2027=round(float(x["proj"].iloc[0]), 1) if len(x) else None,
                        vor_2027=None if np.isnan(vor) else round(vor, 1), slot_vor=round(sv, 1),
                        surplus=None if np.isnan(vor) else round(keeper_surplus(vor, sv), 1)))
    k = pd.DataFrame(out).sort_values(["eligible", "surplus"], ascending=[False, False])
    el = k[k["eligible"] & k["surplus"].notna()].reset_index(drop=True)
    el["fee_if_this_many"] = [0, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160][:len(el)]
    k.to_csv(OUT / "keepers_2027_interim.csv", index=False)
    return dict(slot_source=win, roster_week=wk, dynasty_scrape=b["scrape_date"].iloc[0],
                slot_vor_by_round={int(k_): round(float(v), 1) for k_, v in slot.items()},
                note="Interim: 2027 values come from the latest dynasty consensus, not 2027 redraft rankings. Rounds 14-15 use round 13's slot value.",
                eligible=el.to_dict("records"), ineligible=k[~k["eligible"]]["player"].tolist())


# --------------------------------------------------------------------------
# live assistant (command line)
# --------------------------------------------------------------------------

def assist(slot: int, taken_csv: str | None = None, n: int = 10, n_sims: int = 300) -> pd.DataFrame:
    """Top D7 recommendations for the next pick of `slot`, given the picks made so far.

    taken_csv: columns `pick,espn_player_id` for every pick already made (keepers at their pick numbers).
    Uses the interim 2027 board until the July refresh replaces it.
    """
    b = interim_2027()
    taken = pd.read_csv(taken_csv, dtype={"espn_player_id": str}) if taken_csv else pd.DataFrame(columns=["pick", "espn_player_id"])
    cur = int(taken["pick"].max()) + 1 if len(taken) else 1
    mine = [p for p in range(1, 181) if snake_slot(p) == slot]
    my_now = next(p for p in mine if p >= cur)
    my_next = next((p for p in mine if p > my_now), None)
    picks = league_picks()
    fit = fit_sim(picks, _use_offsets())
    roster = b[b["espn_id"].isin(set(taken[taken["pick"].isin(mine)]["espn_player_id"]))][["pos", "proj"]]
    pool = b[~b["espn_id"].isin(set(taken["espn_player_id"])) & b["espn_id"].notna()]
    between = [] if my_next is None else [(p, (p - 1) // N_TEAMS + 1, snake_slot(p)) for p in range(my_now + 1, my_next)]
    rec = recommend_lineup(pool, between, {}, roster, fit, np.random.default_rng(0), n_sims)
    rec = rec.assign(pick=my_now, next_pick=my_next)
    return rec[["pick", "next_pick", "player", "pos", "team", "ecr_overall", "proj", "gain", "next_gain", "score"]].head(n)


# --------------------------------------------------------------------------
# Improvement #8: league pick-value curve and P(surplus > 0) for keepers
# --------------------------------------------------------------------------

def pick_value_curve(picks: pd.DataFrame):
    """Monotone (non-increasing) projected VOR by overall pick, fit on non-keeper picks.
    Fit on this league's own keeper drafts, so it already carries keeper inflation."""
    from sklearn.isotonic import IsotonicRegression
    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(picks["pick"], picks["vor"])
    return lambda p: float(iso.predict([p])[0])


def p_surplus(vor: float, slot_value: float, resid) -> float:
    """Chance the keeper's true VOR beats the slot value, from past projection errors."""
    r = np.asarray(resid, float)
    return float(np.mean(vor + r - slot_value > 0))


def keepers_v2(team: int = 7) -> dict:
    """Keeper surplus against the league pick-value curve; keep only with P(surplus > 0) of 0.7 or more."""
    d = frame()
    for s in (2023, 2024, 2025):
        m = d["season"] == s
        d.loc[m, "A"] = project(d, s, "A")[m]
    picks = league_picks()
    rows = []
    for s in (2023, 2024, 2025):
        b = board(d, s)
        b["espn_id"] = d.loc[b.index, "espn_id"]
        x = picks[(picks["season"] == s) & (picks["keeper"] == 0) & picks["pos"].isin(POOL)].merge(
            b[["espn_id", "vor"]], left_on="espn_player_id", right_on="espn_id", how="inner")
        rows.append(x[["season", "pick", "vor"]])
    pk = pd.concat(rows, ignore_index=True)
    curve = pick_value_curve(pk)
    # projection errors of model A by position, 2022-2025 test rows (outputs/draft/d1_rows.csv.gz)
    d1r = pd.read_csv(OUT / "d1_rows.csv.gz")
    resid = {p: (g["y"] - g["A"]).to_numpy() for p, g in d1r.groupby("pos")}
    k = pd.read_csv(OUT / "keepers_2027_interim.csv")
    ib = interim_2027()
    posmap = dict(zip(ib["player"], ib["pos"]))
    mid = lambda rnd: (rnd - 1) * N_TEAMS + 6.5  # 2027 slot unknown: a mid-round pick
    out = []
    for r in k.itertuples():
        if not r.eligible or pd.isna(r.vor_2027):
            continue
        pos = posmap.get(r.player)
        sv = curve(mid(r.round_cost))
        ps = p_surplus(r.vor_2027, sv, resid.get(pos, np.concatenate(list(resid.values()))))
        out.append(dict(player=r.player, pos=pos, round_cost=int(r.round_cost), vor_2027=r.vor_2027, slot_value=round(sv, 1),
                        surplus=round(r.vor_2027 - sv, 1), p_surplus=round(ps, 2), keep=bool(ps >= 0.7)))
    out = sorted(out, key=lambda x: -x["p_surplus"])
    curve_pts = {rnd: round(curve(mid(rnd)), 1) for rnd in range(1, 16)}
    return dict(picks_used=int(len(pk)), curve_mid_round=curve_pts, keepers=out,
                rule="keep only with P(surplus > 0) of 0.7 or more",
                note="Interim: 2027 VOR from the dynasty consensus; slot values at mid-round picks; errors from D1 model A, 2022-2025.")


def keeper_option_values(roster: pd.DataFrame) -> pd.Series:
    """2027 keeper option value per player (espn_player_id): E[max(0, VOR + error - slot value)], 0 if ineligible.
    Interim: dynasty-consensus VOR, league pick-value curve at a mid-round pick, D1 errors by position."""
    dr = pd.read_csv(LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    d26 = dr[dr["season"] == 2026].set_index("espn_player_id")
    ib = interim_2027()
    d = frame()
    for s in (2023, 2024, 2025):
        m = d["season"] == s
        d.loc[m, "A"] = project(d, s, "A")[m]
    picks = league_picks()
    rows = []
    for s in (2023, 2024, 2025):
        b = board(d, s)
        b["espn_id"] = d.loc[b.index, "espn_id"]
        x = picks[(picks["season"] == s) & (picks["keeper"] == 0) & picks["pos"].isin(POOL)].merge(
            b[["espn_id", "vor"]], left_on="espn_player_id", right_on="espn_id", how="inner")
        rows.append(x[["pick", "vor"]])
    curve = pick_value_curve(pd.concat(rows))
    d1r = pd.read_csv(OUT / "d1_rows.csv.gz")
    resid = {p: (g["y"] - g["A"]).to_numpy() for p, g in d1r.groupby("pos")}
    out = {}
    for pid in roster["espn_player_id"].astype(str):
        x = ib[ib["espn_id"] == pid]
        kept = pid in d26.index and d26.loc[pid, "keeper"] == 1
        if kept or x.empty:
            out[pid] = 0.0
            continue
        rnd = int(d26.loc[pid, "round"]) if pid in d26.index else 15
        sv = curve((rnd - 1) * N_TEAMS + 6.5)
        v = float(x["vor"].iloc[0]) + resid.get(x["pos"].iloc[0], np.concatenate(list(resid.values())))
        out[pid] = float(np.maximum(0, v - sv).mean())
    return pd.Series(out)


# --------------------------------------------------------------------------
# Keeper set (rule registered in docs/rules/keeper_set.md)
# --------------------------------------------------------------------------

FULL_WEEKS = 17
LATE_ROUNDS = (13, 14, 15)  # sparse skill picks: one pooled slot mean
KEEP_MAX = 4


def realized_vor(st: pd.DataFrame, starters_: dict, max_week: dict | None = None) -> pd.DataFrame:
    """Season VOR from weekly points: total over Weeks 1..w minus the k-th best total at the position (k = league
    starters), scaled by 17 / w. w is 17 unless `max_week` gives a season's last complete week (a partial season)."""
    max_week = max_week or {}
    pos = st.groupby("player_id")["position"].agg(lambda s: s.mode().iat[0])
    w = st["season"].map(lambda s: max_week.get(s, FULL_WEEKS))
    x = st[st["week"] <= w]
    t = x.groupby(["player_id", "season"], as_index=False).agg(total=("pts", "sum"))
    t["pos"] = t["player_id"].map(pos)
    t["weeks"] = t["season"].map(lambda s: max_week.get(s, FULL_WEEKS))
    rep = {}
    for (s, p), g in t.groupby(["season", "pos"]):
        if p in starters_:
            v = np.sort(g["total"].to_numpy())[::-1]
            k = int(round(starters_[p]))
            rep[(s, p)] = float(v[k - 1]) if len(v) >= k else float(v[-1])
    t["rep"] = [rep.get((s, p), np.nan) for s, p in zip(t["season"], t["pos"])]
    t["vor"] = (t["total"] - t["rep"]) * FULL_WEEKS / t["weeks"]
    return t


def november_dynasty(e: pd.DataFrame) -> pd.DataFrame:
    """Last November dynasty-overall scrape of each year, skill positions; it ranks players for the next season."""
    x = e[(e["ecr_type"] == "do") & e["fp_page"].str.contains("dynasty-overall") & e["pos"].isin(POOL)
          & (e["scrape_date"].str[5:7] == "11")].copy()
    last = x.groupby(x["scrape_date"].str[:4])["scrape_date"].transform("max")
    x = x[x["scrape_date"] == last].copy()
    x["season"] = x["scrape_date"].str[:4].astype(int) + 1
    x = x.sort_values("ecr").drop_duplicates(["season", "id"])
    x["pos_rank"] = x.groupby(["season", "pos"])["ecr"].rank(method="first").astype(int)
    return x.reset_index(drop=True)


def slot_means(p: pd.DataFrame) -> dict:
    """Mean max(0, VOR) of non-keeper skill picks by round (columns round, vor0); Rounds 13-15 pooled; NaN if none."""
    r = p["round"].where(~p["round"].isin(LATE_ROUNDS), LATE_ROUNDS[0])
    m = p["vor0"].groupby(r).mean()
    return {rnd: float(m.get(LATE_ROUNDS[0] if rnd in LATE_ROUNDS else rnd, np.nan)) for rnd in range(1, 16)}


def _slots_for(players, cost: dict) -> list:
    """Cost rounds of a keeper set: drafted players their round; undrafted ones 15, then 14 for each further one."""
    und = [p for p in players if cost.get(p) is None]
    return [cost[p] for p in players if cost.get(p) is not None] + [15 if i == 0 else 14 for i in range(len(und))]


def set_value(players, value: dict, cost: dict, slot: dict) -> float:
    """Sum of player values minus the slot values of the rounds the set costs."""
    return float(sum(value[p] for p in players) - sum(slot[r] for r in _slots_for(players, cost)))


def best_keeper_set(value: dict, cost: dict, slot: dict, k_max: int = KEEP_MAX) -> tuple:
    """Set of at most `k_max` players with the largest set value; a player joins only if he adds more than 0
    (ties go to the smaller set). Exhaustive over subsets."""
    import itertools
    names = sorted(p for p in value if not np.isnan(value[p]))
    best, best_v = (), 0.0
    for k in range(1, k_max + 1):
        for s in itertools.combinations(names, k):
            v = set_value(s, value, cost, slot)
            if v > best_v + 1e-9:
                best, best_v = s, v
    return tuple(sorted(best))


def v3_flags(S: dict, boot: dict, kstar: tuple) -> set:
    """Players in K*, plus any whose S is at least the weakest keeper's S minus the bootstrap SE of the difference."""
    if not kstar:
        return set()
    j = min(kstar, key=lambda p: S[p])
    out = set(kstar)
    for i in S:
        if i in out:
            continue
        se = float(np.std(np.asarray(boot[i]) - np.asarray(boot[j]), ddof=1))
        if S[i] >= S[j] - se:
            out.add(i)
    return out


def iso_value(pairs: pd.DataFrame):
    """E[max(0, VOR) | position, dynasty rank]: non-increasing isotonic fit on log rank, per position (pairs: pos,
    pos_rank, vor0). Returns f(pos, rank); NaN for a position with no pairs."""
    from sklearn.isotonic import IsotonicRegression
    fits = {p: IsotonicRegression(increasing=False, out_of_bounds="clip").fit(np.log(g["pos_rank"].to_numpy(float)),
                                                                                g["vor0"].to_numpy(float))
            for p, g in pairs.groupby("pos")}
    return lambda pos, rank: float(fits[pos].predict([np.log(float(rank))])[0]) if pos in fits else float("nan")


YOUNG_AGE = 24


def forward_residuals(pairs: pd.DataFrame, seasons) -> pd.DataFrame:
    """Realized minus predicted max(0, VOR) for each season in `seasons`, the fit using earlier seasons only."""
    out = []
    for s in seasons:
        tr, te = pairs[pairs["season"] < s], pairs[pairs["season"] == s]
        if tr.empty or te.empty:
            continue
        f = iso_value(tr)
        out.append(te.assign(pred=[f(p, r) for p, r in zip(te["pos"], te["pos_rank"])]))
    r = pd.concat(out, ignore_index=True)
    r["resid"] = r["vor0"] - r["pred"]
    return r.dropna(subset=["resid"])


def young_bias(resid: pd.DataFrame, age_max: int = YOUNG_AGE) -> float:
    """Mean residual of players aged `age_max` or younger minus the mean of older players."""
    y = resid["age"] <= age_max
    return float(resid.loc[y, "resid"].mean() - resid.loc[~y & resid["age"].notna(), "resid"].mean())


def boot_surplus(pairs: pd.DataFrame, picks: pd.DataFrame, players: pd.DataFrame, resid: pd.DataFrame | None = None,
                 n: int = 1000, seed: int = 0) -> tuple[dict, dict]:
    """Surplus S (player value - slot value, plus the young-player bias for `young` players) and `n` bootstrap
    draws per player. Each draw resamples fit pairs within position, slot picks within round bucket, and residual
    rows within age group. players: key, pos, pos_rank, cost (round; 15 if undrafted), young."""
    rng = np.random.default_rng(seed)

    def one(pp, pk, rs):
        f, sl = iso_value(pp), slot_means(pk)
        bias = young_bias(rs) if rs is not None else 0.0
        return {r.key: f(r.pos, r.pos_rank) - sl[int(r.cost)] + (bias if r.young else 0.0) for r in players.itertuples()}

    def rs_(df, by):
        idx = [ix[rng.integers(0, len(ix), len(ix))] for ix in df.groupby(by).indices.values()]
        return df.iloc[np.concatenate(idx)]

    S = one(pairs, picks, resid)
    bucket = picks["round"].where(~picks["round"].isin(LATE_ROUNDS), LATE_ROUNDS[0])
    draws = {k: np.empty(n) for k in S}
    for b in range(n):
        pp = rs_(pairs, "pos")
        pk = rs_(picks.assign(_b=bucket), "_b")
        rs = None if resid is None else rs_(resid.assign(_y=resid["age"] <= YOUNG_AGE), "_y")
        for k, v in one(pp, pk, rs).items():
            draws[k][b] = v
    return S, draws


def v2_choice(p_surplus_: dict, k: int, cutoff: float = 0.70) -> tuple:
    """The P(surplus > 0) rule at a set size: the top `k` players at or above the cutoff."""
    ok = sorted((p for p, v in p_surplus_.items() if v >= cutoff), key=lambda p: -p_surplus_[p])
    return tuple(ok[:k])


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    cmd = argv[0] if argv else "d1"
    if cmd == "assist":
        import argparse
        a = argparse.ArgumentParser(prog="draft assist")
        a.add_argument("--slot", type=int, required=True)
        a.add_argument("--taken")
        o = a.parse_args(argv[1:])
        print(assist(o.slot, o.taken).round(1).to_string(index=False))
        return 0
    res = {"d1": d1, "d2": d2, "d4": d4, "d6": d6, "keepers": keepers, "d7": d7, "d8": d8, "keepers_v2": keepers_v2}[cmd]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{cmd}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
