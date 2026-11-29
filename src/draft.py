"""2027 draft model (plan and pass rules: docs/draft_model.md).

    python -I -c "import sys; sys.path.insert(0, '.'); from src.draft import main; main(['d1'])"

Steps: d1 (season projection backtest), d2 (VOR board), d4 (simulator test), d6 (assistant replay), keepers,
d7_v2 (bench picks), d4_rookie (rookie offset), keeper_forecast (rival keepers; docs/rules/).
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


def lineup_points_draws(pos: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """lineup_points for every draw at once: `pts` is players x draws; returns one lineup total per draw."""
    pos, pts = np.asarray(pos), np.asarray(pts, float)
    tot, left = np.zeros(pts.shape[1] if pts.ndim == 2 else 0), []
    for p, k in SLOTS.items():
        m = pts[pos == p]
        if not len(m):
            continue
        srt = -np.sort(-m, axis=0)
        tot += srt[:k].sum(0)
        if p != "QB" and len(srt) > k:
            left.append(srt[k:])
    if left:
        tot += np.concatenate(left).max(0)
    return tot


def band_of(pos: str, pos_rank: float) -> int:
    """Pool-rank band: the position's pool depth split in thirds; past the pool counts as the last band."""
    third = POOL[pos] / 3
    return int(min((max(float(pos_rank), 1.0) - 1) // third, 2))


def resid_table(d1rows: pd.DataFrame, exclude_season: int) -> dict:
    """D1 model A residuals (actual minus A) by (position, band), the replay season left out."""
    x = d1rows[d1rows["season"] != exclude_season]
    bands = [band_of(p, r) for p, r in zip(x["pos"], x["pos_rank"])]
    return {k: g.to_numpy(float) for k, g in (x["y"] - x["A"]).groupby([x["pos"].to_numpy(), bands])}


def draw_points(proj: float, resid: np.ndarray, rng, n: int) -> np.ndarray:
    """Season-point draws: projection plus a sampled past residual, clipped at 0."""
    return np.clip(proj + rng.choice(np.asarray(resid, float), n), 0.0, None)


def keeper_cost_rounds(prior_rounds: list) -> list:
    """Cost round of each of one team's keepers, in order. A drafted keeper costs his prior-year round. Undrafted
    keepers (None) cost Round 15, and a team's second costs Round 14 (4 of 4 cases in drafts.csv, 2024-2026); each
    further one takes the next earlier round the team's keepers don't already use (not observed)."""
    out = []
    drafted = [None if (r is None or pd.isna(r)) else int(r) for r in prior_rounds]
    used = {r for r in drafted if r is not None}
    for r in drafted:
        if r is None:
            r = 15
            while r in used and r > 1:
                r -= 1
            used.add(r)
        out.append(r)
    return out


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def ids() -> pd.DataFrame:
    return pd.read_csv(require(IDS), usecols=["fantasypros_id", "gsis_id", "espn_id", "birthdate", "name", "position",
                                              "draft_year"], dtype=str)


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
    e = e.merge(m[["fantasypros_id", "gsis_id", "espn_id", "birthdate", "draft_year"]], left_on="id", right_on="fantasypros_id", how="left")
    e["rookie"] = pd.to_numeric(e["draft_year"], errors="coerce") == e["season"]
    return e[["season", "player", "pos", "team", "ecr", "sd", "ecr_overall", "pos_rank", "gsis_id", "espn_id", "birthdate", "rookie"]]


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
    dr = dr.merge(i[["espn_id", "position", "draft_year"]], left_on="espn_player_id", right_on="espn_id", how="left")
    dr["pos"] = dr["position"].replace({"PK": "K"})
    dr.loc[dr["espn_player_id"].str.startswith("-"), "pos"] = "DST"
    e = preseason_ecr().dropna(subset=["espn_id"])
    dr = dr.merge(e[["season", "espn_id", "ecr_overall", "player", "pos"]].rename(columns={"pos": "ecr_pos"}),
                  on=["season", "espn_id"], how="left")
    dr["pos"] = dr["ecr_pos"].fillna(dr["pos"])  # the ID map has some wrong positions ("XX"); FantasyPros' is current
    dr["rookie"] = pd.to_numeric(dr["draft_year"], errors="coerce") == dr["season"]
    return dr.drop(columns=["espn_id", "position", "ecr_pos", "draft_year"])


def rookie_offset(sk: pd.DataFrame, off: dict) -> float:
    """Median of (pick - ECR - position offset) over rookie picks; 0 if there are none (docs/rules/rookie_offset.md)."""
    r = sk[sk["rookie"].astype(bool)]
    if r.empty:
        return 0.0
    return float((r["pick"] - r["ecr_overall"] - r["pos"].map(off).fillna(0)).median())


def fit_sim(picks: pd.DataFrame, offsets: bool = True, rookie: bool = False) -> dict:
    sk = picks[(picks["keeper"] == 0) & picks["pos"].isin(POOL) & picks["ecr_overall"].notna()]
    off = position_offsets(sk.rename(columns={"ecr_overall": "ecr"})) if offsets else {p: 0.0 for p in POOL}
    roff = rookie_offset(sk, off) if rookie else 0.0
    resid = sk["pick"] - (sk["ecr_overall"] + sk["pos"].map(off).fillna(0))
    if rookie:
        resid = resid - roff * sk["rookie"].astype(float)
    grp = pd.cut(sk["round"], [0, 3, 8, 15])
    sd = {str(k): float(1.4826 * (v - v.median()).abs().median()) for k, v in resid.groupby(grp, observed=True)}
    nonskill = picks.assign(ns=~picks["pos"].isin(POOL)).groupby("round")["ns"].mean().to_dict()
    out = dict(off=off, sd=sd, kdst=nonskill, cap={"QB": 3, "TE": 3})
    if rookie:
        out["rookie_off"] = roff
    return out


def _sd_for(rnd, sd):
    for k, v in sd.items():
        lo, hi = [float(x) for x in k.strip("(]").split(",")]
        if lo < rnd <= hi:
            return max(v, 1.0)
    return max(list(sd.values())[-1], 1.0)


def simulate_window(pool: pd.DataFrame, picks_between: list, team_counts: dict, fit: dict, rng, n_sims=400) -> np.ndarray:
    """Probability each pool player is taken by other teams during `picks_between` [(pick, round, team_id)]."""
    base = (pool["ecr_overall"] + pool["pos"].map(fit["off"]).fillna(0)).to_numpy(float)
    if fit.get("rookie_off") and "rookie" in pool:
        base = base + fit["rookie_off"] * pool["rookie"].fillna(False).astype(float).to_numpy()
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
    out["next_proj"] = nb
    out["next_gain"] = [gain(p, v) if v > 0 else 0.0 for p, v in zip(out["pos"], nb)]
    out["score"] = [vona(a, b) for a, b in zip(out["gain"], out["next_gain"])]
    for p in ("QB", "TE"):
        if (roster["pos"] == p).sum() >= 2 if len(roster) else False:
            out = out[out["pos"] != p]
    # Ties (isotonic projections share values within rank blocks) go to the better consensus rank.
    return out.sort_values(["score", "gain", "ecr_overall"], ascending=[False, False, True])


BENCH_EPS = 1.0   # docs/rules/d7_v2.md: a pick is a bench pick when D7's top projected gain is under 1 point
N_DRAWS = 500


def recommend_lineup_v2(pool, between_next, team_counts, roster, fit, rng, n_sims=200, draws_fn=None, eps=BENCH_EPS):
    """D7 v2 (docs/rules/d7_v2.md): D7's order, except at a bench pick (D7's top gain under `eps`), where each candidate is
    scored by his expected lineup gain over error draws minus that of a stand-in at the expected next-best projection.
    `roster` has pos, proj, pos_rank; `draws_fn(pos, proj, pos_rank)` returns one array of season-point draws."""
    rec = recommend_lineup(pool, between_next, team_counts, roster[["pos", "proj"]], fit, rng, n_sims)
    if rec.empty or float(rec.iloc[0]["gain"]) >= eps:
        return rec.assign(bench_pick=False)
    rd = [draws_fn(p, v, r) for p, v, r in zip(roster["pos"], roster["proj"], roster["pos_rank"])]
    rpos = roster["pos"].to_numpy()
    first = draws_fn(rec.iloc[0]["pos"], float(rec.iloc[0]["proj"]), rec.iloc[0]["pos_rank"])
    rd = np.vstack(rd) if rd else np.zeros((0, len(first)))
    base = lineup_points_draws(rpos, rd)
    def exp_gain(pos, d):
        return float((lineup_points_draws(np.append(rpos, pos), np.vstack([rd, d])) - base).mean())
    g, ng = [], []
    for pos, v, r, nxt in zip(rec["pos"], rec["proj"], rec["pos_rank"], rec["next_proj"]):
        g.append(exp_gain(pos, draws_fn(pos, float(v), r)))
        ng.append(exp_gain(pos, draws_fn(pos, float(nxt), r)) if nxt > 0 else 0.0)
    out = rec.rename(columns={"score": "score_d7"}).assign(exp_gain=g, exp_next_gain=ng, bench_pick=True)
    out["score"] = out["exp_gain"] - out["exp_next_gain"]
    return out.sort_values(["score", "gain", "ecr_overall"], ascending=[False, False, True])


def _use_offsets() -> bool:
    """D4's registered choice: league position offsets only if the league-fit simulator won."""
    f = OUT / "d4.json"
    return f.exists() and json.loads(f.read_text())["simulator"] == "league"


def _use_rookie(out: Path = OUT) -> bool:
    """docs/rules/rookie_offset.md: the live assistant adds the rookie offset only if d4_rookie adopted it.
    The D6/D7 replays don't use it (they keep the simulator their rules were decided with)."""
    f = out / "d4_rookie.json"
    return f.exists() and bool(json.loads(f.read_text())["adopt"])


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


def replay(n_sims=200, seed=2, assistants=("d5", "d7")) -> tuple[dict, pd.DataFrame]:
    """D6 and D7 replays of Nick's 2023-2025 drafts. Keepers sit on rosters and off the pool from the start.
    "d7v2" (docs/rules/d7_v2.md) draws from its own generator, so adding it leaves the D5 and D7 picks unchanged."""
    picks = league_picks()
    boards = _replay_boards()
    rng = np.random.default_rng(seed)
    rng2 = np.random.default_rng(seed + 1000)
    d1rows = pd.read_csv(OUT / "d1_rows.csv.gz") if "d7v2" in assistants else None
    res, rows = {"simulator_offsets": _use_offsets(), "seasons": {}}, []
    for s, b in boards.items():
        if d1rows is not None:
            R = resid_table(d1rows, exclude_season=s)
            Rpos = {p_: np.concatenate([v for k, v in R.items() if k[0] == p_]) for p_ in POOL}
            draws_fn = lambda pos, proj, pr, R=R, Rpos=Rpos: draw_points(
                proj, R.get((pos, band_of(pos, pr if pd.notna(pr) else 999)), Rpos[pos]), rng2, N_DRAWS)
        fit = fit_sim(picks[picks["season"] != s], _use_offsets())
        dr = picks[picks["season"] == s].sort_values("pick")
        info = lambda pid: b[b["espn_id"] == pid]
        def entry(pid, pos):
            x = info(pid)
            return dict(pos=pos, proj=float(x["proj"].iloc[0]) if len(x) else 0.0, pts=float(x["y"].iloc[0]) if len(x) else 0.0,
                        real_vor=float(x["real_vor"].iloc[0]) if len(x) else 0.0,
                        pos_rank=float(x["pos_rank"].iloc[0]) if len(x) else 999.0)
        my_keep = dr[(dr["team_id"] == 7) & (dr["keeper"] == 1) & (dr["round"] <= 13) & dr["pos"].isin(POOL)]
        keep_rows = [entry(r.espn_player_id, r.pos) for r in my_keep.itertuples()]
        ros = {k: pd.DataFrame(keep_rows, columns=["pos", "proj", "pts", "real_vor", "pos_rank"]) for k in (*assistants, "nick")}
        took = {a: set() for a in assistants}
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
            for a in assistants:
                pool = base_pool[~base_pool["espn_id"].isin(took[a])]
                if a == "d5":
                    rec = recommend(pool, between, tc, ros[a]["pos"].value_counts().to_dict(), fit, rng, n_sims)
                elif a == "d7":
                    rec = recommend_lineup(pool, between, tc, ros[a][["pos", "proj"]], fit, rng, n_sims)
                else:
                    rec = recommend_lineup_v2(pool, between, tc, ros[a][["pos", "proj", "pos_rank"]], fit, rng2, n_sims,
                                              draws_fn=draws_fn)
                c = rec.iloc[0]
                # review check: never draft a player already kept or picked
                assert c["espn_id"] not in gone and c["espn_id"] not in took[a], f"{a} drafted unavailable {c['player']}"
                took[a].add(c["espn_id"])
                ros[a] = pd.concat([ros[a], pd.DataFrame([dict(pos=c["pos"], proj=c["proj"], pts=c["y"], real_vor=c["real_vor"],
                                                               pos_rank=c["pos_rank"])])], ignore_index=True)
                if a == "d5":
                    vor_sum["d5"] += float(c["real_vor"])
                rows.append(dict(season=s, round=int(me["round"]), assistant=a, player=c["player"], pos=c["pos"],
                                 proj=round(float(c["proj"]), 1), vor=round(float(c["vor"]), 1), real=round(float(c["y"]), 1),
                                 nick_player=me["player"], nick_pos=me["pos"], gain=round(float(c.get("gain", np.nan)), 1),
                                 bench_pick=bool(c.get("bench_pick", False))))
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


def d7_v2(n_sims=200) -> dict:
    """D7 v2 replay and rule (docs/rules/d7_v2.md)."""
    r, rows = replay(n_sims, assistants=("d5", "d7", "d7v2"))
    S = r["seasons"]
    T = {a: round(sum(v["lineup"][a] for v in S.values()), 1) for a in ("d5", "d7", "d7v2", "nick")}
    beats = {s: bool(v["lineup"]["d7v2"] - v["lineup"]["nick"] > 0.1) for s, v in S.items()}
    w = sum(beats.values())
    v2 = rows[rows["assistant"] == "d7v2"]
    bench = v2[v2["bench_pick"]]
    passes = bool(w >= 2 and T["d7v2"] - T["nick"] > 0.1)
    rows.to_csv(OUT / "d7_v2_picks.csv", index=False)
    return dict(seasons={s: dict(**v["lineup"], qbs=v["qbs"]) for s, v in S.items()}, total=T,
                d7_check=dict(expected=4365.7, got=T["d7"], ok=bool(abs(T["d7"] - 4365.7) <= 0.1)),
                v2_beats_nick=f"{w} of 3", v2_beats_nick_by_season=beats, v2_beats_nick_total=bool(T["d7v2"] - T["nick"] > 0.1),
                v2_beats_d7=f"{sum(v['lineup']['d7v2'] > v['lineup']['d7'] for v in S.values())} of 3",
                live_picks=int(len(v2)), bench_picks=int(len(bench)), bench_picks_by_season={int(k): int(x) for k, x in bench.groupby("season").size().items()},
                bench_pos=bench["pos"].value_counts().to_dict(),
                d7_pos_at_bench_picks=rows[(rows["assistant"] == "d7") & rows.set_index(["season", "round"]).index.isin(
                    bench.set_index(["season", "round"]).index)]["pos"].value_counts().to_dict(),
                passes=passes, assistant="d7v2" if passes else "d7", n_draws=N_DRAWS, bench_eps=BENCH_EPS,
                note="Realized lineup points, Rounds 1-13 skill picks plus keepers. v2 differs from D7 only at bench picks.")


def d4_rookie(n_sims=300) -> dict:
    """D4 league-fit simulator with and without the rookie offset, same seed per window (docs/rules/rookie_offset.md)."""
    picks = league_picks()
    e = preseason_ecr()
    res = {"seasons": {}, "counts": {}}
    sk = picks[(picks["keeper"] == 0) & picks["pos"].isin(POOL) & picks["ecr_overall"].notna()]
    for s in (2023, 2024, 2025, 2026):
        tr, dr = picks[picks["season"] != s], picks[picks["season"] == s].sort_values("pick")
        fits = {"league": fit_sim(tr, True), "rookie": fit_sim(tr, True, rookie=True)}
        pool_all = e[(e["season"] == s) & (e["ecr_overall"] <= 200)].copy()
        res["counts"][s] = dict(rookie_picks=int(sk[sk["season"] == s]["rookie"].sum()), rookies_in_pool=int(pool_all["rookie"].sum()),
                                rookie_off_fit=round(fits["rookie"]["rookie_off"], 2))
        ll = {k: [] for k in fits}
        for prev, pk, live in live_windows(dr):
            between = list(zip(live["pick"], live["round"], live["team_id"]))
            if not between:
                continue
            gone, tc = _state(dr, prev)
            pool = pool_all[~pool_all["espn_id"].isin(gone)].reset_index(drop=True)
            y = pool["espn_id"].isin(set(live["espn_player_id"])).to_numpy()
            for k, f in fits.items():
                q = np.clip(simulate_window(pool, between, tc, f, np.random.default_rng(s * 1000 + pk), n_sims), 0.005, 0.995)
                ll[k].extend(list(-(y * np.log(q) + (1 - y) * np.log(1 - q))))
        r = {k: round(float(np.mean(v)), 4) for k, v in ll.items()}
        r["rookie_better"] = bool(r["rookie"] < r["league"])
        res["seasons"][s] = r
    w = sum(v["rookie_better"] for v in res["seasons"].values())
    res["rookie_wins"] = f"{w} of 4"
    res["adopt"] = bool(w >= 3)
    res["rookie_off_all_seasons"] = round(fit_sim(picks, True, rookie=True)["rookie_off"], 2)
    return res


# --------------------------------------------------------------------------
# Rival keeper forecast (docs/rules/keeper_forecast.md)
# --------------------------------------------------------------------------

KF = ["lecr", "lc", "undrafted"]


def keeper_candidates(roster: pd.DataFrame, prev: pd.DataFrame, ecr: dict) -> pd.DataFrame:
    """Keeper candidates from end-of-season rosters: no D/STs, no player kept last season. Cost is last season's draft
    round (undrafted: 15); consensus rank 400 when unranked."""
    r = roster[~roster["espn_player_id"].astype(str).str.startswith("-")].copy()
    pv = prev.set_index("espn_player_id")
    if not pv.index.is_unique:
        raise ValueError("draft rows repeat a player")
    r = r[r["espn_player_id"].map(pv["keeper"]).fillna(0) != 1].copy()
    rnd = r["espn_player_id"].map(pv["round"])
    r["undrafted"] = rnd.isna().astype(int)
    r["cost"] = rnd.fillna(15).astype(int)
    r["ecr"] = r["espn_player_id"].map(ecr).astype(float).fillna(400.0)
    r["lecr"] = np.log(r["ecr"])
    r["lc"] = np.log((r["cost"] - 1) * N_TEAMS + 6.5)
    return r.reset_index(drop=True)


def name_keepers(c: pd.DataFrame, counts: dict, col: str) -> pd.DataFrame:
    """Each team's `counts[team]` candidates with the highest `col`."""
    out = [g.nlargest(int(counts.get(t, 0)), col) for t, g in c.groupby("team_id")]
    return pd.concat(out) if out else c.iloc[:0]


def _half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def count_from_probs(c: pd.DataFrame) -> dict:
    """Predicted keepers per team: summed probabilities, rounded half up."""
    return {t: _half_up(float(v)) for t, v in c.groupby("team_id")["p"].sum().items()}


def recall_precision(named: set, actual: set) -> tuple[float, float]:
    hit = len(named & actual)
    return (hit / len(actual) if actual else float("nan"), hit / len(named) if named else float("nan"))


def assign_keeper_costs(named: pd.DataFrame) -> pd.DataFrame:
    """Cost rounds of a predicted keeper set, by team; undrafted keepers in order of probability (keeper_cost_rounds)."""
    out = []
    for _, g in named.sort_values(["team_id", "p"], ascending=[True, False]).groupby("team_id", sort=False):
        g = g.copy()
        g["cost_round"] = keeper_cost_rounds([None if u else c for c, u in zip(g["cost"], g["undrafted"])])
        out.append(g)
    return pd.concat(out) if out else named.assign(cost_round=pd.Series(dtype=int))


def _keeper_frames() -> pd.DataFrame:
    """Candidates and outcomes for 2024-2026: final roster of the season before, that season's preseason consensus."""
    dr = pd.read_csv(LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    rw = pd.read_csv(LEAGUE / "rosters_weekly.csv", dtype={"espn_player_id": str})
    e = preseason_ecr().dropna(subset=["espn_id"])
    out = []
    for Y in (2024, 2025, 2026):
        prev = rw[rw["season"] == Y - 1]
        fin = prev[prev["scoring_period"] == prev["scoring_period"].max()][["team_id", "espn_player_id"]]
        if fin.duplicated().any():
            raise ValueError(f"{Y - 1} final roster repeats a player")
        ey = e[e["season"] == Y].sort_values("ecr_overall").drop_duplicates("espn_id")
        c = keeper_candidates(fin, dr[dr["season"] == Y - 1], dict(zip(ey["espn_id"], ey["ecr_overall"])))
        act = dr[(dr["season"] == Y) & (dr["keeper"] == 1)]
        a = set(zip(act["team_id"], act["espn_player_id"]))
        c["y"] = [int((t, p_) in a) for t, p_ in zip(c["team_id"], c["espn_player_id"])]
        c["season"] = Y
        out.append(c)
    return pd.concat(out, ignore_index=True), dr


def keeper_forecast() -> dict:
    """Leave-one-season-out backtest (Tests A and B), then the 2027 rival forecast."""
    from sklearn.linear_model import LogisticRegression
    A, dr = _keeper_frames()
    teams = sorted(dr["team_id"].unique())
    keep = dr[dr["keeper"] == 1]
    res = {"candidates": {int(k): int(v) for k, v in A.groupby("season").size().items()},
           "actual": {int(k): int(v) for k, v in keep.groupby("season").size().items()},
           "actual_among_candidates": int(A["y"].sum()),
           "actual_keepers_unranked": int(((A["y"] == 1) & (A["ecr"] == 400)).sum()), "seasons": {}}
    tot = dict(a_hit=0, base_hit=0, b_named=0, b_hit=0, mae_model=0.0, mae_base=0.0, n_actual=0, team_seasons=0)
    rows = []
    for Y in (2024, 2025, 2026):
        tr, te = A[A["season"] != Y], A[A["season"] == Y].copy()
        m = LogisticRegression().fit(tr[KF], tr["y"])
        te["p"] = m.predict_proba(te[KF])[:, 1]
        act = keep[keep["season"] == Y]
        actual = set(zip(act["team_id"], act["espn_player_id"]))
        k_true = act.groupby("team_id").size().to_dict()
        named_a = name_keepers(te, k_true, "p")
        base = name_keepers(te.assign(neg=-te["ecr"]), k_true, "neg")
        k_hat = count_from_probs(te)
        tr_keep = keep[keep["season"].isin(tr["season"].unique())]
        k_base = _half_up(len(tr_keep) / (N_TEAMS * tr["season"].nunique()))
        named_b = name_keepers(te, k_hat, "p")
        sa = lambda n: set(zip(n["team_id"], n["espn_player_id"]))
        mae_m = float(np.mean([abs(k_hat.get(t, 0) - k_true.get(t, 0)) for t in teams]))
        mae_b = float(np.mean([abs(k_base - k_true.get(t, 0)) for t in teams]))
        rb, pb = recall_precision(sa(named_b), actual)
        res["seasons"][Y] = dict(actual=len(actual), a_found=len(sa(named_a) & actual), baseline_found=len(sa(base) & actual),
                                 sum_p=round(float(te["p"].sum()), 1), b_named=len(named_b), b_found=len(sa(named_b) & actual),
                                 b_recall=round(rb, 3), b_precision=round(pb, 3), count_mae_model=round(mae_m, 3),
                                 count_mae_baseline=round(mae_b, 3), count_baseline=k_base)
        tot["a_hit"] += len(sa(named_a) & actual)
        tot["base_hit"] += len(sa(base) & actual)
        tot["b_named"] += len(named_b)
        tot["b_hit"] += len(sa(named_b) & actual)
        tot["mae_model"] += mae_m * len(teams)
        tot["mae_base"] += mae_b * len(teams)
        tot["n_actual"] += len(actual)
        tot["team_seasons"] += len(teams)
        te["named_a"] = [(t, p_) in sa(named_a) for t, p_ in zip(te["team_id"], te["espn_player_id"])]
        te["named_b"] = [(t, p_) in sa(named_b) for t, p_ in zip(te["team_id"], te["espn_player_id"])]
        rows.append(te)
    pd.concat(rows).to_csv(OUT / "keeper_forecast_backtest.csv", index=False)
    n = tot["n_actual"]
    a_pass = bool(tot["a_hit"] >= 0.7 * n and tot["a_hit"] > tot["base_hit"])
    mae_m, mae_b = tot["mae_model"] / tot["team_seasons"], tot["mae_base"] / tot["team_seasons"]
    rec, prec = tot["b_hit"] / n, tot["b_hit"] / tot["b_named"] if tot["b_named"] else float("nan")
    b_pass = bool(mae_m < mae_b and rec >= 0.6 and prec >= 0.6)
    res["test_a"] = dict(found=tot["a_hit"], baseline_found=tot["base_hit"], actual=n, share=round(tot["a_hit"] / n, 3),
                         baseline_share=round(tot["base_hit"] / n, 3), passes=a_pass)
    res["test_b"] = dict(count_mae_model=round(mae_m, 3), count_mae_baseline=round(mae_b, 3), named=tot["b_named"], found=tot["b_hit"],
                         recall=round(rec, 3), precision=round(prec, 3), team_seasons=tot["team_seasons"], passes=b_pass)
    res["status"] = "A and B pass" if a_pass and b_pass else "A passes, B fails" if a_pass else "A fails"
    m = LogisticRegression().fit(A[KF], A["y"])
    res["coef"] = {k: round(float(v), 3) for k, v in zip(KF, m.coef_[0])}
    res["intercept"] = round(float(m.intercept_[0]), 3)
    res["forecast_2027"] = rival_keepers_2027(m, res["status"])
    return res


def rival_keepers_2027(model, status: str, team: int = 7) -> dict:
    """Apply the keeper model to rivals' Week 13 rosters with the interim 2027 consensus (outputs/draft/rival_keepers_2027.csv)."""
    lv = pd.read_csv(LEAGUE / "rosters_live_2026_wk13.csv", dtype={"espn_player_id": str})
    if lv.duplicated(["team_id", "espn_player_id"]).any():
        raise ValueError("live rosters repeat a player")
    dr = pd.read_csv(LEAGUE / "drafts.csv", dtype={"espn_player_id": str})
    b = interim_2027().dropna(subset=["espn_id"]).sort_values("ecr_overall").drop_duplicates("espn_id")
    skill = lv[lv["pos"].isin(POOL)]
    unmatched = float((~skill["espn_player_id"].isin(set(b["espn_id"]))).mean())
    c = keeper_candidates(lv[lv["team_id"] != team], dr[dr["season"] == 2026], dict(zip(b["espn_id"], b["ecr_overall"])))
    c["p"] = model.predict_proba(c[KF])[:, 1]
    k_hat = count_from_probs(c)
    named = assign_keeper_costs(name_keepers(c, k_hat, "p")) if status == "A and B pass" else c.iloc[:0].assign(cost_round=0)
    c = c.merge(named[["team_id", "espn_player_id", "cost_round"]], on=["team_id", "espn_player_id"], how="left")
    c["predicted_keeper"] = c["cost_round"].notna() if status == "A and B pass" else pd.NA
    c["team_expected_keepers"] = c["team_id"].map(c.groupby("team_id")["p"].sum()).round(2)
    c["status"] = status
    c = c.rename(columns={"cost": "draft_round_2026", "ecr": "ecr_2027_interim", "p": "p_keep"}).sort_values(
        ["team_id", "p_keep"], ascending=[True, False])
    cols = ["team_id", "espn_player_id", "name", "pos", "draft_round_2026", "undrafted", "ecr_2027_interim", "p_keep",
            "predicted_keeper", "cost_round", "team_expected_keepers", "status"]
    c[cols].round({"p_keep": 3}).to_csv(OUT / "rival_keepers_2027.csv", index=False)
    pk = c[c["predicted_keeper"] == True] if status == "A and B pass" else c.iloc[:0]  # noqa: E712
    return dict(candidates=int(len(c)), skill_rows_without_2027_rank=round(unmatched, 3), expected_keepers=round(float(c["p_keep"].sum()), 1),
                predicted_counts={int(k): int(v) for k, v in k_hat.items()}, named=int(len(pk)),
                named_by_cost_round={int(k): int(v) for k, v in pk["cost_round"].value_counts().sort_index().items()},
                top=pk.sort_values("p_keep", ascending=False)[["team_id", "name", "pos", "cost_round", "ecr_2027_interim", "p_keep"]]
                .round(3).head(40).to_dict("records"))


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
    e = e.merge(m[["fantasypros_id", "espn_id", "draft_year"]], left_on="id", right_on="fantasypros_id", how="left")
    e["rookie"] = pd.to_numeric(e["draft_year"], errors="coerce") == 2027  # empty until the ID map carries the 2027 class
    d = pd.concat([frame(), e.drop(columns=["draft_year"])], ignore_index=True)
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
        # A team's second undrafted keeper costs Round 14 (keeper_cost_rounds); slot values for Rounds 14-15 are equal here.
        second = keeper_cost_rounds([None, None])[1] if not drafted else rnd
        out.append(dict(player=r.name, round_cost=rnd, round_cost_if_second_undrafted=second, eligible=not kept26, proj_2027=round(float(x["proj"].iloc[0]), 1) if len(x) else None,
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
    fit = fit_sim(picks, _use_offsets(), rookie=_use_rookie())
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
    res = {"d1": d1, "d2": d2, "d4": d4, "d6": d6, "keepers": keepers, "d7": d7, "d8": d8, "keepers_v2": keepers_v2,
           "d7_v2": d7_v2, "d4_rookie": d4_rookie, "keeper_forecast": keeper_forecast}[cmd]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{cmd}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
