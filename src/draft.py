"""2027 draft model (plan and pass rules: docs/draft_model.md).

    python -I -c "import sys; sys.path.insert(0, '.'); from src.draft import main; main(['d1'])"

Steps: d1 (season projection backtest), d2 (VOR board), d4 (simulator test), d6 (assistant replay), keepers.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "draft"
LEAGUE = ROOT / "data" / "history" / "league"
FPECR = Path("/tmp/dp/fpecr.parquet")          # untrusted download, read with python -I
IDS = Path("/tmp/src/ids/db_playerids.csv")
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
    return pd.read_csv(IDS, usecols=["fantasypros_id", "gsis_id", "espn_id", "birthdate", "name", "position"], dtype=str)


def preseason_ecr() -> pd.DataFrame:
    """Last PPR redraft consensus scrape before each season's first kickoff."""
    g = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    first = pd.to_datetime(g[g["game_type"] == "REG"].groupby("season")["gameday"].min())
    e = pd.read_parquet(FPECR, columns=["fp_page", "ecr_type", "scrape_date", "player", "id", "pos", "team", "ecr", "sd"])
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


def season_table(p: pd.DataFrame) -> pd.DataFrame:
    return p.groupby(["player_id", "season"], as_index=False).agg(
        g=("pts", "size"), total=("pts", "sum"), ppg=("pts", "mean"), snap=("snap", "mean"),
        tgt=("tgt_share", "mean"), car=("carry_share", "mean"))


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
    dr = dr.merge(e[["season", "espn_id", "ecr_overall", "player"]], on=["season", "espn_id"], how="left")
    return dr.drop(columns=["espn_id", "position"])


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


def _windows(dr: pd.DataFrame, team: int = 7):
    """For each of `team`'s non-keeper picks: the real picks since its previous pick."""
    mine = dr[(dr["team_id"] == team)]["pick"].tolist()
    out, prev = [], 0
    for p in mine:
        btw = dr[(dr["pick"] > prev) & (dr["pick"] < p)]
        out.append((prev, p, btw))
        prev = p
    return out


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
        for prev, p, btw in _windows(dr):
            gone_ids = set(dr[dr["pick"] <= prev]["espn_player_id"]) | set(btw[btw["keeper"] == 1]["espn_player_id"])
            pool = pool_all[~pool_all["espn_id"].isin(gone_ids)].reset_index(drop=True)
            live = btw[btw["keeper"] == 0]
            between = list(zip(live["pick"], live["round"], live["team_id"]))
            if not between:
                continue
            counts = dr[dr["pick"] <= prev].groupby(["team_id", "pos"]).size()
            tc = {t: counts[t].to_dict() for t in counts.index.get_level_values(0).unique()}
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
    return res


# --------------------------------------------------------------------------
# D5/D6: assistant and replay
# --------------------------------------------------------------------------

def recommend(pool: pd.DataFrame, between_next: list, team_counts: dict, my_counts: dict, fit: dict, rng, n_sims=200) -> pd.DataFrame:
    """VONA: candidate VOR minus expected best same-position VOR left at my next pick."""
    pool = pool.reset_index(drop=True)
    gone = simulate_window(pool, between_next, team_counts, fit, rng, n_sims) if between_next else np.zeros(len(pool))
    out = pool.copy()
    nxt = {}
    for p in POOL:
        v = np.sort(pool.loc[pool["pos"] == p, "vor"].to_numpy())[::-1]
        g = gone[(pool["pos"] == p).to_numpy()][np.argsort(-pool.loc[pool["pos"] == p, "vor"].to_numpy())]
        # expected best remaining: sum over ranks of P(all better gone and this one stays) * value (independence approximation)
        surv, e = 1.0, 0.0
        for vi, gi in zip(v, g):
            e += surv * (1 - gi) * vi
            surv *= gi
        nxt[p] = e
    out["next_best"] = out["pos"].map(nxt)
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
    nxt = {}
    for p in POOL:
        sub = pool[pool["pos"] == p].sort_values("proj", ascending=False)
        g = gone[sub.index.to_numpy()]
        surv, e = 1.0, 0.0
        for v, gi in zip(sub["proj"].to_numpy(), g):
            e += surv * (1 - gi) * v
            surv *= gi
        nxt[p] = gain(p, e) if e > 0 else 0.0
    out = pool.copy()
    out["gain"] = [gain(p, v) for p, v in zip(out["pos"], out["proj"])]
    out["next_gain"] = out["pos"].map(nxt)
    out["score"] = [vona(a, b) for a, b in zip(out["gain"], out["next_gain"])]
    for p in ("QB", "TE"):
        if (roster["pos"] == p).sum() >= 2 if len(roster) else False:
            out = out[out["pos"] != p]
    # Ties (isotonic projections share values within rank blocks) go to the better consensus rank.
    return out.sort_values(["score", "gain", "ecr_overall"], ascending=[False, False, True])


def d7(n_sims=200) -> dict:
    d = frame()
    for s in (2023, 2024, 2025):
        m = d["season"] == s
        d.loc[m, "A"] = project(d, s, "A")[m]
    picks = league_picks()
    res = {"seasons": {}, "simulator_offsets": _use_offsets()}
    rng = np.random.default_rng(2)
    rows = []
    for s in (2023, 2024, 2025):
        b = board(d, s)
        b["espn_id"] = d.loc[b.index, "espn_id"]
        fit = fit_sim(picks[picks["season"] != s], _use_offsets())
        dr = picks[picks["season"] == s].sort_values("pick")
        wins = _windows(dr)
        rosters = {k: pd.DataFrame(columns=["pos", "proj", "pts"]) for k in ("d5", "d7", "nick")}
        took = {"d5": set(), "d7": set()}
        for k, (prev, p, btw) in enumerate(wins):
            me = dr[dr["pick"] == p].iloc[0]
            if me["round"] >= 14:
                continue
            row_n = b[b["espn_id"] == me["espn_player_id"]]
            nick_add = pd.DataFrame(dict(pos=[me["pos"]], proj=[float(row_n["proj"].iloc[0]) if len(row_n) else 0.0],
                                         pts=[float(row_n["y"].iloc[0]) if len(row_n) else 0.0]))
            if me["pos"] in POOL:
                rosters["nick"] = pd.concat([rosters["nick"], nick_add], ignore_index=True)
            if me["keeper"] == 1:  # keepers sit on every roster at their slot
                if me["pos"] in POOL:
                    for a in ("d5", "d7"):
                        rosters[a] = pd.concat([rosters[a], nick_add], ignore_index=True)
                continue
            nxt = wins[k + 1] if k + 1 < len(wins) else None
            between = [] if nxt is None else list(zip(*[nxt[2][nxt[2]["keeper"] == 0][c] for c in ("pick", "round", "team_id")]))
            counts = dr[dr["pick"] <= p].groupby(["team_id", "pos"]).size()
            tc = {t: counts[t].to_dict() for t in counts.index.get_level_values(0).unique()}
            for a in ("d5", "d7"):
                gone = set(dr[dr["pick"] < p]["espn_player_id"]) | took[a]
                pool = b[~b["espn_id"].isin(gone) & b["espn_id"].notna()]
                if a == "d5":
                    mc = rosters[a]["pos"].value_counts().to_dict()
                    rec = recommend(pool, between, tc, mc, fit, rng, n_sims)
                else:
                    rec = recommend_lineup(pool, between, tc, rosters[a][["pos", "proj"]], fit, rng, n_sims)
                c = rec.iloc[0]
                took[a].add(c["espn_id"])
                rosters[a] = pd.concat([rosters[a], pd.DataFrame(dict(pos=[c["pos"]], proj=[c["proj"]], pts=[c["y"]]))], ignore_index=True)
                rows.append(dict(season=s, round=int(me["round"]), assistant=a, player=c["player"], pos=c["pos"],
                                 proj=round(float(c["proj"]), 1), real=round(float(c["y"]), 1),
                                 gain=round(float(c.get("gain", np.nan)), 1) if a == "d7" else None))
        res["seasons"][s] = {a: round(lineup_points(rosters[a]), 1) for a in rosters}
        res["seasons"][s]["qbs"] = {a: int((rosters[a]["pos"] == "QB").sum()) for a in rosters}
    T = {a: round(sum(v[a] for v in res["seasons"].values()), 1) for a in ("d5", "d7", "nick")}
    w = sum(v["d7"] > v["d5"] for v in res["seasons"].values())
    win = "d7" if (w >= 2 and T["d7"] > T["d5"]) else "d5"
    wn = sum(v[win] > v["nick"] for v in res["seasons"].values())
    res.update(total=T, d7_beats_d5=f"{w} of 3", assistant=win, winner_beats_nick=f"{wn} of 3",
               winner_beats_nick_total=bool(T[win] > T["nick"]),
               note="Realized lineup points: best season-total lineup from Rounds 1-13 skill picks, keepers included.")
    pd.DataFrame(rows).to_csv(OUT / "d7_picks.csv", index=False)
    return res


def _use_offsets() -> bool:
    """D4's registered choice: league position offsets only if the league-fit simulator won."""
    f = OUT / "d4.json"
    return f.exists() and json.loads(f.read_text())["simulator"] == "league"


def d6(n_sims=200) -> dict:
    d = frame()
    for s in (2023, 2024, 2025):
        m = d["season"] == s
        d.loc[m, "A"] = project(d, s, "A")[m]
    picks = league_picks()
    st, _ = starters()
    res = {"seasons": {}, "simulator_offsets": _use_offsets()}
    rng = np.random.default_rng(1)
    rows = []
    for s in (2023, 2024, 2025):
        b = board(d, s)
        real_rep = replacement_levels(b.assign(proj=b["y"]), st)
        b["real_vor"] = b["y"] - b["pos"].map(real_rep)
        b["espn_id"] = d.loc[b.index, "espn_id"]
        fit = fit_sim(picks[picks["season"] != s], _use_offsets())
        dr = picks[picks["season"] == s].sort_values("pick")
        mine_counts, tot = {}, {"assistant": 0.0, "nick": 0.0, "best_ecr": 0.0}
        took = set()
        wins = _windows(dr)
        for k, (prev, p, btw) in enumerate(wins):
            me = dr[dr["pick"] == p].iloc[0]
            if me["keeper"] == 1 or me["round"] >= 14:
                continue
            gone = set(dr[dr["pick"] < p]["espn_player_id"]) | took
            pool = b[~b["espn_id"].isin(gone) & b["espn_id"].notna()]
            nxt = wins[k + 1] if k + 1 < len(wins) else None
            between = [] if nxt is None else list(zip(nxt[2][nxt[2]["keeper"] == 0]["pick"], nxt[2][nxt[2]["keeper"] == 0]["round"], nxt[2][nxt[2]["keeper"] == 0]["team_id"]))
            counts = dr[dr["pick"] <= p].groupby(["team_id", "pos"]).size()
            tc = {t: counts[t].to_dict() for t in counts.index.get_level_values(0).unique()}
            rec = recommend(pool, between, tc, mine_counts, fit, rng, n_sims)
            if rec.empty:
                continue
            a = rec.iloc[0]
            took.add(a["espn_id"])
            mine_counts[a["pos"]] = mine_counts.get(a["pos"], 0) + 1
            nick = b[b["espn_id"] == me["espn_player_id"]]
            bec = pool.sort_values("ecr_overall").iloc[0]
            nv = float(nick["real_vor"].iloc[0]) if len(nick) else np.nan
            rows.append(dict(season=s, pick=int(p), round=int(me["round"]), assistant=a["player"], assistant_pos=a["pos"],
                             assistant_real_vor=round(float(a["real_vor"]), 1), assistant_proj_vor=round(float(a["vor"]), 1), nick_player=me["player"], nick_pos=me["pos"],
                             nick_real_vor=None if np.isnan(nv) else round(nv, 1), best_ecr=bec["player"], best_ecr_real_vor=round(float(bec["real_vor"]), 1)))
            tot["assistant"] += float(a["real_vor"])
            tot["nick"] += 0.0 if np.isnan(nv) else nv
            tot["best_ecr"] += float(bec["real_vor"])
        res["seasons"][s] = {k: round(v, 1) for k, v in tot.items()}
    w = sum(v["assistant"] > v["nick"] for v in res["seasons"].values())
    T = {k: round(sum(v[k] for v in res["seasons"].values()), 1) for k in ("assistant", "nick", "best_ecr")}
    res.update(total=T, assistant_beats_nick=f"{w} of 3", passes=bool(w >= 2 and T["assistant"] > T["nick"]),
               note="Rounds 1-13 non-keeper picks only; a Nick pick not on the ECR pool (or a K/DST) counts as 0 VOR.")
    pd.DataFrame(rows).to_csv(OUT / "d6_picks.csv", index=False)
    return res


# --------------------------------------------------------------------------
# D3: keepers (interim 2027 values from the latest dynasty consensus)
# --------------------------------------------------------------------------

def interim_2027() -> pd.DataFrame:
    """2027 board from the latest FantasyPros dynasty consensus, mapped to points with model A. Replace in July."""
    e = pd.read_parquet(FPECR, columns=["fp_page", "ecr_type", "scrape_date", "player", "id", "pos", "team", "ecr", "sd"])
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
        rows = pd.read_csv(OUT / "d7_picks.csv").query("assistant == 'd7'")
        bd = pd.concat([pd.read_csv(OUT / f"board_{s}.csv") for s in (2023, 2024, 2025)])[["season", "player", "vor"]]
        rows = rows.merge(bd.drop_duplicates(["season", "player"]), on=["season", "player"], how="left")
        slot = rows.groupby("round")["vor"].mean()
    else:
        slot = pd.read_csv(OUT / "d6_picks.csv").groupby("round")["assistant_proj_vor"].mean()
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
    res = {"d1": d1, "d2": d2, "d4": d4, "d6": d6, "keepers": keepers, "d7": d7}[cmd]()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{cmd}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
