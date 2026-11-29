"""Round-3 experiments (registered in docs/experiments_round3.md before this code ran).

    python -m src.round3 all            # E1-E7
    python -m src.round3 e1 e2 ...      # any subset (E7 needs E2's availability rows)
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.points_lab import OUT as LAB_OUT
from src.points_lab import PANEL as LAB_PANEL
from src.points_lab import (
    KEY,
    POSITIONS,
    PREDS,
    ROOT,
    TEST_SEASONS,
    _load_pred,
    build_frame,
    eval_mask,
    intervals,
    two_game_range,
)

import os

OUT = LAB_OUT / "round3"
E3_SEASONS = tuple(int(x) for x in os.environ.get("LAB_E3_SEASONS", "2023,2024,2025").split(","))
LEAGUE = ROOT / "data" / "history" / "league"
INJ = ROOT / "data" / "history" / "nfl" / "injuries_2013_2026.csv"
GAMES = ROOT / "data" / "raw" / "games.csv"
ESPN_POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
MAX_GAP = 4
SLOT_N = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "K": 1, "DST": 1}
FLEX = ("RB", "WR", "TE")


# --------------------------------------------------------------------------
# helpers (unit-tested)
# --------------------------------------------------------------------------

def next_team_week(games: pd.DataFrame) -> dict[tuple[int, str, int], int]:
    g = games[games["game_type"] == "REG"]
    sched: dict[tuple[int, str], list[int]] = {}
    for side in ("home_team", "away_team"):
        for (s, t), w in g.groupby(["season", side])["week"]:
            sched.setdefault((int(s), t), []).extend(int(x) for x in w)
    out = {}
    for (s, t), ws in sched.items():
        ws = sorted(set(ws))
        for a, b in zip(ws[:-1], ws[1:]):
            out[(s, t, a)] = b
    return out


def team_schedule(games: pd.DataFrame) -> dict[tuple[int, str], list[int]]:
    g = games[games["game_type"] == "REG"]
    sched: dict[tuple[int, str], set] = {}
    for side in ("home_team", "away_team"):
        for (s, t), w in g.groupby(["season", side])["week"]:
            sched.setdefault((int(s), t), set()).update(int(x) for x in w)
    return {k: sorted(v) for k, v in sched.items()}


def conformal_widen(cal: pd.DataFrame, level: float = 0.8) -> float:
    """Split-conformal correction for a [q10, q90] band: the ceil((n+1)*level)-th smallest score."""
    s = np.sort(np.maximum(cal["q10"] - cal["y"], cal["y"] - cal["q90"]).to_numpy())
    k = min(len(s), math.ceil((len(s) + 1) * level))
    return float(s[k - 1])


def two_ahead(d: pd.DataFrame) -> pd.Series:
    d = d.sort_values(KEY)
    g = d.groupby(["player_id", "season"], sort=False)["pts"]
    return g.shift(-1) + g.shift(-2)


def best_lineup(r: pd.DataFrame, score: str, pts: str) -> float:
    r = r.sort_values(score, ascending=False)
    used, total = set(), 0.0
    for pos, n in SLOT_N.items():
        top = r[r["pos"] == pos].head(n)
        used.update(top.index)
        total += float(top[pts].sum())
    flex = r[r["pos"].isin(FLEX) & ~r.index.isin(list(used))].head(1)
    return total + float(flex[pts].sum())


def rb_teammate_vacated(rb: pd.DataFrame, status_col: str = "next_status", out_values=("Out", "Doubtful")) -> pd.Series:
    """Carry share of each RB's top teammate (2+ games) if that teammate is reported out."""
    res = pd.Series(0.0, index=rb.index)
    for _, grp in rb.groupby(["season", "week", "team"]):
        elig = grp[grp["g"] >= 2]
        for i in grp.index:
            mates = elig.drop(index=i, errors="ignore")
            if mates.empty:
                continue
            top = mates.loc[mates["us_carry_share"].idxmax()]
            if str(top[status_col]) in out_values:
                res.loc[i] = float(top["us_carry_share"])
    return res


def teammate_vacated_targets(d: pd.DataFrame, status_col: str = "next_status", out_values=("Out",),
                             share_col: str = "us_tgt_share", min_games: int = 2) -> pd.Series:
    """`vacated_tgt` (docs/rules/vacated_targets.md): the summed season-to-date target share of a
    player's teammates (same season, week and team, 2+ games) reported Out for the team's next game.

    The player's own share never counts. A missing status (no report yet) counts as playing.
    """
    share = pd.to_numeric(d[share_col], errors="coerce").fillna(0.0).clip(lower=0.0)
    out = d[status_col].fillna("").astype(str).isin(out_values) & (d["g"] >= min_games)
    contrib = share.where(out, 0.0)
    total = contrib.groupby([d["season"], d["week"], d["team"]]).transform("sum")
    return (total - contrib).astype(float)


# --------------------------------------------------------------------------
# shared data
# --------------------------------------------------------------------------

def load_injuries() -> pd.DataFrame:
    i = pd.read_csv(INJ, low_memory=False)
    i = i[i["game_type"] == "REG"].drop_duplicates(["gsis_id", "season", "week"], keep="last")
    return i.rename(columns={"gsis_id": "player_id"})[["player_id", "season", "week", "report_status", "practice_status"]]


def _boot_players(diff: pd.Series, groups: pd.Series, n_boot: int = 2000, seed: int = 0):
    by = diff.groupby(groups).agg(["sum", "size"])
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(by), (n_boot, len(by)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _verdict_below(diff_by_season: dict, lo: float, hi: float) -> bool:
    return sum(v < 0 for v in diff_by_season.values()) >= 3 and hi < 0


def name_map(d: pd.DataFrame) -> pd.DataFrame:
    from src.playoffs import name_key
    m = d[["player_id", "season", "player_display_name", "position"]].drop_duplicates(["player_id", "season"])
    m["key"] = name_key(m["player_display_name"]).to_numpy()
    dup = m.duplicated(["season", "key", "position"], keep=False)
    return m[~dup][["season", "key", "position", "player_id"]]


def load_espn() -> pd.DataFrame:
    from src.playoffs import name_key
    e = pd.read_csv(LEAGUE / "roster_points_espn_proj.csv")
    e["pos"] = e["pos_id"].map(ESPN_POS)
    e["key"] = name_key(e["name"]).to_numpy()
    return e.rename(columns={"scoring_period": "week"})


# --------------------------------------------------------------------------
# availability rows (E2, E7)
# --------------------------------------------------------------------------

AV_STATUS = ["Out", "Doubtful", "Questionable"]
AV_PRACT = ["Did Not Participate In Practice", "Limited Participation in Practice", "Full Participation in Practice"]


def availability_rows(d: pd.DataFrame, games: pd.DataFrame, inj: pd.DataFrame) -> pd.DataFrame:
    """One row per (latest appearance w, team game t) with t up to his next appearance (gap <= MAX_GAP)."""
    sched = team_schedule(games)
    last_week = {s: int(d[d["season"] == s]["week"].max()) for s in d["season"].unique()}
    rows = []
    cols = ["player_id", "season", "week", "team", "position", "g", "snap", "u3_snap", "us_snap", "y", "y_week"]
    for r in d[cols].itertuples(index=False):
        ws = sched.get((int(r.season), r.team), [])
        upto = r.y_week if not pd.isna(r.y_week) else np.inf
        played_games = sum(1 for w in ws if w <= r.week)
        gap = 0
        for t in ws:
            if t <= r.week or t > last_week[int(r.season)]:
                continue
            if t > upto or gap > MAX_GAP:
                break
            played = not pd.isna(r.y_week) and t == int(r.y_week)
            rows.append((r.player_id, int(r.season), int(r.week), t, r.position, r.g, r.snap, r.u3_snap, r.us_snap,
                         gap, played_games - r.g, int(played), r.y if played else 0.0))
            gap += 1
    a = pd.DataFrame(rows, columns=["player_id", "season", "week", "t", "position", "g", "snap", "u3_snap", "us_snap",
                                    "gap", "missed_so_far", "played", "actual"])
    a = a.merge(inj.rename(columns={"week": "t"}), on=["player_id", "season", "t"], how="left")
    for s in AV_STATUS:
        a[f"st_{s}"] = (a["report_status"] == s).astype(int)
    for p in AV_PRACT:
        a[f"pr_{p.split()[0]}"] = (a["practice_status"] == p).astype(int)
    a["status_cat"] = a["report_status"].fillna("none")
    return a


AV_F = ["g", "snap", "u3_snap", "us_snap", "gap", "missed_so_far"] + [f"st_{s}" for s in AV_STATUS] + \
       [f"pr_{p.split()[0]}" for p in AV_PRACT]


def fit_availability(a: pd.DataFrame) -> pd.DataFrame:
    from sklearn.ensemble import HistGradientBoostingClassifier
    a = a.copy()
    a["p_model"] = np.nan
    a["p_status"] = np.nan
    a["p_base"] = np.nan
    for s in TEST_SEASONS:
        te = a["season"] == s
        tr = a["season"] < s
        if not te.any():
            continue
        rate = a[tr].groupby("status_cat")["played"].mean()
        a.loc[te, "p_status"] = a.loc[te, "status_cat"].map(rate).fillna(a.loc[tr, "played"].mean()).to_numpy()
        a.loc[te, "p_base"] = a.loc[tr, "played"].mean()
        for pos in POSITIONS:
            mtr, mte = tr & (a["position"] == pos), te & (a["position"] == pos)
            if not mte.any():
                continue
            clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                                 min_samples_leaf=40, random_state=0)
            clf.fit(a.loc[mtr, AV_F], a.loc[mtr, "played"])
            a.loc[mte, "p_model"] = clf.predict_proba(a.loc[mte, AV_F])[:, 1]
    return a


# --------------------------------------------------------------------------
# experiments
# --------------------------------------------------------------------------

def e1(d: pd.DataFrame) -> dict:
    pred = _load_pred(d, "hgb_all_vegas")
    fc = d.assign(pred=pred).dropna(subset=["y_week", "pred"])[["player_id", "season", "y_week", "pred"]]
    fc = fc.rename(columns={"y_week": "week"}).astype({"week": int})
    e = load_espn()
    e = e[e["pos"].isin(POSITIONS) & e["proj"].notna() & e["pts"].notna()]
    e = e.merge(name_map(d), left_on=["season", "key", "pos"], right_on=["season", "key", "position"], how="inner")
    e = e.drop_duplicates(["season", "week", "player_id"])
    e = e.merge(fc, on=["player_id", "season", "week"], how="inner")
    e = e[e["season"].isin(TEST_SEASONS)]
    e["blend"] = (e["pred"] + e["proj"]) / 2
    res = {"n": int(len(e)), "n_by_season": e.groupby("season").size().to_dict()}
    for name, col in [("model", "pred"), ("espn", "proj"), ("blend", "blend")]:
        err = (e["pts"] - e[col])
        res[name] = dict(mae=float(err.abs().mean()), rmse=float(np.sqrt((err ** 2).mean())),
                         mae_by_season={int(k): float(v) for k, v in err.abs().groupby(e["season"]).mean().items()})
        rho = [g[col].corr(g["pts"], method="spearman") for _, g in e.groupby(["season", "week", "pos"]) if len(g) >= 10]
        res[name]["rank_corr"] = float(np.mean(rho))
    for name in ("model", "blend"):
        diff = (e["pts"] - e["pred" if name == "model" else "blend"]).abs() - (e["pts"] - e["proj"]).abs()
        lo, hi = _boot_players(diff, e["player_id"])
        bys = {int(k): float(v) for k, v in diff.groupby(e["season"]).mean().items()}
        res[f"{name}_vs_espn"] = dict(diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, by_season=bys,
                                      beats_espn=_verdict_below(bys, lo, hi))
    beat = [n for n in ("model", "blend") if res[f"{n}_vs_espn"]["beats_espn"]]
    if not beat:
        res["decision"] = "ESPN projection stays the lineup default"
    elif len(beat) == 1:
        res["decision"] = f"{beat[0]} beats ESPN"
    else:
        a, b = res["model"]["mae"], res["blend"]["mae"]
        res["decision"] = "model (tie within 0.01, simpler)" if abs(a - b) <= 0.01 else ("model" if a < b else "blend") + " beats ESPN and has lower MAE"
    e.to_csv(OUT / "e1_rows.csv.gz", index=False)
    return res


def e2(d: pd.DataFrame, games: pd.DataFrame, inj: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    a = fit_availability(availability_rows(d, games, inj))
    a.to_csv(OUT / "availability_rows.csv.gz", index=False)
    te = a[a["season"].isin(TEST_SEASONS)].copy()
    res = {"rows_all_gaps": int(len(te))}
    brier = {}
    for c in ("p_model", "p_status", "p_base"):
        brier[c] = {int(s): float(((g[c] - g["played"]) ** 2).mean()) for s, g in te.groupby("season")}
    res["brier"] = brier
    model_wins = sum(brier["p_model"][s] < brier["p_status"][s] for s in brier["p_model"])
    res["partA_model_better_seasons"] = model_wins
    pcol = "p_model" if model_wins >= 3 else "p_status"
    res["partA_decision"] = pcol
    # Part B on the registered rows: gap 0 (the team's next game after an appearance)
    pred = _load_pred(d, "hgb_all_vegas")
    pk = d.assign(pred=pred)[KEY + ["pred"]]
    b = te[te["gap"] == 0].merge(pk, on=KEY, how="inner").dropna(subset=["pred"])
    b["expected"] = b[pcol] * b["pred"]
    res["partB_rows"] = int(len(b))
    for c in ("pred", "expected"):
        err = b["actual"] - b[c]
        res[f"partB_{c}"] = dict(mae=float(err.abs().mean()), rmse=float(np.sqrt((err ** 2).mean())),
                                 mae_by_season={int(k): float(v) for k, v in err.abs().groupby(b["season"]).mean().items()})
    diff = (b["actual"] - b["expected"]).abs() - (b["actual"] - b["pred"]).abs()
    lo, hi = _boot_players(diff, b["player_id"])
    bys = {int(k): float(v) for k, v in diff.groupby(b["season"]).mean().items()}
    res["partB_expected_vs_points"] = dict(diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, by_season=bys,
                                           beats=_verdict_below(bys, lo, hi))
    res["played_rate_gap0"] = float(b["played"].mean())
    return res, a


def fit_wire(d: pd.DataFrame, test_seasons=TEST_SEASONS) -> pd.DataFrame:
    """E3's wire model: walk-forward predictions of fwd3 from models fit on earlier seasons' wire rows, Weeks 2-14."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.lab_ideas import POINTS_F, PRIOR_F, USAGE_F, VEGAS_F
    feats = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F
    out = pd.Series(np.nan, index=d.index)
    for s in test_seasons:
        te = d[d["season"] == s]
        tr = d[(d["season"] < s) & d["on_wire"].astype(bool) & d["week"].between(2, 14) & d["fwd3"].notna()]
        for pos in POSITIONS:
            A, B = tr[tr["position"] == pos], te[te["position"] == pos]
            if A.empty or B.empty:
                continue
            f = [c for c in feats if A[c].notna().any()]
            m = HistGradientBoostingRegressor(loss="squared_error", max_depth=3, max_iter=300, learning_rate=0.05,
                                              min_samples_leaf=40, random_state=0)
            m.fit(A[f], A["fwd3"])
            out.loc[B.index] = m.predict(B[f])
    return pd.DataFrame({"player_id": d["player_id"], "season": d["season"], "week": d["week"], "pred": out}).dropna()


def e3(d: pd.DataFrame) -> dict:
    p = fit_wire(d)
    p.to_csv(PREDS / "wire_fwd3.csv.gz", index=False)
    from src.playoffs import GAMES_PATH, backtest, summarize
    panel = pd.read_csv(LAB_PANEL, low_memory=False)
    games = pd.read_csv(GAMES_PATH, low_memory=False)
    mp = PREDS / "hgb_all_vegas.csv.gz"
    bt = backtest(panel, games, E3_SEASONS, pd.read_csv(mp) if mp.exists() else None, extra={"wire_ppg": p})
    sm = summarize(bt, baseline="shrunk_ppg")
    bt.to_csv(OUT / "e3_cells.csv", index=False)
    sm.to_csv(OUT / "e3_summary.csv", index=False)
    w = sm.set_index("method").loc["wire_ppg"]
    return dict(wire_vs_shrunk=float(w["vs_baseline"]), ci_lo=float(w["ci_lo"]), ci_hi=float(w["ci_hi"]),
                better_clusters=int(w["better_clusters"]), clusters=int(w["clusters"]),
                pts_per_pick_week=float(w["topk_pts_per_pick_week"]),
                decision="wire_ppg becomes default" if w["vs_baseline"] > 0 and w["ci_lo"] > 0 else "keep shrunk_ppg; wire_ppg optional")


def e4(d: pd.DataFrame) -> dict:
    q = pd.read_csv(PREDS / "quantiles.csv.gz")
    e = d.loc[eval_mask(d), KEY + ["position", "y"]].merge(q.drop(columns="position"), on=KEY, how="inner")
    rows = []
    for s in TEST_SEASONS[1:]:
        for pos in POSITIONS:
            cal = e[(e["season"] < s) & (e["position"] == pos)]
            now = e[(e["season"] == s) & (e["position"] == pos)]
            Q = conformal_widen(cal, 0.8)
            lo, hi = now["q10"] - Q, now["q90"] + Q
            rows.append(dict(season=s, position=pos, Q=Q, n=len(now),
                             coverage=float(((now["y"] >= lo) & (now["y"] <= hi)).mean()), width=float((hi - lo).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "e4_by_season.csv", index=False)
    resid = intervals("hgb_all_vegas", d)
    pooled = []
    for pos in POSITIONS:
        a, r = t[t["position"] == pos], resid[resid["position"] == pos]
        pooled.append(dict(position=pos, cqr_coverage=float((a["coverage"] * a["n"]).sum() / a["n"].sum()),
                           cqr_width=float((a["width"] * a["n"]).sum() / a["n"].sum()),
                           resid_coverage=float((r["coverage"] * r["n"]).sum() / r["n"].sum()),
                           resid_width=float((r["width"] * r["n"]).sum() / r["n"].sum())))
    p = pd.DataFrame(pooled)
    p.to_csv(OUT / "e4_pooled.csv", index=False)
    ok = p["cqr_coverage"].between(0.77, 0.83).all()
    narrower = int((p["cqr_width"] <= p["resid_width"]).sum())
    dec = ("adopt conformalized quantiles" if ok and narrower >= 3 else
           "keep error-based intervals (coverage out of range)" if not ok else
           "keep error-based intervals (CQR wider at 2+ positions)")
    return dict(pooled=p.to_dict("records"), narrower_positions=narrower, decision=dec)


def e5(d: pd.DataFrame) -> dict:
    pred = _load_pred(d, "hgb_all_vegas")
    x = d.assign(pred=pred, y2=two_ahead(d).reindex(d.index))
    m = eval_mask(x) & x["pred"].notna()
    x = x[m].copy()
    x["r1"] = x["y"] - x["pred"]
    x["r2"] = x["y2"] - 2 * x["pred"]
    rows = []
    for s in TEST_SEASONS[1:]:
        past, now = x[x["season"] < s], x[(x["season"] == s) & x["y2"].notna()]
        for pos in POSITIONS:
            P, N = past[past["position"] == pos], now[now["position"] == pos]
            lo1, hi1 = P["r1"].quantile([0.1, 0.9])
            a_lo, _, a_hi = two_game_range(N["pred"] + lo1, N["pred"], N["pred"] + hi1)
            lo2, hi2 = P["r2"].dropna().quantile([0.1, 0.9])
            b_lo, b_hi = 2 * N["pred"] + lo2, 2 * N["pred"] + hi2
            rows.append(dict(season=s, position=pos, n=len(N),
                             a_cov=float(((N["y2"] >= a_lo) & (N["y2"] <= a_hi)).mean()), a_width=float((a_hi - a_lo).mean()),
                             b_cov=float(((N["y2"] >= b_lo) & (N["y2"] <= b_hi)).mean()), b_width=float((b_hi - b_lo).mean())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "e5_by_season.csv", index=False)
    pooled = t.groupby("position").apply(lambda g: pd.Series({
        "a_cov": (g.a_cov * g.n).sum() / g.n.sum(), "a_width": (g.a_width * g.n).sum() / g.n.sum(),
        "b_cov": (g.b_cov * g.n).sum() / g.n.sum(), "b_width": (g.b_width * g.n).sum() / g.n.sum()}), include_groups=False).reset_index()
    pooled.to_csv(OUT / "e5_pooled.csv", index=False)
    a_ok = pooled["a_cov"].between(0.77, 0.83).all()
    b_ok = pooled["b_cov"].between(0.77, 0.83).all()
    dec = "keep approximation (E5a)" if a_ok else ("switch to empirical two-game errors (E5b)" if b_ok else "flag two-week range as unreliable")
    # stacks: same-team QB vs WR/TE residuals on the same predicted week
    y = x[x["season"].isin(TEST_SEASONS)][["season", "y_week", "team", "position", "r1"]]
    qb = y[y["position"] == "QB"].drop_duplicates(["season", "y_week", "team"])
    pc = y[y["position"].isin(["WR", "TE"])]
    j = pc.merge(qb, on=["season", "y_week", "team"], suffixes=("", "_qb"))
    stack = dict(pairs=int(len(j)), corr=float(j["r1"].corr(j["r1_qb"])))
    return dict(pooled=pooled.to_dict("records"), decision=dec, stack=stack)


def e6(d: pd.DataFrame, games: pd.DataFrame, inj: pd.DataFrame) -> dict:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.lab_ideas import POINTS_F, PRIOR_F, USAGE_F, VEGAS_F, _rows
    nt = next_team_week(games)
    present = set(zip(d["player_id"], d["season"], d["week"]))
    x = d.copy()
    x["nt"] = [nt.get((int(s), t, int(w))) for s, t, w in zip(x["season"], x["team"], x["week"])]
    st = inj.set_index(["player_id", "season", "week"])["report_status"]
    x["next_status"] = [st.get((p, s, n), "") if n else "" for p, s, n in zip(x["player_id"], x["season"], x["nt"])]
    x["next_absent"] = ["Out" if (n and (p, s, n) not in present) else "" for p, s, n in zip(x["player_id"], x["season"], x["nt"])]
    rb = x[x["position"] == "RB"]
    x["vacated_report"] = 0.0
    x["vacated_oracle"] = 0.0
    x.loc[rb.index, "vacated_report"] = rb_teammate_vacated(rb, "next_status")
    x.loc[rb.index, "vacated_oracle"] = rb_teammate_vacated(rb, "next_absent", ("Out",))
    base = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F
    res = {}
    hgb = _load_pred(d, "hgb_all_vegas")
    for variant in ("vacated_report", "vacated_oracle"):
        out = pd.Series(np.nan, index=x.index)
        for s in TEST_SEASONS:
            A = _rows(x[(x["season"] < s) & (x["position"] == "RB")])
            B = x[(x["season"] == s) & (x["position"] == "RB")]
            f = [c for c in base + [variant] if A[c].notna().any()]
            m = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, max_iter=300, learning_rate=0.05,
                                              min_samples_leaf=40, random_state=0)
            m.fit(A[f], A["y"])
            out.loc[B.index] = m.predict(B[f])
        mask = eval_mask(x) & (x["position"] == "RB") & out.notna() & hgb.notna()
        sub = mask & (x[variant] > 0)
        diff_all = ((x.loc[mask, "y"] - out[mask]).abs() - (x.loc[mask, "y"] - hgb[mask]).abs())
        diff_sub = ((x.loc[sub, "y"] - out[sub]).abs() - (x.loc[sub, "y"] - hgb[sub]).abs())
        lo, hi = _boot_players(diff_sub, x.loc[sub, "player_id"])
        bys = {int(k): float(v) for k, v in diff_sub.groupby(x.loc[sub, "season"]).mean().items()}
        res[variant] = dict(rows_all=int(mask.sum()), rows_subset=int(sub.sum()),
                            mae_change_all=float(diff_all.mean()), mae_change_subset=float(diff_sub.mean()),
                            ci_lo=lo, ci_hi=hi, by_season=bys,
                            helps=bool(_verdict_below(bys, lo, hi) and diff_all.mean() <= 0.01))
    res["decision"] = "vacated_report helps" if res["vacated_report"]["helps"] else "no lift from vacated_report"
    return res


def e7(d: pd.DataFrame, a: pd.DataFrame) -> dict:
    pred = _load_pred(d, "hgb_all_vegas")
    pcol = "p_model" if (OUT / "e2.json").exists() and json.loads((OUT / "e2.json").read_text())["partA_decision"] == "p_model" else "p_status"
    av = a.merge(d.assign(pred=pred)[KEY + ["pred"]], on=KEY, how="left")
    av["exp_pts"] = av[pcol] * av["pred"]
    av = av.dropna(subset=["exp_pts"])[["player_id", "season", "t", "exp_pts"]].rename(columns={"t": "week"})
    e = load_espn()
    reg_last = {2023: 14, 2024: 14, 2025: 14, 2026: 11}
    e = e[e["week"] <= e["season"].map(reg_last)].copy()
    e = e.merge(name_map(d), left_on=["season", "key", "pos"], right_on=["season", "key", "position"], how="left")
    e = e.merge(av, on=["player_id", "season", "week"], how="left")
    e["proj0"] = e["proj"].fillna(0.0)
    e["pts0"] = e["pts"].fillna(0.0)
    e["model_score"] = e["exp_pts"].where(e["exp_pts"].notna() & e["pos"].isin(POSITIONS), e["proj0"])
    e["blend_score"] = np.where(e["exp_pts"].notna() & e["pos"].isin(POSITIONS), (e["exp_pts"] + e["proj0"]) / 2, e["proj0"])
    e["started"] = ~e["lineup_slot_id"].isin([20, 21])
    rows = []
    for (s, w, tm), g in e.groupby(["season", "week", "team_id"]):
        rows.append(dict(season=s, week=w, team_id=tm,
                         espn=best_lineup(g, "proj0", "pts0"), model=best_lineup(g, "model_score", "pts0"),
                         blend=best_lineup(g, "blend_score", "pts0"), manager=float(g.loc[g["started"], "pts0"].sum()),
                         hindsight=best_lineup(g, "pts0", "pts0"),
                         model_coverage=float(g["exp_pts"].notna()[g["pos"].isin(POSITIONS)].mean())))
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "e7_team_weeks.csv", index=False)
    res = {"team_weeks": int(len(t)), "means": {c: float(t[c].mean()) for c in ("espn", "model", "blend", "manager", "hindsight")},
           "model_coverage": float(t["model_coverage"].mean()), "p_source": pcol}
    t["cl"] = t["season"].astype(str) + "-" + t["team_id"].astype(str)
    for name in ("model", "blend"):
        diff = t[name] - t["espn"]
        lo, hi = _boot_players(diff, t["cl"])
        bys = {int(k): float(v) for k, v in diff.groupby(t["season"]).mean().items()}
        res[f"{name}_vs_espn"] = dict(diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, by_season=bys,
                                      beats=bool(sum(v > 0 for v in bys.values()) >= 3 and lo > 0))
    res["manager_vs_espn"] = float((t["manager"] - t["espn"]).mean())
    beat = [n for n in ("model", "blend") if res[f"{n}_vs_espn"]["beats"]]
    if not beat:
        res["decision"] = "ESPN projections set the better lineup; neither model nor blend beats it"
    elif len(beat) == 1:
        res["decision"] = f"{beat[0]} beats ESPN"
    else:
        dm, db = res["model_vs_espn"]["diff"], res["blend_vs_espn"]["diff"]
        res["decision"] = "model (tie within 0.1)" if abs(dm - db) <= 0.1 else ("model" if dm > db else "blend")
    return res


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    want = {"e1", "e2", "e3", "e4", "e5", "e6", "e7"} if (not argv or "all" in argv) else set(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    d = build_frame()
    games = pd.read_csv(GAMES, low_memory=False)
    inj = load_injuries()
    a = None

    def save(name, obj):
        (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1, default=float))
        print(f"== {name}\n{json.dumps(obj, indent=1, default=float)[:3000]}")

    if "e1" in want:
        save("e1", e1(d))
    if "e2" in want or "e7" in want:
        if "e2" in want or not (OUT / "availability_rows.csv.gz").exists():
            r2, a = e2(d, games, inj)
            save("e2", r2)
        else:
            a = pd.read_csv(OUT / "availability_rows.csv.gz")
    if "e3" in want:
        save("e3", e3(d))
    if "e4" in want:
        save("e4", e4(d))
    if "e5" in want:
        save("e5", e5(d))
    if "e6" in want:
        save("e6", e6(d, games, inj))
    if "e7" in want:
        save("e7", e7(d, a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
