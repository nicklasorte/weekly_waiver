"""A lab for testing fantasy-points prediction ideas quickly and honestly.

An *idea* is a function `predict(train, test) -> array` registered with
`@idea("name", "one-line description")` in src/lab_ideas.py. The lab:

1. builds one player-week frame (data/processed/panel.csv plus history
   features, the next-game target, and the Vegas implied total for that game),
2. runs the idea walk-forward: to predict season S it sees only seasons < S,
3. scores it on the same rows as every other idea, and
4. appends one row to outputs/experiments/leaderboard.csv.

Target `y` is the player's points (league scoring: half PPR, full PPR for TE) in
his NEXT appearance in the same season, predicted from everything through the
current week. Rows are scored only when the player has at least MIN_GAMES games
so far and a next appearance exists, so missed games are excluded -- this is a
"how many points when he plays" study, not an availability study.

Add an idea:
    # src/lab_ideas.py
    @idea("roll4", "mean of the last 4 games")
    def _(train, test):
        return test.groupby(...)...   # any array aligned to test rows

Run:
    python -m src.points_lab list
    python -m src.points_lab run roll4 ewm4         # or --all
    python -m src.points_lab compare roll4 ewm4     # paired bootstrap
    python -m src.points_lab stability              # how fast each stat stabilizes
    python -m src.points_lab intervals hgb_all      # 80% interval coverage
    python -m src.points_lab report                 # leaderboard markdown
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Replications point the lab at another panel without touching the defaults:
#   LAB_PANEL=data/processed/panel_2013_2022.csv LAB_TAG=replication_2014_2022 \
#   LAB_TEST_SEASONS=2014,2015,...,2022 python -m src.points_lab run --all
TAG = os.environ.get("LAB_TAG", "")
PANEL = ROOT / os.environ.get("LAB_PANEL", "data/processed/panel.csv")
GAMES = ROOT / "data" / "raw" / "games.csv"
CACHE = ROOT / "data" / "processed" / (f"lab_frame_{TAG}.pkl" if TAG else "lab_frame.pkl")
OUT = ROOT / "outputs" / "experiments" / TAG if TAG else ROOT / "outputs" / "experiments"
BOARD = OUT / "leaderboard.csv"
PREDS = OUT / "preds"

# The projection the live tools serve (ranges, ESPN blend). hgb_all_vegas won round 1;
# the _rbv version adds the round-3 E6 RB feature and is identical for QB, WR, TE.
DEFAULT_PROJECTION = "hgb_all_vegas_rbv"
TEST_SEASONS = tuple(int(x) for x in os.environ.get("LAB_TEST_SEASONS", "2023,2024,2025,2026").split(","))
MIN_GAMES = 2
POSITIONS = ("QB", "RB", "WR", "TE")
USAGE = ["snap", "targets", "carries", "receptions", "tgt_share", "carry_share",
         "air_yards_share", "wopr_opp"]
KEY = ["player_id", "season", "week"]
XFP = ROOT / "data" / "processed" / "xfp_features.csv"
GL = ROOT / "data" / "processed" / "gl_features.csv"
ROUTES = ROOT / "data" / "processed" / "route_features.csv"

REGISTRY: dict[str, tuple[str, Callable]] = {}


def idea(name: str, description: str):
    def wrap(fn):
        if name in REGISTRY:
            raise ValueError(f"idea {name!r} registered twice")
        REGISTRY[name] = (description, fn)
        return fn
    return wrap


# --------------------------------------------------------------------------
# frame
# --------------------------------------------------------------------------

def add_target(df: pd.DataFrame) -> pd.DataFrame:
    d = df.sort_values(KEY).copy()
    g = d.groupby(["player_id", "season"], sort=False)
    d["y"] = g["pts"].shift(-1)
    d["y_week"] = g["week"].shift(-1)
    return d


def add_history(df: pd.DataFrame) -> pd.DataFrame:
    """Backward-looking features through the current week (inclusive)."""
    d = df.sort_values(KEY).copy()
    g = d.groupby(["player_id", "season"], sort=False)
    d["g"] = g.cumcount() + 1
    d["last"] = d["pts"]
    d["mean"] = g["pts"].transform(lambda s: s.expanding().mean())
    d["sd"] = g["pts"].transform(lambda s: s.expanding().std())
    for w in (3, 5):
        d[f"roll{w}"] = g["pts"].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    for hl in (2, 4, 8):
        d[f"ewm{hl}"] = g["pts"].transform(lambda s, hl=hl: s.ewm(halflife=hl).mean())
    for c in USAGE:
        if c in d:
            d[f"u3_{c}"] = g[c].transform(lambda s: s.rolling(3, min_periods=1).mean())
            d[f"us_{c}"] = g[c].transform(lambda s: s.expanding().mean())
    prev = d.groupby(["player_id", "season"])["pts"].agg(prev_ppg="mean", prev_g="size").reset_index()
    prev["season"] += 1
    d = d.merge(prev, on=["player_id", "season"], how="left")
    return d.sort_values(KEY).reset_index(drop=True)


def implied_totals(games: pd.DataFrame) -> pd.DataFrame:
    """Vegas implied points per team-game. nflverse spread_line is home minus away."""
    g = games[games["game_type"] == "REG"].dropna(subset=["spread_line", "total_line"])
    home = pd.DataFrame({"season": g["season"], "week": g["week"], "team": g["home_team"],
                         "implied": (g["total_line"] + g["spread_line"]) / 2})
    away = pd.DataFrame({"season": g["season"], "week": g["week"], "team": g["away_team"],
                         "implied": (g["total_line"] - g["spread_line"]) / 2})
    return pd.concat([home, away], ignore_index=True)


def add_vacated(d: pd.DataFrame, games: pd.DataFrame, inj: pd.DataFrame) -> pd.DataFrame:
    """`vacated_report`: for an RB, his top teammate's season carry share if that teammate is
    reported Out or Doubtful for the team's next game; 0 otherwise and for other positions.

    Validated as round-3 E6 (docs/experiments_round3.md), 2023-2026 and 2014-2022.
    """
    from src.round3 import next_team_week, rb_teammate_vacated
    d = d.copy()
    nt = next_team_week(games)
    st = inj.drop_duplicates(["player_id", "season", "week"], keep="last").set_index(["player_id", "season", "week"])["report_status"]
    nxt = [nt.get((int(s), t, int(w))) for s, t, w in zip(d["season"], d["team"], d["week"])]
    d["next_status"] = [st.get((p, int(s), n), "") if n else "" for p, s, n in zip(d["player_id"], d["season"], nxt)]
    d["next_status"] = d["next_status"].fillna("")
    d["vacated_report"] = 0.0
    rb = d[d["position"] == "RB"]
    if not rb.empty:
        d.loc[rb.index, "vacated_report"] = rb_teammate_vacated(rb, "next_status")
    return d


def last_complete_week(games: pd.DataFrame, season: int) -> int:
    from datetime import date
    rows = games[(games["season"] == season) & (games["game_type"] == "REG")]
    done = rows.groupby("week")["gameday"].max()
    done = done[done < date.today().isoformat()]
    return int(done.index.max()) if len(done) else 0


def build_frame(refresh: bool = False) -> pd.DataFrame:
    if CACHE.exists() and not refresh and CACHE.stat().st_mtime > PANEL.stat().st_mtime:
        cached = pd.read_pickle(CACHE)
        if "vacated_report" in cached and ("us_xfp" in cached or not XFP.exists()) \
                and ("us_gl_share" in cached or not GL.exists()) \
                and ("us_tprr" in cached or not ROUTES.exists()):
            return cached
    panel = pd.read_csv(PANEL, low_memory=False)
    games = pd.read_csv(GAMES, low_memory=False)
    # Drop any week not fully played, so a Thursday-only week can't become a target.
    cur = int(panel["season"].max())
    panel = panel[(panel["season"] < cur) | (panel["week"] <= last_complete_week(games, cur))]
    panel = panel[panel["position"].isin(POSITIONS)]
    d = add_history(add_target(panel))
    imp = implied_totals(games).rename(columns={"week": "y_week", "implied": "imp_next"})
    d = d.merge(imp, on=["season", "y_week", "team"], how="left")
    team_imp = implied_totals(games).rename(columns={"implied": "imp_now"})
    d = d.merge(team_imp, on=["season", "week", "team"], how="left")
    from src.round3 import INJ, load_injuries
    if INJ.exists():
        d = add_vacated(d, games, load_injuries())
    if XFP.exists():  # edge-research X1/X2 features; new columns only, existing ideas don't read them
        from src.xfp import add_xfp_features
        d = add_xfp_features(d, pd.read_csv(XFP))
    if ROUTES.exists():  # improvement #7: route share, targets and yards per route (participation data, 2016-2025)
        from src.routes import add_route_features
        d = add_route_features(d, pd.read_csv(ROUTES))
    if GL.exists():  # edge-research G1 goal-line carry share
        from src.xfp import add_gl_features
        d = add_gl_features(d, pd.read_csv(GL))
    d = d.sort_values(KEY).reset_index(drop=True)
    d.to_pickle(CACHE)
    return d


def eval_mask(d: pd.DataFrame) -> pd.Series:
    return d["y"].notna() & (d["g"] >= MIN_GAMES) & d["season"].isin(TEST_SEASONS)


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def walk_forward(frame: pd.DataFrame, fn: Callable, test_seasons=TEST_SEASONS) -> pd.Series:
    """Predictions for rows in test_seasons; each season sees only earlier seasons."""
    out = pd.Series(np.nan, index=frame.index)
    for s in test_seasons:
        test = frame[frame["season"] == s]
        if test.empty:
            continue
        train = frame[frame["season"] < s]
        pred = np.asarray(fn(train, test), dtype=float)
        if len(pred) != len(test):
            raise ValueError(f"idea returned {len(pred)} predictions for {len(test)} rows")
        out.loc[test.index] = pred
    return out


def score(d: pd.DataFrame, pred: pd.Series) -> dict:
    m = eval_mask(d) & pred.notna()
    y, p = d.loc[m, "y"], pred[m]
    err = (y - p).abs()
    res = dict(n=int(m.sum()), mae=err.mean(), rmse=float(np.sqrt(((y - p) ** 2).mean())),
               r2=1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    sub = d.loc[m, ["season", "week", "position"]].assign(y=y, p=p)
    rho = [g["p"].corr(g["y"], method="spearman") for _, g in sub.groupby(["season", "week", "position"])
           if len(g) >= 10 and g["p"].nunique() > 1]
    res["spearman"] = float(np.mean(rho)) if rho else float("nan")
    for s in TEST_SEASONS:
        res[f"mae_{s}"] = err[d.loc[m, "season"] == s].mean()
    for pos in POSITIONS:
        res[f"mae_{pos}"] = err[d.loc[m, "position"] == pos].mean()
    return res


def _git() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return ""


def _registry() -> dict:
    """Ideas register on the importable module, which differs from __main__ under `python -m`."""
    import src.lab_ideas  # noqa: F401
    import src.points_lab as lab
    return lab.REGISTRY


def run(names: list[str], d: pd.DataFrame | None = None, save: bool = True) -> pd.DataFrame:
    REGISTRY = _registry()
    d = build_frame() if d is None else d
    rows = []
    PREDS.mkdir(parents=True, exist_ok=True)
    for n in names:
        desc, fn = REGISTRY[n]
        pred = walk_forward(d, fn)
        r = dict(idea=n, description=desc, **score(d, pred), git=_git(),
                 run_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"))
        rows.append(r)
        pd.DataFrame({"player_id": d["player_id"], "season": d["season"], "week": d["week"], "pred": pred}) \
            .dropna().to_csv(PREDS / f"{n}.csv.gz", index=False)
        print(f"{n:24s} MAE {r['mae']:.3f}  RMSE {r['rmse']:.3f}  rank-corr {r['spearman']:.3f}  (n={r['n']})")
    df = pd.DataFrame(rows)
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        old = pd.read_csv(BOARD) if BOARD.exists() else pd.DataFrame()
        old = old[~old.get("idea", pd.Series(dtype=str)).isin(names)] if len(old) else old
        pd.concat([old, df], ignore_index=True).sort_values("mae").to_csv(BOARD, index=False)
    return df


def _load_pred(d: pd.DataFrame, name: str) -> pd.Series:
    p = pd.read_csv(PREDS / f"{name}.csv.gz")
    return d[KEY].merge(p, on=KEY, how="left")["pred"].set_axis(d.index)


def compare(a: str, b: str, d: pd.DataFrame | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired MAE difference a - b, bootstrapping whole players (their rows are correlated)."""
    d = build_frame() if d is None else d
    pa, pb = _load_pred(d, a), _load_pred(d, b)
    m = eval_mask(d) & pa.notna() & pb.notna()
    diff = ((d.loc[m, "y"] - pa[m]).abs() - (d.loc[m, "y"] - pb[m]).abs())
    by = diff.groupby(d.loc[m, "player_id"]).agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(by), (n_boot, len(by)))
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    boots = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    seasons = {int(k): float(v) for k, v in diff.groupby(d.loc[m, "season"]).mean().items()}
    return dict(a=a, b=b, mae_diff=float(diff.mean()), ci_lo=float(lo), ci_hi=float(hi),
                a_better_seasons=sum(v < 0 for v in seasons.values()), by_season=seasons)


# --------------------------------------------------------------------------
# analyses that are not ideas
# --------------------------------------------------------------------------

def stability(d: pd.DataFrame | None = None, min_games: int = 12) -> pd.DataFrame:
    """Split-half reliability of each stat, and games needed for reliability 0.5.

    For each player-season with at least `min_games` games, compare the mean of
    odd-numbered games with the mean of even-numbered games. The correlation
    across players is the reliability of a half-season mean; Spearman-Brown turns
    it into the number of games at which signal equals noise (r = 0.5).
    """
    d = build_frame() if d is None else d
    d = d[d["season"] < max(TEST_SEASONS)].copy()
    d["half"] = d.groupby(["player_id", "season"]).cumcount() % 2
    n = d.groupby(["player_id", "season"])["pts"].transform("size")
    d = d[n >= min_games]
    rows = []
    for pos in POSITIONS:
        for stat in ["pts"] + USAGE:
            h = d[d["position"] == pos].pivot_table(index=["player_id", "season"], columns="half", values=stat)
            h = h.dropna()
            if len(h) < 20:
                continue
            r = h[0].corr(h[1])
            half_n = n[d.index].groupby([d["player_id"], d["season"]]).first().reindex(h.index).mean() / 2
            k50 = half_n * (1 - r) / r if r > 0 else np.inf  # Spearman-Brown: games for r=0.5
            rows.append(dict(position=pos, stat=stat, player_seasons=len(h), split_half_r=r, games_to_r50=k50))
    return pd.DataFrame(rows)


def intervals(name: str, d: pd.DataFrame | None = None, level: float = 0.8) -> pd.DataFrame:
    """Coverage of a `level` interval built from earlier test seasons' residuals, by position."""
    d = build_frame() if d is None else d
    p = _load_pred(d, name)
    m = eval_mask(d) & p.notna()
    r = (d.loc[m, "y"] - p[m]).rename("r").to_frame().join(d.loc[m, ["season", "position"]])
    a = (1 - level) / 2
    rows = []
    for s in TEST_SEASONS[1:]:
        past, now = r[r["season"] < s], r[r["season"] == s]
        for pos in POSITIONS:
            pr, nr = past[past["position"] == pos]["r"], now[now["position"] == pos]["r"]
            if pr.empty or nr.empty:
                continue
            lo, hi = pr.quantile([a, 1 - a])
            rows.append(dict(season=s, position=pos, lo=lo, hi=hi, width=hi - lo,
                             coverage=float(((nr >= lo) & (nr <= hi)).mean()), n=len(nr)))
    return pd.DataFrame(rows)


Z90 = 1.2815515655446004  # standard normal 90th percentile


def sort_quantiles(q: np.ndarray) -> np.ndarray:
    """Quantile models fit separately can cross; sorting each row restores q10 <= q50 <= q90."""
    return np.sort(np.asarray(q, dtype=float), axis=1)


def two_game_range(q10, q50, q90):
    """Approximate 10/50/90 of a two-game total from one game's quantiles.

    Treats the games as independent and the per-game spread as normal with
    sd = (q90 - q10) / (2 * 1.2816). Ignores skew, streaks and same-team stacks,
    so it is a rough range, not a fitted one.
    """
    sd = (np.asarray(q90) - np.asarray(q10)) / (2 * Z90)
    mid = 2 * np.asarray(q50)
    half = Z90 * sd * np.sqrt(2)
    return mid - half, mid, mid + half


QUANTILES = (0.1, 0.5, 0.9)


def quantile_preds(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Walk-forward 10/50/90 quantile boosting, per position, hgb_all_vegas features."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from src.lab_ideas import POINTS_F, PRIOR_F, USAGE_F, VEGAS_F, _rows
    d = build_frame() if d is None else d
    feats = POINTS_F + USAGE_F + PRIOR_F + VEGAS_F
    out = pd.DataFrame(np.nan, index=d.index, columns=[f"q{int(a * 100)}" for a in QUANTILES])
    for s in TEST_SEASONS:
        test = d[d["season"] == s]
        tr = _rows(d[d["season"] < s])
        for pos in POSITIONS:
            a, b = tr[tr["position"] == pos], test[test["position"] == pos]
            if a.empty or b.empty:
                continue
            f = [c for c in feats if a[c].notna().any()]
            cols = []
            for al in QUANTILES:
                m = HistGradientBoostingRegressor(loss="quantile", quantile=al, max_depth=3, max_iter=300,
                                                  learning_rate=0.05, min_samples_leaf=40, random_state=0)
                m.fit(a[f], a["y"])
                cols.append(m.predict(b[f]))
            out.loc[b.index] = sort_quantiles(np.column_stack(cols))
    res = pd.concat([d[KEY + ["position"]], out], axis=1).dropna(subset=["q50"])
    PREDS.mkdir(parents=True, exist_ok=True)
    res.to_csv(PREDS / "quantiles.csv.gz", index=False)
    return res


def quantile_eval(d: pd.DataFrame | None = None) -> pd.DataFrame:
    """Registered rule Q1: quantile intervals against residual intervals, 2024-2026, by position."""
    d = build_frame() if d is None else d
    q = pd.read_csv(PREDS / "quantiles.csv.gz")
    m = eval_mask(d)
    e = d.loc[m, KEY + ["position", "y"]].merge(q.drop(columns="position"), on=KEY, how="inner")
    e = e[e["season"] >= TEST_SEASONS[1]]
    resid = intervals("hgb_all_vegas", d)
    p = _load_pred(d, "hgb_all_vegas")
    rows = []
    for pos in POSITIONS:
        g = e[e["position"] == pos]
        cov = float(((g["y"] >= g["q10"]) & (g["y"] <= g["q90"])).mean())
        width = float((g["q90"] - g["q10"]).mean())
        pin = {a: float(np.mean(np.maximum(a * (g["y"] - g[f"q{int(a*100)}"]), (a - 1) * (g["y"] - g[f"q{int(a*100)}"])))) for a in QUANTILES}
        r = resid[resid["position"] == pos]
        rows.append(dict(position=pos, n=len(g), quantile_coverage=cov, quantile_width=width,
                         residual_coverage=float((r["coverage"] * r["n"]).sum() / r["n"].sum()),
                         residual_width=float((r["width"] * r["n"]).sum() / r["n"].sum()),
                         pinball_q10=pin[0.1], pinball_q50=pin[0.5], pinball_q90=pin[0.9]))
    t = pd.DataFrame(rows)
    ok_cov = t["quantile_coverage"].between(0.77, 0.83).all()
    narrower = int((t["quantile_width"] <= t["residual_width"]).sum())
    t.attrs["decision"] = ("adopt quantile intervals" if ok_cov and narrower >= 3 else
                           "keep residual intervals (quantile coverage out of range)" if not ok_cov else
                           "keep residual intervals (quantiles wider at 2+ positions)")
    return t


STARTABLE = {"QB": 12, "RB": 30, "WR": 42, "TE": 12}  # league starters incl. FLEX (draft D2 split, rounded)


def projection_tier(d: pd.DataFrame, pred: pd.Series) -> pd.Series:
    """Tier from a player's projection rank among his position that week: top (best half of startable),
    starter (rest of startable), fringe (improvement #2, red-team finding that ranges under-cover starters)."""
    r = pred.groupby([d["season"], d["week"], d["position"]]).rank(ascending=False, method="first")
    n = d["position"].map(STARTABLE)
    return pd.Series(np.where(r <= n / 2, "top", np.where(r <= n, "starter", "fringe")), index=d.index)


def tier_quantiles(d: pd.DataFrame, p: pd.Series, m: pd.Series, level: float = 0.8):
    """Error quantiles by (position, tier) from the rows in mask m."""
    a = (1 - level) / 2
    tier = projection_tier(d, p)
    e = (d.loc[m, "y"] - p[m]).groupby([d.loc[m, "position"], tier[m]])
    return e.quantile(a), e.quantile(1 - a), tier


def ranges(season: int, week: int, roster_path: str | Path, level: float = 0.8, target_week: int | None = None,
           espn_path: str | Path | None = None) -> pd.DataFrame:
    """Next-game and approximate two-game 10/50/90 for each rostered skill player.

    Uses the method rule Q1 selected (Nov 27, 2026): the hgb_all_vegas median
    projection plus the position's error quantiles from earlier test seasons.
    The quantile-boosting intervals failed coverage at QB and TE and are not used.
    """
    from src.playoffs import load_roster, name_key
    d = build_frame()
    p = _load_pred(d, DEFAULT_PROJECTION)
    m = eval_mask(d) & p.notna() & (d["season"] < season)
    a = (1 - level) / 2
    # Tier-aware next-game ranges (improvement #2): error quantiles by position and weekly projection tier.
    lo_q, hi_q, tier = tier_quantiles(d, p, m, level)
    # A player who sat out `week` (bye, injury) uses his latest game before it.
    now = d[(d["season"] == season) & (d["week"] <= week)].assign(q50=p, tier=tier).dropna(subset=["q50"])
    now = now.sort_values("week").groupby("player_id").tail(1)
    now = now[["player_id", "player_display_name", "position", "team", "week", "q50", "tier"]].rename(columns={"week": "as_of_week"}).copy()
    key = list(zip(now["position"], now["tier"]))
    now["q10"] = now["q50"] + [lo_q.get(k, np.nan) for k in key]
    now["q90"] = now["q50"] + [hi_q.get(k, np.nan) for k in key]
    now["key"] = name_key(now["player_display_name"]).to_numpy()
    # Two-game range: empirical two-game errors from earlier seasons (round-3 E5b,
    # which passed coverage in 2024-2026 and 2014-2022; the normal approximation
    # two_game_range() under-covered at RB and WR in both).
    from src.round3 import two_ahead
    y2 = two_ahead(d).reindex(d.index)
    m2 = m & y2.notna()
    r2 = (y2[m2] - 2 * p[m2]).groupby(d.loc[m2, "position"])
    lo2, hi2 = r2.quantile(a), r2.quantile(1 - a)
    r = load_roster(roster_path)
    r["key"] = name_key(r["name"]).to_numpy()
    t = r.merge(now.drop(columns="position"), on="key", how="left")
    t = t.assign(two_game_q10=2 * t["q50"] + t["position"].map(lo2), two_game_q50=2 * t["q50"],
                 two_game_q90=2 * t["q50"] + t["position"].map(hi2))
    # Chance he plays next week (round-3 E2, src/availability.py), and expected points.
    from src.availability import play_probability
    tw = target_week or week + 1
    pp = play_probability(season, tw, t["player_id"].dropna(), d)
    t = t.merge(pp[["player_id", "p_play", "report_status", "practice_status"]], on="player_id", how="left")
    t["target_week"] = tw
    t["exp_next"] = t["p_play"] * t["q50"]
    from src.gaps import apply_first_game_back, load_fgb_offsets
    offsets = load_fgb_offsets()  # rule #13 (passed Nov 28, 2026): returning players run about 1 point low
    t = apply_first_game_back(t.assign(season=season), pd.read_csv(GAMES, low_memory=False), offsets) \
        if offsets else t.assign(first_game_back=False)
    if "has_report" in pp and not bool(pp["has_report"].any()):
        # Red-team finding: with no game-status report yet (Tuesday, Wednesday), p_play misses players who will be ruled out.
        print("WARNING: no injury report for the target week yet; p_play can't see who will be ruled out. Check ESPN's injury status.")
    cols = ["name", "position", "team", "as_of_week", "target_week", "p_play", "report_status", "practice_status",
            "exp_next", "q10", "q50", "q90", "two_game_q10", "two_game_q50", "two_game_q90", "first_game_back"]
    if espn_path:
        t = blend_with_espn(t, pd.read_csv(espn_path))
        cols = cols[:9] + ["espn_proj", "blend"] + cols[9:]
    t = t[cols].sort_values(["position", "q50"], ascending=[True, False])
    return t.round({c: 1 for c in cols if c not in ("p_play",)}).round({"p_play": 2})


def is_tie(a_proj: float, b_proj: float, a_spread: float, b_spread: float) -> bool:
    """Two projections are a tie when their gap is smaller than the spread of the gap itself,
    sqrt(a_spread^2 + b_spread^2), from the bagged refits (improvement #9)."""
    return abs(a_proj - b_proj) < float(np.hypot(a_spread, b_spread))


def bagged_spread(season: int, week: int, n_bags: int = 10, frac: float = 0.9, seed: int = 0) -> pd.DataFrame:
    """Refit the default projection on 10 random 90% subsamples of training players (seasons before `season`);
    report each player's mean and standard deviation for his latest game through `week`."""
    REG = _registry()
    _, fn = REG[DEFAULT_PROJECTION]
    d = build_frame()
    train = d[d["season"] < season]
    test = d[(d["season"] == season) & (d["week"] <= week)]
    test = test.sort_values("week").groupby("player_id").tail(1)
    players = train["player_id"].unique()
    rng = np.random.default_rng(seed)
    preds = []
    for _ in range(n_bags):
        keep = set(rng.choice(players, int(frac * len(players)), replace=False))
        preds.append(np.asarray(fn(train[train["player_id"].isin(keep)], test), float))
    P = np.vstack(preds)
    out = test[["player_id", "player_display_name", "position", "team", "week"]].copy()
    out["bag_mean"], out["spread"] = P.mean(0), P.std(0, ddof=1)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / f"bagged_spread_{season}_wk{week:02d}.csv", index=False)
    return out


def blend_with_espn(t: pd.DataFrame, espn: pd.DataFrame) -> pd.DataFrame:
    """Add ESPN's projection and the average of it and our median (round-3 E1: the average
    beat ESPN on points in every 2023-2026 season; ESPN alone still set better lineups, E7)."""
    from src.playoffs import name_key
    e = espn.copy()
    e["key"] = name_key(e["name"]).to_numpy()
    e = e.drop_duplicates("key").set_index("key")["proj"]
    t = t.copy()
    t["espn_proj"] = name_key(t["name"]).map(e).to_numpy()
    # E1 validated the average only on games played. ESPN at 0 means it expects him out
    # (or on bye), so there is no "if he plays" number to average; leave it blank.
    t["blend"] = ((t["q50"] + t["espn_proj"]) / 2).where(t["espn_proj"] > 0)
    return t


def report() -> str:
    b = pd.read_csv(BOARD).sort_values("mae")
    cols = ["idea", "mae", "rmse", "spearman", "r2"] + [f"mae_{s}" for s in TEST_SEASONS] + [f"mae_{p}" for p in POSITIONS]
    t = b[cols].copy()
    for c in cols[1:]:
        t[c] = t[c].map(lambda v: f"{v:.3f}")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in t.itertuples(index=False)]
    md = "# Points-prediction leaderboard\n\nGenerated by `python -m src.points_lab report`. Lower MAE is better; rank-corr is the mean Spearman correlation within each season, week, and position.\n\n" + "\n".join(lines) + "\n"
    (OUT / "LEADERBOARD.md").write_text(md)
    return md


def main(argv: list[str] | None = None) -> int:
    REGISTRY = _registry()
    ap = argparse.ArgumentParser(description="points-prediction lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    r = sub.add_parser("run"); r.add_argument("ideas", nargs="*"); r.add_argument("--all", action="store_true")
    c = sub.add_parser("compare"); c.add_argument("a"); c.add_argument("b")
    sub.add_parser("stability")
    i = sub.add_parser("intervals"); i.add_argument("idea")
    sub.add_parser("report")
    sub.add_parser("refresh")
    sub.add_parser("quantiles")
    rg = sub.add_parser("ranges"); rg.add_argument("--season", type=int, required=True); rg.add_argument("--week", type=int, required=True)
    rg.add_argument("--roster", default=str(ROOT / "data" / "roster.yaml"))
    rg.add_argument("--target-week", type=int, help="week to estimate chance to play (default: week + 1)")
    rg.add_argument("--espn", help="CSV of ESPN projections for the target week: columns name, proj")
    a = ap.parse_args(argv)
    pd.set_option("display.width", 160)
    if a.cmd == "list":
        for k, (desc, _) in REGISTRY.items():
            print(f"{k:24s} {desc}")
    elif a.cmd == "run":
        run(list(REGISTRY) if a.all else a.ideas)
    elif a.cmd == "compare":
        print(compare(a.a, a.b))
    elif a.cmd == "stability":
        s = stability(); s.to_csv(OUT / "stability.csv", index=False); print(s.round(3).to_string(index=False))
    elif a.cmd == "intervals":
        t = intervals(a.idea); t.to_csv(OUT / f"intervals_{a.idea}.csv", index=False); print(t.round(3).to_string(index=False))
    elif a.cmd == "report":
        print(report())
    elif a.cmd == "refresh":
        build_frame(refresh=True)
    elif a.cmd == "quantiles":
        quantile_preds()
        t = quantile_eval(); t.to_csv(OUT / "quantile_eval.csv", index=False)
        print(t.round(3).to_string(index=False)); print("Q1:", t.attrs["decision"])
    elif a.cmd == "ranges":
        t = ranges(a.season, a.week, a.roster, target_week=a.target_week, espn_path=a.espn)
        dst = ROOT / "outputs" / "playoffs" / str(a.season); dst.mkdir(parents=True, exist_ok=True)
        t.to_csv(dst / f"roster_ranges_wk{a.week:02d}.csv", index=False); print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
