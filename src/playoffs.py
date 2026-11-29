"""Rank waiver adds by what they add to YOUR starting lineup in the fantasy playoffs.

The weekly table (src/weekly.py) answers "who on the wire will score most over
the next three weeks". In December that is the wrong question. A pickup is worth
something in the playoffs only if

1. his NFL team plays in the playoff weeks (a bye in a two-week matchup costs
   half the matchup), and
2. he would start over someone already on the roster in those weeks.

So the score here is lineup gain: the starting-lineup points the roster gains
across the playoff weeks if the candidate is added and the least useful player
is dropped, with each week's lineup set optimally (1 QB, 2 RB, 3 WR, 1 TE,
1 FLEX from RB/WR/TE). Points in the final only matter if the semifinal is won,
so final-round weeks are weighted by the chance of getting there.

The per-game projection is chosen by the backtest in this module, not by taste:
`python -m src.playoffs --backtest` replays 2022-2025, ranks each position's
wire pool at decision weeks 10-13 by several projections, and scores each
ranking on the points the players actually scored in NFL weeks 14-17. The
repo's standing finding (models/MODEL_CARD.md, outputs/diagnostics) is that a
fitted model is hard to tell from a naive sort, so the naive sorts are the
baselines every projection has to beat.

What this deliberately leaves out: K and D/ST (scored elsewhere), injuries
(tested dead as a predictor in this repo), matchups and Vegas lines (likewise),
and availability in any particular league. Pass --available with a list of
names from your league's free-agent pool to restrict the candidates.

Run:
    python -m src.playoffs --backtest
    python -m src.playoffs --season 2026 --week 11 --weeks 14 15 16 17 \
        --roster data/roster.yaml --available data/history/league/free_agents_2026_wk12.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PANEL_PATH = ROOT / "data" / "processed" / "panel.csv"
GAMES_PATH = ROOT / "data" / "raw" / "games.csv"
OUT_DIR = ROOT / "outputs" / "playoffs"
MODEL_PREDS = ROOT / "outputs" / "experiments" / "preds" / "hgb_all_vegas.csv.gz"
# Round-3 E3 wire model, refit on the current lab frame by `python scripts/e3_pooled.py --refit main`.
WIRE_PREDS = ROOT / "outputs" / "experiments" / "e3_pooled" / "preds" / "wire_fwd3_main.csv.gz"
# Pickup ranking default: wire_ppg passed the pooled E3 rule (docs/rules/e3_pooled.md, Nov 28, 2026).
DEFAULT_METHOD = "wire_ppg"

SUFFIX = r"\s+(jr|sr|ii|iii|iv|v)$"


def name_key(names) -> pd.Series:
    """Match key across ESPN and nflverse: lowercase, no periods or apostrophes, no suffix."""
    s = pd.Series(names, dtype="string").str.lower().str.replace(r"[.'’]", "", regex=True).str.strip()
    return s.str.replace(SUFFIX, "", regex=True).str.strip()


SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "FLEX": 1}
FLEX_POS = ("RB", "WR", "TE")
SKILL = ("QB", "RB", "WR", "TE")

# Backtest design, fixed before looking at results.
BT_SEASONS = (2022, 2023, 2024, 2025)
BT_DECISION_WEEKS = (10, 11, 12, 13)
BT_WINDOW = (14, 15, 16, 17)
BT_TOP_K = 3
SHRINK_K = 3.0  # games of prior weight in the shrunk projection


# --------------------------------------------------------------------------
# schedule
# --------------------------------------------------------------------------

def games_by_week(games: pd.DataFrame, season: int, weeks) -> dict[tuple[str, int], int]:
    """(team, week) -> number of regular-season games. Missing key means a bye."""
    g = games[(games["season"] == season) & (games["game_type"] == "REG") & games["week"].isin(list(weeks))]
    out: dict[tuple[str, int], int] = {}
    for side in ("home_team", "away_team"):
        for (team, week), n in g.groupby([side, "week"]).size().items():
            out[(team, int(week))] = out.get((team, int(week)), 0) + int(n)
    return out


# --------------------------------------------------------------------------
# lineup arithmetic
# --------------------------------------------------------------------------

def best_lineup_points(players: pd.DataFrame, value: str = "ppg") -> float:
    """Points of the best legal lineup from `players` (columns position, value)."""
    total = 0.0
    used: set = set()
    p = players.sort_values(value, ascending=False)
    for pos in ("QB", "RB", "WR", "TE"):
        top = p[p["position"] == pos].head(SLOTS[pos])
        total += float(top[value].sum())
        used.update(top.index)
    rest = p[p["position"].isin(FLEX_POS) & ~p.index.isin(list(used))].head(SLOTS["FLEX"])
    return total + float(rest[value].sum())


def _week_values(roster: pd.DataFrame, gbw: dict, week: int) -> pd.DataFrame:
    r = roster.copy()
    avail = r[f"avail_{week}"].fillna(1.0).to_numpy() if f"avail_{week}" in r else np.ones(len(r))
    r["wk"] = [ppg * gbw.get((team, week), 0) * a for ppg, team, a in zip(r["ppg"], r["team"], avail)]
    return r


def lineup_points_by_week(roster: pd.DataFrame, gbw: dict, weeks) -> dict[int, float]:
    return {w: best_lineup_points(_week_values(roster, gbw, w), "wk") for w in weeks}


def lineup_gain(
    roster: pd.DataFrame,
    cand: pd.Series,
    games: pd.DataFrame,
    season: int,
    weeks,
    weights: dict[int, float] | None = None,
    protected: set | None = None,
    rb_cap: int | None = None,
) -> tuple[float, str | None]:
    """Weighted starting-lineup points gained by adding `cand` and dropping one player.

    The drop is the roster player whose loss costs least once the candidate is
    in; ties go to the lower projection. Returns (gain, drop_name).
    """
    weights = weights or {w: 1.0 for w in weeks}
    gbw = games_by_week(games, season, weeks)
    roster = roster.reset_index(drop=True)
    base = lineup_points_by_week(roster, gbw, weeks)
    cand_row = pd.DataFrame([cand[["name", "position", "team", "ppg"]].to_dict()])
    protected = protected or set()
    # RB cap (red team RT-34): with the cap already reached, an RB add must drop an RB.
    rb_full = rb_cap is not None and cand["position"] == "RB" and (roster["position"] == "RB").sum() >= rb_cap
    best_gain, best_drop, best_ppg = -np.inf, None, np.inf
    for i, row in roster.iterrows():
        if row["name"] in protected or (rb_full and row["position"] != "RB"):
            continue  # never drop an Out or IR player (RT-31); keep the roster legal (RT-34)
        new = pd.concat([roster.drop(index=i), cand_row], ignore_index=True)
        pts = lineup_points_by_week(new, gbw, weeks)
        gain = sum(weights[w] * (pts[w] - base[w]) for w in weeks)
        better = gain > best_gain + 1e-9 or (abs(gain - best_gain) <= 1e-9 and row["ppg"] < best_ppg)
        if better:
            best_gain, best_drop, best_ppg = gain, row["name"], row["ppg"]
    return max(float(best_gain), 0.0), best_drop


# --------------------------------------------------------------------------
# projections
# --------------------------------------------------------------------------

def window_actual(panel: pd.DataFrame, season: int, weeks) -> pd.Series:
    """Actual points per player over `weeks`; a week with no row counts as 0."""
    p = panel[(panel["season"] == season) & panel["week"].isin(list(weeks))]
    return p.groupby("player_id")["pts"].sum()


def player_rates(panel: pd.DataFrame, season: int, through_week: int) -> pd.DataFrame:
    """Season-to-date scoring rates per player as of the Monday after `through_week`."""
    p = panel[(panel["season"] == season) & (panel["week"] <= through_week) & panel["pts"].notna()]
    p = p.sort_values("week")
    g = p.groupby("player_id")
    rates = pd.DataFrame(
        {
            "name": g["player_display_name"].last(),
            "position": g["position"].last(),
            "team": g["team"].last(),
            "games": g["pts"].size(),
            "season_ppg": g["pts"].mean(),
            "recent4_ppg": g["pts"].apply(lambda s: s.tail(4).mean()),
            "last_week": p[p["week"] == through_week].set_index("player_id")["pts"],
        }
    )
    rates["last_week"] = rates["last_week"].fillna(0.0)
    return rates


def add_projections(rates: pd.DataFrame, pool_ids, window_games: pd.Series) -> pd.DataFrame:
    """Per-game projections, and window totals (per-game x games in the window)."""
    r = rates.copy()
    prior = r.loc[r.index.isin(list(pool_ids))].groupby("position")["season_ppg"].mean()
    pm = r["position"].map(prior).fillna(r["season_ppg"].mean())
    r["shrunk_ppg"] = (r["games"] * r["season_ppg"] + SHRINK_K * pm) / (r["games"] + SHRINK_K)
    r["window_games"] = r["team"].map(window_games).fillna(0)
    for m in ("last_week", "season_ppg", "recent4_ppg", "shrunk_ppg"):
        r[f"{m}_x_games"] = r[m] * r["window_games"]
    return r


def attach_model(rates: pd.DataFrame, preds: pd.DataFrame, season: int, week: int, col: str = "model_ppg") -> pd.DataFrame:
    """Add `model_ppg`: the points lab's walk-forward next-game prediction made after `week`.

    Players without a prediction keep their shrunk average, so the column is never empty.
    """
    r = rates.copy()
    p = preds[(preds["season"] == season) & (preds["week"] == week)].drop_duplicates("player_id")
    r[col] = r.index.map(p.set_index("player_id")["pred"])
    r[col] = r[col].fillna(r["shrunk_ppg"])
    if "window_games" in r:
        r[f"{col}_x_games"] = r[col] * r["window_games"]
    return r


def attach_wire(rates: pd.DataFrame, preds: pd.DataFrame, season: int, week: int) -> pd.DataFrame:
    """`wire_ppg`: each player's latest wire-model prediction at or before `week` (final review, Nov 28:
    players on bye or who didn't play have no row that week). No prediction at all -> NaN and `wire_missing`."""
    r = rates.copy()
    p = preds[(preds["season"] == season) & (preds["week"] <= week)].sort_values("week").drop_duplicates("player_id", keep="last")
    r["wire_ppg"] = r.index.map(p.set_index("player_id")["pred"])
    r["wire_missing"] = r["wire_ppg"].isna()
    return r


def order_board(t: pd.DataFrame) -> pd.DataFrame:
    """Rank by lineup gain, then by wire_ppg (the E3 rule ranks pickups), players without a prediction last."""
    return t.sort_values(["gain_weighted", "wire_ppg"], ascending=[False, False], na_position="last").reset_index(drop=True)


def load_model_preds(path: Path = MODEL_PREDS) -> pd.DataFrame | None:
    return pd.read_csv(path) if Path(path).exists() else None


METHODS = (
    "last_week",
    "season_ppg",
    "recent4_ppg",
    "shrunk_ppg",
    "last_week_x_games",
    "season_ppg_x_games",
    "recent4_ppg_x_games",
    "shrunk_ppg_x_games",
    "model_ppg",
    "model_ppg_x_games",
    "wire_ppg",
    "wire_ppg_x_games",
)
BASELINE = "last_week"  # the repo's naive benchmark


# --------------------------------------------------------------------------
# backtest
# --------------------------------------------------------------------------

def backtest(panel: pd.DataFrame, games: pd.DataFrame, seasons=BT_SEASONS, preds: pd.DataFrame | None = None,
             extra: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """One row per (season, decision week, position, method): top-k actual window points.

    model_ppg rows appear only when `preds` (the points lab's predictions) covers the season.
    """
    rows = []
    for season in seasons:
        actual = window_actual(panel, season, BT_WINDOW)
        gbw = games_by_week(games, season, BT_WINDOW)
        wg = pd.Series({t: sum(gbw.get((t, w), 0) for w in BT_WINDOW) for t, _ in gbw})
        for dw in BT_DECISION_WEEKS:
            wk = panel[(panel["season"] == season) & (panel["week"] == dw) & panel["on_wire"] & panel["snap"].notna()]
            pool = wk[wk["position"].isin(SKILL)]["player_id"].unique()
            rates = add_projections(player_rates(panel, season, dw), pool, wg)
            have_model = preds is not None and ((preds["season"] == season) & (preds["week"] == dw)).any()
            if have_model:
                rates = attach_model(rates, preds, season, dw)
            for col, ep in (extra or {}).items():
                if ((ep["season"] == season) & (ep["week"] == dw)).any():
                    rates = attach_model(rates, ep, season, dw, col=col)
            for col, ep in (extra or {}).items():
                if ((ep["season"] == season) & (ep["week"] == dw)).any():
                    rates = attach_model(rates, ep, season, dw, col=col)
            rates = rates.loc[rates.index.isin(pool)]
            rates["actual"] = actual.reindex(rates.index).fillna(0.0)
            for pos, grp in rates.groupby("position"):
                if len(grp) < BT_TOP_K * 2:
                    continue
                best = grp["actual"].nlargest(BT_TOP_K).sum()
                for m in METHODS:
                    if m not in grp:
                        continue
                    top = grp.sort_values([m, "season_ppg"], ascending=False).head(BT_TOP_K)
                    rho = grp[m].rank().corr(grp["actual"].rank())
                    rows.append(
                        dict(season=season, decision_week=dw, position=pos, method=m,
                             pool=len(grp), topk_actual=float(top["actual"].sum()),
                             oracle=float(best), spearman=float(rho))
                    )
    return pd.DataFrame(rows)


def summarize(bt: pd.DataFrame, n_boot: int = 4000, seed: int = 0, baseline: str = BASELINE) -> pd.DataFrame:
    """Each method against the naive baseline, with a cluster bootstrap over seasons x positions.

    Decision weeks inside one season share the same outcome window, so they are
    not independent. Resampling whole (season, position) clusters keeps that
    dependence in the interval instead of pretending there are 4x as many draws.
    """
    rng = np.random.default_rng(seed)
    wide = bt.pivot_table(index=["season", "position", "decision_week"], columns="method", values="topk_actual")
    clusters = wide.groupby(level=["season", "position"])
    out = []
    for m in [m for m in METHODS if m in wide]:
        diff = (wide[m] - wide[baseline]) / BT_TOP_K / len(BT_WINDOW)  # points per pick per week
        per = diff.groupby(level=["season", "position"]).mean().dropna()
        keys = list(per.index)
        boots = [per.iloc[rng.integers(0, len(keys), len(keys))].mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        sub = bt[bt["method"] == m]
        out.append(
            dict(method=m,
                 topk_pts_per_pick_week=sub["topk_actual"].mean() / BT_TOP_K / len(BT_WINDOW),
                 share_of_oracle=sub["topk_actual"].sum() / sub["oracle"].sum(),
                 spearman=sub["spearman"].mean(),
                 vs_baseline=per.mean(), ci_lo=lo, ci_hi=hi, clusters=len(keys),
                 better_clusters=int((per > 0).sum()))
        )
    return pd.DataFrame(out).sort_values("vs_baseline", ascending=False)


# --------------------------------------------------------------------------
# current-season scoring
# --------------------------------------------------------------------------

def is_out(status: pd.Series) -> pd.Series:
    """True for players who can't play now: ESPN's OUT and INJURY_RESERVE codes, and the spellings
    src.trades.effective_proj accepts (red team RT-15). Doubtful counts as out there, but here the board
    keeps him, since a Doubtful player may still play in a later playoff week."""
    from src.trades import STATUS_ALIASES
    s = status.fillna("").astype(str).str.strip().str.upper().str.replace(" ", "_").replace(STATUS_ALIASES)
    return s.isin({"OUT", "INJURY_RESERVE", "SUSPENSION", "INJURED"})


RB_CAP = 5
OUT_RATES = Path(__file__).resolve().parents[1] / "outputs" / "experiments" / "improve" / "out_return_rates.json"


def return_weights(status: pd.Series, rates: dict, tagged_week: int, weeks) -> pd.DataFrame:
    """Per-week multipliers on each player's points (rows: status.index, columns: weeks). An Out (not IR)
    player counts 0 in his tagged week and rates[k] k weeks later (rule #12); IR and suspended players 0;
    everyone else 1. Red team RT-31."""
    s = status.fillna("").astype(str).str.strip().str.upper().str.replace(" ", "_")
    out = pd.DataFrame(1.0, index=status.index, columns=list(weeks))
    gone = is_out(status) & (s != "OUT")
    for w in weeks:
        k = w - tagged_week
        out.loc[s == "OUT", w] = 0.0 if k <= 0 else float(rates.get(k, rates.get(max(rates), 1.0)) if rates else 1.0)
        out.loc[gone, w] = 0.0
    return out


def load_return_rates() -> dict:
    """Rule #12's fitted rates by k, if the rule passed; otherwise {} (Out players count at full points)."""
    import json
    if not OUT_RATES.exists():
        return {}
    r = json.loads(OUT_RATES.read_text())
    return {int(k): v["rate"] for k, v in r["train"].items()} if r.get("passes") else {}


def check_fresh(path: str | Path, week: int) -> None:
    """Stop if a weekly league file is older than the week being planned (week + 1). Red team RT-39."""
    import re
    m = re.search(r"_wk(\d+)", Path(path).name)
    if m and int(m.group(1)) < week + 1:
        raise SystemExit(f"{Path(path).name} is from Week {int(m.group(1))}, but the board plans Week {week + 1}. "
                         "Pull a fresh file from ESPN first.")


def load_roster(path: str | Path) -> pd.DataFrame:
    import yaml

    data = yaml.safe_load(Path(path).read_text())
    rows = [p for p in data.get("players", []) if str(p.get("position", "")).upper() in SKILL]
    out = pd.DataFrame(rows)[["name", "position"] + (["status"] if any("status" in p for p in rows) else [])]
    return out


def load_available(path: str | Path | None) -> set[str] | None:
    if not path:
        return None
    df = pd.read_csv(path)
    if "injury_status" in df:
        # A player already ruled out or on IR is not insurance for the playoffs.
        df = df[~df["injury_status"].astype(str).str.upper().isin(["INJURY_RESERVE", "OUT"])]
    return set(name_key(df["name"]))


def score_current(
    panel: pd.DataFrame,
    games: pd.DataFrame,
    season: int,
    week: int,
    weeks,
    roster: pd.DataFrame,
    method: str = DEFAULT_METHOD,
    p_final: float = 0.75,
    final_weeks=None,
    available: set[str] | None = None,
    min_games: int = 2,
    wire_preds: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank wire candidates by weighted lineup gain over the playoff weeks."""
    weeks = list(weeks)
    final_weeks = set(final_weeks if final_weeks is not None else weeks[len(weeks) // 2:])
    weights = {w: (p_final if w in final_weeks else 1.0) for w in weeks}
    gbw = games_by_week(games, season, weeks)
    wg = pd.Series({t: sum(gbw.get((t, w), 0) for w in weeks) for t, _ in gbw})

    rates_all = player_rates(panel, season, week)
    wk = panel[(panel["season"] == season) & (panel["week"] == week)]
    pool_ids = wk[wk["on_wire"] & wk["position"].isin(SKILL)]["player_id"].unique()
    rates_all = add_projections(rates_all, pool_ids, wg)
    if method.startswith("model"):
        preds = load_model_preds()
        if preds is None:
            raise SystemExit(f"{MODEL_PREDS} not found -- run `python -m src.points_lab run hgb_all_vegas`")
        rates_all = attach_model(rates_all, preds, season, week)
    if method.startswith("wire"):
        wp = wire_preds if wire_preds is not None else (pd.read_csv(WIRE_PREDS) if Path(WIRE_PREDS).exists() else None)
        refit = "run `python scripts/e3_pooled.py --refit main` (after `make panel`)"
        if wp is None:
            raise SystemExit(f"{WIRE_PREDS} not found -- {refit}, or pass --method shrunk_ppg")
        if not ((wp["season"] == season) & (wp["week"] == week)).any():
            raise SystemExit(f"wire predictions have no rows for {season} week {week} -- {refit}")
        rates_all = attach_wire(rates_all, wp, season, week)
    per_game = method.replace("_x_games", "")

    rates_all["key"] = name_key(rates_all["name"]).to_numpy()
    by_name = rates_all.reset_index().drop_duplicates("key", keep="last").set_index("key")
    r = roster.copy()
    keys = name_key(r["name"]).to_numpy()
    r["matched"] = pd.Series(keys).isin(by_name.index).to_numpy()
    r["team"] = pd.Series(keys).map(by_name["team"]).to_numpy()
    # The wire model was fit and tested on wire players only (E3), so rostered players keep shrunk_ppg.
    roster_col = "shrunk_ppg" if per_game == "wire_ppg" else per_game
    r["ppg"] = pd.Series(keys).map(by_name[roster_col]).fillna(0.0).to_numpy()
    protected: set = set()
    if "status" in r:
        out_now = is_out(r["status"])
        protected = set(r.loc[out_now, "name"])
        wts = return_weights(r["status"].set_axis(r.index), load_return_rates(), week + 1, weeks)
        for w in weeks:
            r[f"avail_{w}"] = wts[w].to_numpy()
    r["team"] = r["team"].fillna("")
    lineup = r[["name", "position", "team", "ppg", "matched"] + [c for c in r.columns if c.startswith("avail_")]]

    rostered = set(keys)
    cand = rates_all.loc[rates_all.index.isin(pool_ids)].copy()
    if available is not None:
        cand = rates_all[rates_all["key"].isin(available)].copy()
    cand = cand[~cand["key"].isin(rostered) & (cand["games"] >= min_games) & cand["position"].isin(SKILL)]
    wire = per_game == "wire_ppg"
    # Lineup gain is compared with rostered players, so it stays on their scale (shrunk_ppg); the wire model
    # only orders free agents, which is what rule E3 tested (final review, Nov 28).
    cand["ppg"] = cand["shrunk_ppg"] if wire else cand[per_game]
    # Pre-filter: a candidate who would not start for the weakest lineup in the league
    # cannot add anything; keep the top 25 per position to bound the work.
    key_col = "wire_ppg" if wire else "ppg"
    cand = cand.sort_values(key_col, ascending=False, na_position="last").groupby("position").head(25)

    semis = [w for w in weeks if w not in final_weeks]
    finals = [w for w in weeks if w in final_weeks]
    rows = []
    base_roster = lineup[["name", "position", "team", "ppg"] + [c for c in lineup.columns if c.startswith("avail_")]]
    kw = dict(protected=protected, rb_cap=RB_CAP)
    for pid, c in cand.iterrows():
        g_all, drop = lineup_gain(base_roster, c, games, season, weeks, weights, **kw)
        g_semi, _ = lineup_gain(base_roster, c, games, season, semis, **kw) if semis else (0.0, None)
        g_fin, _ = lineup_gain(base_roster, c, games, season, finals, **kw) if finals else (0.0, None)
        rows.append(
            dict(player_display_name=c["name"], position=c["position"], team=c["team"],
                 games_played=int(c["games"]), proj_ppg=round(float(c["ppg"]), 2),
                 season_ppg=round(float(c["season_ppg"]), 2), recent4_ppg=round(float(c["recent4_ppg"]), 2),
                 last_week=round(float(c["last_week"]), 2),
                 games_semis=int(sum(gbw.get((c["team"], w), 0) for w in semis)),
                 games_final=int(sum(gbw.get((c["team"], w), 0) for w in finals)),
                 gain_semis=round(g_semi, 2), gain_final=round(g_fin, 2),
                 gain_weighted=round(g_all, 2), drop=drop if g_all > 0 else "",
                 wire_ppg=round(float(c["wire_ppg"]), 2) if wire and pd.notna(c.get("wire_ppg")) else float("nan"))
        )
    table = pd.DataFrame(rows)
    table.attrs["cand"] = cand
    table.attrs["protected"] = protected
    table.attrs["weights"] = weights
    if not table.empty:
        table = order_board(table) if wire else \
            table.sort_values(["gain_weighted", "proj_ppg"], ascending=False).reset_index(drop=True)
        table.insert(0, "rank", range(1, len(table) + 1))
    return table, lineup


def insurance_board(
    table: pd.DataFrame,
    lineup: pd.DataFrame,
    games: pd.DataFrame,
    season: int,
    weeks,
    weights: dict[int, float],
    cand: pd.DataFrame,
    protected: set | None = None,
) -> pd.DataFrame:
    """For each starter: lineup points lost if he misses the playoffs, and the best fix.

    In December the wire rarely beats a contender's starters, so the waiver slot's
    real job is insurance. This answers "if X goes down, who do I add and how much
    of the loss does that get back?" before anyone else in the league asks it.
    """
    gbw = games_by_week(games, season, weeks)
    base_roster = lineup[["name", "position", "team", "ppg"] + [c for c in lineup.columns if c.startswith("avail_")]].reset_index(drop=True)
    base = lineup_points_by_week(base_roster, gbw, weeks)
    rows = []
    for i, starter in base_roster.iterrows():
        hurt = base_roster.copy()
        hurt.loc[i, "ppg"] = 0.0
        pts = lineup_points_by_week(hurt, gbw, weeks)
        loss = sum(weights[w] * (base[w] - pts[w]) for w in weeks)
        if loss <= 0.01:
            continue
        best = (0.0, None, None)
        for _, c in cand.iterrows():
            g, drop = lineup_gain(hurt, c, games, season, weeks, weights,
                                  protected=(protected or set()) - {starter["name"]}, rb_cap=RB_CAP)
            if g > best[0] + 1e-9:
                best = (g, c["name"], drop)
        rows.append(dict(starter=starter["name"], position=starter["position"],
                         weighted_loss=round(loss, 2), best_add=best[1],
                         recovered=round(best[0], 2), recovered_share=round(best[0] / loss, 2) if loss else 0.0,
                         drop=best[2]))
    return pd.DataFrame(rows).sort_values("weighted_loss", ascending=False).reset_index(drop=True)


def add_play_probability(ins: pd.DataFrame, season: int, target_week: int) -> pd.DataFrame:
    """Each starter's chance to play next week (src/availability.py) and a risk-weighted loss.

    `risk_weighted_loss` = (1 - P(plays next week)) x weighted_loss. Next week's
    chance is a proxy for playoff availability -- the injury report for the
    playoff weeks doesn't exist yet -- so read it as "who to insure first".
    """
    from src.availability import play_probability
    from src.points_lab import build_frame
    if ins.empty:
        return ins
    d = build_frame()
    names = d[d["season"] == season][["player_id", "player_display_name"]].drop_duplicates("player_id")
    names["key"] = name_key(names["player_display_name"]).to_numpy()
    ins = ins.copy()
    ins["key"] = name_key(ins["starter"]).to_numpy()
    ins = ins.merge(names[["key", "player_id"]].drop_duplicates("key"), on="key", how="left")
    pp = play_probability(season, target_week, ins["player_id"].dropna(), d)
    ins = ins.merge(pp[["player_id", "p_play", "report_status", "team_plays"]], on="player_id", how="left")
    ins["p_play_next"] = ins.pop("p_play").round(2)
    return risk_weighted(ins.drop(columns=["key", "player_id"]))


def risk_weighted(ins: pd.DataFrame) -> pd.DataFrame:
    """risk_weighted_loss = (1 - p_play_next) x weighted_loss, sorted high to low. A starter whose team is on
    bye next week gets no risk value (a bye isn't an injury; red team RT-20) and sorts last."""
    ins = ins.copy()
    risk = (1 - ins["p_play_next"]) * ins["weighted_loss"]
    if "team_plays" in ins:
        risk = risk.where(ins["team_plays"].fillna(True).astype(bool))
    ins["risk_weighted_loss"] = risk.round(2)
    return ins.sort_values("risk_weighted_loss", ascending=False, na_position="last").reset_index(drop=True)


# --------------------------------------------------------------------------
# cli
# --------------------------------------------------------------------------

def _load():
    if not PANEL_PATH.exists():
        raise SystemExit(f"{PANEL_PATH} not found -- run `make panel` first")
    panel = pd.read_csv(PANEL_PATH, low_memory=False)
    games = pd.read_csv(GAMES_PATH, low_memory=False)
    return panel, games


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--backtest-seasons", type=int, nargs="+", default=list(BT_SEASONS))
    ap.add_argument("--baseline", default=BASELINE)
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int, help="last completed NFL week")
    ap.add_argument("--weeks", type=int, nargs="+", default=list(BT_WINDOW), help="fantasy playoff NFL weeks")
    ap.add_argument("--final-weeks", type=int, nargs="*", help="weeks of the championship round")
    ap.add_argument("--roster", default=str(ROOT / "data" / "roster.yaml"))
    ap.add_argument("--available", help="CSV with a `name` column of free agents")
    ap.add_argument("--method", default=DEFAULT_METHOD, choices=[m for m in METHODS if "_x_" not in m])
    ap.add_argument("--p-final", type=float, default=0.75, help="chance of reaching the final")
    ap.add_argument("--insurance", action="store_true", help="also write the injury-insurance board")
    args = ap.parse_args(argv)
    panel, games = _load()

    if args.backtest:
        bt = backtest(panel, games, args.backtest_seasons, load_model_preds())
        sm = summarize(bt, baseline=args.baseline)
        d = ROOT / "outputs" / "backtests" / "playoff_window"
        if tuple(args.backtest_seasons) != BT_SEASONS or args.baseline != BASELINE:
            d = d / f"seasons_{'_'.join(map(str, args.backtest_seasons))}_vs_{args.baseline}"
        d.mkdir(parents=True, exist_ok=True)
        bt.to_csv(d / "cells.csv", index=False)
        sm.to_csv(d / "summary.csv", index=False)
        with pd.option_context("display.width", 140, "display.float_format", "{:.3f}".format):
            print(sm.to_string(index=False))
        return 0

    if args.season is None or args.week is None:
        ap.error("--season and --week are required unless --backtest")
    roster = load_roster(args.roster)
    table, lineup = score_current(
        panel, games, args.season, args.week, args.weeks, roster,
        method=args.method, p_final=args.p_final, final_weeks=args.final_weeks,
        available=(check_fresh(args.available, args.week) or load_available(args.available)) if args.available else None,
    )
    d = OUT_DIR / str(args.season)
    d.mkdir(parents=True, exist_ok=True)
    table.to_csv(d / f"wk{args.week:02d}.csv", index=False)
    unmatched = lineup.loc[~lineup["matched"], "name"].tolist()
    if unmatched:
        print("roster names not found in the panel (scored as 0):", ", ".join(unmatched), file=sys.stderr)
    with pd.option_context("display.width", 160):
        print(table.head(20).to_string(index=False))
    if args.insurance:
        ins = insurance_board(table, lineup, games, args.season, args.weeks,
                              table.attrs["weights"], table.attrs["cand"], table.attrs.get("protected"))
        ins = add_play_probability(ins, args.season, args.week + 1)
        ins.to_csv(d / f"wk{args.week:02d}_insurance.csv", index=False)
        print("\ninsurance board")
        with pd.option_context("display.width", 160):
            print(ins.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
