"""K and D/ST streaming projections (plan and rules: docs/streamers.md).

    python -m src.streamers eval
    python -m src.streamers rank --season 2026 --week 14 [--available data/history/league/free_agents_k_dst_2026_wk12.csv]
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.points_lab import ROOT, implied_totals

LEAGUE = ROOT / "data" / "history" / "league"
GAMES = ROOT / "data" / "raw" / "games.csv"
OUT = ROOT / "outputs" / "experiments" / "streamers"
TEST_SEASONS = (2024, 2025, 2026)

NICK = {
    "Cardinals": "ARI", "Falcons": "ATL", "Ravens": "BAL", "Bills": "BUF", "Panthers": "CAR", "Bears": "CHI",
    "Bengals": "CIN", "Browns": "CLE", "Cowboys": "DAL", "Broncos": "DEN", "Lions": "DET", "Packers": "GB",
    "Texans": "HOU", "Colts": "IND", "Jaguars": "JAX", "Chiefs": "KC", "Raiders": "LV", "Chargers": "LAC",
    "Rams": "LA", "Dolphins": "MIA", "Vikings": "MIN", "Patriots": "NE", "Saints": "NO", "Giants": "NYG",
    "Jets": "NYJ", "Eagles": "PHI", "Steelers": "PIT", "49ers": "SF", "Seahawks": "SEA", "Buccaneers": "TB",
    "Titans": "TEN", "Commanders": "WAS",
}
ABBR_NICK = {v: k for k, v in NICK.items()}


# --------------------------------------------------------------------------
# helpers (unit-tested)
# --------------------------------------------------------------------------

def dst_team(name: str) -> str | None:
    return NICK.get(str(name).replace("D/ST", "").strip())


def opponents(games: pd.DataFrame) -> dict[tuple[int, int, str], str]:
    g = games[games["game_type"] == "REG"]
    o = {}
    for s, w, h, a in zip(g["season"], g["week"], g["home_team"], g["away_team"]):
        o[(int(s), int(w), h)] = a
        o[(int(s), int(w), a)] = h
    return o


def team_ppg_before(games: pd.DataFrame) -> dict[tuple[int, int, str], float]:
    """Points scored per game by each team in weeks before each of its games."""
    g = games[games["game_type"] == "REG"]
    rows = pd.concat([
        pd.DataFrame({"season": g["season"], "week": g["week"], "team": g["home_team"], "pts": g["home_score"]}),
        pd.DataFrame({"season": g["season"], "week": g["week"], "team": g["away_team"], "pts": g["away_score"]}),
    ]).sort_values(["season", "team", "week"])
    out = {}
    for (s, t), grp in rows.groupby(["season", "team"]):
        done = []
        for w, p in zip(grp["week"], grp["pts"]):
            if done:
                out[(int(s), int(w), t)] = float(np.mean(done))
            if not pd.isna(p):
                done.append(float(p))
    return out


def kicker_team(stats: pd.DataFrame):
    """f(name, season, week) -> the kicker's latest team before `week` (first team if none yet)."""
    from src.playoffs import name_key
    k = stats[stats["position"] == "K"][["player_display_name", "season", "week", "team"]].copy()
    k["key"] = name_key(k["player_display_name"]).to_numpy()
    k = k.sort_values("week")
    groups = {key: g for key, g in k.groupby(["key", "season"])}

    def f(name, season, week):
        g = groups.get((name_key([name]).iloc[0], int(season)))
        if g is None:
            return None
        before = g[g["week"] < week]
        return (before if len(before) else g).iloc[-1]["team"]
    return f


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------

def load_stats() -> pd.DataFrame:
    parts = []
    for p in sorted((ROOT / "data" / "raw").glob("stats_player_week_*.csv")):
        y = int(p.stem.split("_")[-1])
        if y >= 2023:
            s = pd.read_csv(p, low_memory=False)
            parts.append(s[s["position"] == "K"][["player_display_name", "position", "season", "week", "team"]])
    return pd.concat(parts, ignore_index=True)


def features_for(pos: str, team_col: pd.Series, season: pd.Series, week: pd.Series, games: pd.DataFrame) -> pd.DataFrame:
    """Matchup features: Vegas implied total and season scoring average, for the right team."""
    opp = opponents(games)
    ppg = team_ppg_before(games)
    imp = implied_totals(games).set_index(["season", "week", "team"])["implied"].to_dict()
    rows = []
    for t, s, w in zip(team_col, season, week):
        o = opp.get((int(s), int(w), t)) if isinstance(t, str) else None
        ref = o if pos == "DST" else t  # D/ST faces the opponent's offense; a kicker rides his own
        rows.append(dict(opp=o, f_vegas=imp.get((int(s), int(w), ref)) if o else np.nan,
                         f_scoring=ppg.get((int(s), int(w), ref), np.nan) if o else np.nan))
    return pd.DataFrame(rows, index=team_col.index)


def unit_weeks(games: pd.DataFrame) -> pd.DataFrame:
    from src.playoffs import name_key
    e = pd.read_csv(LEAGUE / "roster_points_espn_proj.csv")
    e = e[e["pos_id"].isin([5, 16]) & e["pts"].notna()].rename(columns={"scoring_period": "week"})
    e["pos"] = np.where(e["pos_id"] == 16, "DST", "K")
    kt = kicker_team(load_stats())
    e["team"] = [dst_team(n) if p == "DST" else kt(n, s, w) for n, p, s, w in zip(e["name"], e["pos"], e["season"], e["week"])]
    e["unit"] = np.where(e["pos"] == "DST", e["team"].astype(str), name_key(e["name"]).to_numpy())
    e = e.drop_duplicates(["season", "week", "pos", "unit"])
    parts = []
    for pos in ("DST", "K"):
        x = e[e["pos"] == pos].copy()
        x = x.join(features_for(pos, x["team"], x["season"], x["week"], games))
        parts.append(x)
    u = pd.concat(parts)
    u = u[u["opp"].notna()].sort_values(["season", "week"])  # drop byes and unmapped units
    # Baseline: unit's own season-to-date points per game in earlier rostered weeks.
    u["f_base"] = u.groupby(["pos", "unit", "season"])["pts"].transform(lambda s: s.shift().expanding().mean())
    return u.reset_index(drop=True)


# --------------------------------------------------------------------------
# evaluation
# --------------------------------------------------------------------------

def _fit(train: pd.DataFrame, col: str) -> tuple[float, float]:
    t = train.dropna(subset=[col])
    b, a = np.polyfit(t[col], t["pts"], 1)
    return float(a), float(b)


def predictions(u: pd.DataFrame) -> pd.DataFrame:
    u = u.copy()
    for c in ("p_base", "p_vegas", "p_scoring"):
        u[c] = np.nan
    for s in TEST_SEASONS:
        for pos in ("DST", "K"):
            tr = u[(u["season"] < s) & (u["pos"] == pos)]
            te = (u["season"] == s) & (u["pos"] == pos)
            mean = tr["pts"].mean()
            u.loc[te, "p_base"] = u.loc[te, "f_base"].fillna(mean)
            for f in ("vegas", "scoring"):
                a, b = _fit(tr, f"f_{f}")
                u.loc[te, f"p_{f}"] = a + b * u.loc[te, f"f_{f}"]
    return u


def two_week_pairs(d: pd.DataFrame) -> pd.DataFrame:
    """Pairs of D/ST units with rows in both weeks w and w + 1 of a season (RT-07 rule, docs/streamers.md).
    gap = difference of summed two-week projections; gain = the higher-projected unit's realized two-week
    points minus the lower one's."""
    d = d.drop_duplicates(["season", "week", "unit"])
    two = d.merge(d, on=["season", "unit"], suffixes=("", "_2"))
    two = two[two["week_2"] == two["week"] + 1]
    k = pd.DataFrame(dict(season=two["season"], week=two["week"], unit=two["unit"],
                          proj=two["p_vegas"] + two["p_vegas_2"], pts=two["pts"] + two["pts_2"]))
    pr = k.merge(k, on=["season", "week"])
    pr = pr[pr["unit_x"] < pr["unit_y"]]
    hi = pr["proj_x"] >= pr["proj_y"]
    return pd.DataFrame(dict(season=pr["season"], week=pr["week"], gap=(pr["proj_x"] - pr["proj_y"]).abs(),
                             gain=np.where(hi, pr["pts_x"] - pr["pts_y"], pr["pts_y"] - pr["pts_x"]))).reset_index(drop=True)


def _boot(diff: pd.Series, groups: pd.Series, n: int = 2000, seed: int = 0):
    by = diff.groupby(groups).agg(["sum", "size"])
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(by), (n, len(by)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def evaluate(u: pd.DataFrame) -> dict:
    p = predictions(u)
    p = p[p["season"].isin(TEST_SEASONS)]
    res = {}
    for pos in ("DST", "K"):
        x = p[(p["pos"] == pos)].dropna(subset=["p_base", "p_vegas", "p_scoring"])
        r = {"rows": int(len(x)), "rows_by_season": {int(k): int(v) for k, v in x.groupby("season").size().items()}}
        for m in ("base", "vegas", "scoring", "espn"):
            col = "proj" if m == "espn" else f"p_{m}"
            xx = x.dropna(subset=[col])
            err = (xx["pts"] - xx[col]).abs()
            rho = [g[col].corr(g["pts"], method="spearman") for _, g in xx.groupby(["season", "week"]) if len(g) >= 6 and g[col].nunique() > 1]
            r[m] = dict(mae=float(err.mean()), mae_by_season={int(k): float(v) for k, v in err.groupby(xx["season"]).mean().items()},
                        rank_corr=float(np.mean(rho)) if rho else float("nan"))
        for m in ("vegas", "scoring"):
            diff = (x["pts"] - x[f"p_{m}"]).abs() - (x["pts"] - x["p_base"]).abs()
            lo, hi = _boot(diff, x["unit"])
            bys = {int(k): float(v) for k, v in diff.groupby(x["season"]).mean().items()}
            r[f"{m}_vs_base"] = dict(diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, by_season=bys,
                                     passes=bool(sum(v < 0 for v in bys.values()) >= 2 and hi < 0))
        r["S1_with_lines"] = "vegas" if r["vegas_vs_base"]["passes"] else "base"
        r["S2_before_lines"] = "scoring" if r["scoring_vs_base"]["passes"] else "base (lines not out)"
        res[pos] = r
    return res


# --------------------------------------------------------------------------
# ranking a week
# --------------------------------------------------------------------------

def rank(season: int, week: int, available_path=None) -> pd.DataFrame:
    from src.playoffs import name_key
    games = pd.read_csv(GAMES, low_memory=False)
    u = unit_weeks(games)
    rules = json.loads((OUT / "eval.json").read_text()) if (OUT / "eval.json").exists() else evaluate(u)
    train = u[(u["season"] < season) | ((u["season"] == season) & (u["week"] < week))]
    g = games[(games["season"] == season) & (games["game_type"] == "REG") & (games["week"] == week)]
    teams = sorted(set(g["home_team"]) | set(g["away_team"]))
    stats = load_stats()
    ks = stats[(stats["season"] == season) & (stats["week"] < week)].sort_values("week").groupby("player_display_name").tail(1)
    cand = pd.concat([
        pd.DataFrame({"pos": "DST", "name": [f"{ABBR_NICK[t]} D/ST" for t in teams], "team": teams}),
        pd.DataFrame({"pos": "K", "name": ks["player_display_name"], "team": ks["team"]}),
    ], ignore_index=True)
    cand = cand[cand["team"].isin(teams)].reset_index(drop=True)
    gday = {**dict(zip(g["home_team"], g["gameday"])), **dict(zip(g["away_team"], g["gameday"]))}
    cand["gameday"] = cand["team"].map(gday)
    out = []
    for pos in ("DST", "K"):
        c = cand[cand["pos"] == pos].copy()
        c = c.join(features_for(pos, c["team"], pd.Series(season, index=c.index), pd.Series(week, index=c.index), games))
        tr = train[train["pos"] == pos]
        for f in ("vegas", "scoring"):
            a, b = _fit(tr, f"f_{f}")
            c[f"proj_{f}"] = a + b * c[f"f_{f}"]
        use_v = rules[pos]["S1_with_lines"] == "vegas"
        use_s = rules[pos]["S2_before_lines"] == "scoring"
        c["method"] = np.where(c["f_vegas"].notna() & use_v, "vegas", np.where(use_s, "scoring average", "none"))
        c["projection"] = np.where(c["method"] == "vegas", c["proj_vegas"],
                                   np.where(c["method"] == "scoring average", c["proj_scoring"], np.nan))
        out.append(c)
    t = pd.concat(out)
    if available_path:
        av = pd.read_csv(available_path)
        keys = set(name_key(av["name"]))
        t["available"] = name_key(t["name"]).isin(keys).to_numpy()
    t = t.rename(columns={"f_vegas": "implied_total_used", "f_scoring": "ppg_used"})
    for c in ("projection", "implied_total_used", "ppg_used"):
        t[c] = pd.to_numeric(t[c], errors="coerce")
    cols = ["pos", "name", "team", "opp", "gameday", "projection", "method", "implied_total_used", "ppg_used"] + (["available"] if available_path else [])
    return t.sort_values(["pos", "projection"], ascending=[True, False])[cols].round(2).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("eval")
    r = sub.add_parser("rank")
    r.add_argument("--season", type=int, required=True)
    r.add_argument("--week", type=int, required=True)
    r.add_argument("--available")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.cmd == "eval":
        games = pd.read_csv(GAMES, low_memory=False)
        u = unit_weeks(games)
        u.to_csv(OUT / "unit_weeks.csv", index=False)
        res = evaluate(u)
        (OUT / "eval.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res, indent=1))
    else:
        t = rank(a.season, a.week, a.available)
        dst = ROOT / "outputs" / "playoffs" / str(a.season)
        dst.mkdir(parents=True, exist_ok=True)
        t.to_csv(dst / f"streamers_wk{a.week:02d}.csv", index=False)
        with pd.option_context("display.width", 160, "display.max_rows", 80):
            print(t.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
