"""Edge-research S1/S2: every reachable projection source as an input (registered in docs/edge_research.md).

    python -I -c "import sys; sys.path.insert(0, '.'); from src.sources import main; main()"

Sources (all public or the league's own ESPN data):
  ours    hgb_all_vegas_rbv (lab walk-forward prediction)
  espn    ESPN weekly projection, league scoring (roster_points_espn_proj via e1_rows)
  rw      RotoWire weekly projection via Sleeper's public API (+0.5 per projected catch for TEs)
  ecr     FantasyPros weekly consensus rank, mapped to points by isotonic fit on earlier data (X3)
  ffo     nflverse ffopportunity expected fantasy points, season to date before the week (feature only)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.paths import DP, EXTERNAL, require  # noqa: F401

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiments" / "edge"
SLEEPER = EXTERNAL / "sleeper"   # untrusted downloads, read only
FFO = EXTERNAL / "ffo"
IDS = EXTERNAL / "ids" / "db_playerids.csv"
SOURCES = ["ours", "espn", "rw", "ecr", "ffo"]  # ffo: ffopportunity expected points, season to date


def league_from_sleeper(st: dict, pos: str) -> float:
    """League scoring from Sleeper's projected stats: half PPR (full for TE), 4-point pass TD, -2 per INT and lost fumble."""
    g = lambda k: float(st.get(k) or 0)
    return (0.04 * g("pass_yd") + 4 * g("pass_td") - 2 * g("pass_int") + 0.1 * g("rush_yd") + 6 * g("rush_td")
            + (1.0 if pos == "TE" else 0.5) * g("rec") + 0.1 * g("rec_yd") + 6 * g("rec_td")
            + 2 * (g("pass_2pt") + g("rush_2pt") + g("rec_2pt")) - 2 * g("fum_lost"))


def load_sleeper() -> pd.DataFrame:
    rows = []
    for f in sorted(SLEEPER.glob("proj_*.json")):
        for x in json.loads(f.read_text()):
            st, pl = x.get("stats") or {}, x.get("player") or {}
            if st.get("pts_half_ppr") is None:
                continue
            pos = pl.get("position")
            # Sleeper's own half-PPR total doesn't take -2 per interception (review finding); rescore from its stats
            rw = league_from_sleeper(st, pos)
            rows.append(dict(season=int(x["season"]), week=int(x["week"]), sleeper_id=str(x["player_id"]),
                             rw=float(rw), rw_updated=x.get("updated_at") or x.get("last_modified"), game_id=x.get("game_id")))
    return pd.DataFrame(rows).drop_duplicates(["season", "week", "sleeper_id"])


def load_ffo() -> pd.DataFrame:
    """Season-to-date mean expected half-PPR points through the previous week (TE +0.5 per expected catch)."""
    parts = []
    for f in sorted(FFO.glob("ep_weekly_*.csv")):
        d = pd.read_csv(f, usecols=lambda c: c in {"season", "week", "player_id", "position", "total_fantasy_points_exp",
                                                    "receptions_exp", "total_fantasy_points"}, low_memory=False)
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    # ffopportunity's total is full PPR; league is half PPR (full for TE)
    d["xfp_half"] = d["total_fantasy_points_exp"] - np.where(d["position"] == "TE", 0.0, 0.5 * d["receptions_exp"].fillna(0))
    d = d.sort_values(["player_id", "season", "week"])
    d["ffo_std"] = d.groupby(["player_id", "season"])["xfp_half"].transform(lambda s: s.expanding().mean())
    # value through week w is a feature for week w+1 (the player's next game)
    d["next_week"] = d.groupby(["player_id", "season"])["week"].shift(-1)
    return d.dropna(subset=["next_week"]).assign(week=lambda x: x["next_week"].astype(int))[["season", "week", "player_id", "ffo_std"]]


def ours_by_target_week(name: str = "hgb_all_vegas_rbv") -> pd.DataFrame:
    """The lab's walk-forward prediction for each player's next game, keyed by the week it predicts."""
    from src.points_lab import PREDS, build_frame
    f = build_frame()[["player_id", "season", "week", "y_week"]]
    p = pd.read_csv(PREDS / f"{name}.csv.gz").merge(f, on=["player_id", "season", "week"])
    return p.drop(columns=["week"]).rename(columns={"y_week": "week", "pred": "ours"}).dropna(subset=["week"]) \
        .astype({"week": int}).drop_duplicates(["player_id", "season", "week"])


def build() -> pd.DataFrame:
    r = pd.read_csv(ROOT / "outputs" / "experiments" / "round3" / "e1_rows.csv.gz")
    # e1_rows' pred is hgb_all_vegas; the registered "ours" is hgb_all_vegas_rbv (review finding)
    r = r.drop(columns=["pred"]).merge(ours_by_target_week(), on=["player_id", "season", "week"], how="left")
    r = r.rename(columns={"proj": "espn"})
    ids = pd.read_csv(require(IDS), usecols=["gsis_id", "sleeper_id"], dtype=str).dropna().drop_duplicates("gsis_id")
    r = r.merge(ids, left_on="player_id", right_on="gsis_id", how="left")
    r = r.merge(load_sleeper(), on=["season", "week", "sleeper_id"], how="left")
    x3 = pd.read_csv(OUT / "x3_rows.csv.gz")[["season", "week", "player_id", "ecr_pts"]].rename(columns={"ecr_pts": "ecr"})
    r = r.merge(x3.drop_duplicates(["season", "week", "player_id"]), on=["season", "week", "player_id"], how="left")
    r = r.merge(load_ffo(), on=["season", "week", "player_id"], how="left")
    r["ffo"] = r["ffo_std"]
    # lab features for the same target game
    from src.points_lab import build_frame
    from src.lab_ideas import POINTS_F, USAGE_F, VEGAS_F
    lab = build_frame()
    keep = ["player_id", "season", "y_week"] + POINTS_F + USAGE_F + VEGAS_F
    lab = lab[keep].rename(columns={"y_week": "week"}).drop_duplicates(["player_id", "season", "week"])
    r = r.merge(lab, on=["player_id", "season", "week"], how="left")
    return r


def _boot(diff, groups, n=2000, seed=0):
    by = diff.groupby(groups).agg(["sum", "size"])
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(by), (n, len(by)))
    b = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def _vs(r, a, b):
    diff = (r["pts"] - r[a]).abs() - (r["pts"] - r[b]).abs()
    lo, hi = _boot(diff, r["player_id"])
    bys = {int(k): round(float(v), 4) for k, v in diff.groupby(r["season"]).mean().items()}
    return dict(a=a, b=b, diff=round(float(diff.mean()), 4), ci_lo=round(lo, 4), ci_hi=round(hi, 4), by_season=bys,
                passes=bool(sum(v < 0 for v in bys.values()) >= 3 and hi < 0))


def stacked(r: pd.DataFrame, feats: list[str]) -> pd.Series:
    """Per-position walk-forward HGB on the sources and lab features. 2023 trains on earlier 2023 weeks."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    out = pd.Series(np.nan, index=r.index)
    first = r["season"].min()
    for pos in ("QB", "RB", "WR", "TE"):
        rp = r[r["pos"] == pos]
        cache = {}  # after the first season the training set is fixed for the whole season: fit once
        for (s, w), te in rp.groupby(["season", "week"]):
            tr = rp[(rp["season"] < s) | ((rp["season"] == s) & (rp["week"] < w))] if s == first else rp[rp["season"] < s]
            if len(tr) < 100:
                continue
            key = (s, w) if s == first else s
            if key not in cache:
                cache[key] = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, max_iter=200, learning_rate=0.05,
                                                           min_samples_leaf=20, random_state=0).fit(tr[feats], tr["pts"])
            out.loc[te.index] = cache[key].predict(te[feats])
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    r = build()
    res = {"rows_e1": int(len(r)), "coverage": {c: round(float(r[c].notna().mean()), 3) for c in SOURCES}}
    # caveat check: was RotoWire's stored projection last updated after the player's game started?
    g = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
    r = r[r["espn"].notna() & r["rw"].notna() & r["ours"].notna()].copy()
    res["rows_espn_and_rw"] = int(len(r))
    res["rows_by_season"] = {int(k): int(v) for k, v in r.groupby("season").size().items()}
    res["source_mae"] = {c: round(float((r["pts"] - r[c]).abs()[r[c].notna()].mean()), 4) for c in SOURCES}
    res["rw_updated_ms_present"] = round(float(r["rw_updated"].notna().mean()), 3)
    avail = [c for c in SOURCES]
    r["all_avg"] = r[avail].mean(axis=1, skipna=True)
    r["avg2"] = r[["ours", "espn"]].mean(axis=1)
    best = min(SOURCES, key=lambda c: res["source_mae"][c])
    res["best_single"] = best
    res["S1_vs_best_single"] = _vs(r.dropna(subset=[best]), "all_avg", best)
    res["S1_vs_avg2"] = _vs(r, "all_avg", "avg2")
    from src.lab_ideas import POINTS_F, USAGE_F, VEGAS_F
    r["s2"] = stacked(r, SOURCES + POINTS_F + USAGE_F + VEGAS_F)
    rs = r.dropna(subset=["s2"])
    res["S2_rows"] = int(len(rs))
    res["S2_vs_S1"] = _vs(rs, "s2", "all_avg")
    res["mae"] = {c: round(float((r["pts"] - r[c]).abs().mean()), 4) for c in ["all_avg", "avg2"]}
    res["mae"]["s2"] = round(float((rs["pts"] - rs["s2"]).abs().mean()), 4)
    s1 = res["S1_vs_best_single"]["passes"] and res["S1_vs_avg2"]["passes"]
    # registered: S2 is adopted if it passes, whether or not S1 did (review finding)
    res["decision"] = ("S2 becomes the live projection" if res["S2_vs_S1"]["passes"] else
                       "show the all-source average" if s1 else
                       "no change: ESPN orders lineups, ESPN-plus-ours average stays the point estimate")
    r[["season", "week", "player_id", "pos", "pts"] + SOURCES + ["all_avg", "avg2", "s2"]].to_csv(OUT / "s_rows.csv.gz", index=False)
    (OUT / "s1_s2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
