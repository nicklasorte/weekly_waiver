"""Edge-research experiments X1-X4 (registered in docs/edge_research.md before this code ran).

    python -m src.xfp build        # X1/X2 play-level features -> data/processed/xfp_features.csv
    python -m src.xfp x3           # third source (FantasyPros consensus ranks)
    python -m src.xfp x4           # blocking value in playoff matchups
    python -m src.xfp t1           # do touchdowns follow opportunity?
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from src.paths import DP, EXTERNAL, require  # noqa: F401

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
FEATURES = ROOT / "data" / "processed" / "xfp_features.csv"
GL = ROOT / "data" / "processed" / "gl_features.csv"
OUT = ROOT / "outputs" / "experiments" / "edge"
LEAGUE = ROOT / "data" / "history" / "league"
FPECR = DP / "fpecr.parquet"  # dynastyprocess/data files/db_fpecr.parquet (untrusted download)

PBP_COLS = ["season", "week", "season_type", "play_type", "posteam", "yardline_100", "down", "ydstogo",
            "air_yards", "pass_attempt", "rush_attempt", "complete_pass", "receiving_yards", "rushing_yards",
            "passing_yards", "pass_touchdown", "rush_touchdown", "interception", "receiver_player_id",
            "rusher_player_id", "passer_player_id", "qb_scramble", "two_point_attempt", "pass_location", "sack"]


# --------------------------------------------------------------------------
# helpers (unit-tested)
# --------------------------------------------------------------------------

def aggregate_xfp(plays: pd.DataFrame, pos: dict) -> pd.DataFrame:
    """Sum expected points and TDs over expected per player-game, league scoring."""
    p = plays.copy()
    for c in ("p_catch", "p_int"):
        if c not in p:
            p[c] = 0.0
    rec_pt = p["player_id"].map(lambda i: 1.0 if pos.get(i) == "TE" else 0.5)
    x = np.select(
        [p["kind"] == "rec", p["kind"] == "rush", p["kind"] == "pass"],
        [rec_pt * p["p_catch"] + 0.1 * p["e_yds"] + 6 * p["p_td"],
         0.1 * p["e_yds"] + 6 * p["p_td"],
         0.04 * p["e_yds"] + 4 * p["p_td"] - 2 * p["p_int"]], 0.0)
    p["xfp"] = x
    # passing TDs aren't the receiver's or rusher's "touchdown luck"; keep tdoe to skill touches
    p["tdoe"] = np.where(p["kind"] == "pass", 0.0, p["td"] - p["p_td"])
    return p.groupby(["season", "week", "player_id"], as_index=False)[["xfp", "tdoe"]].sum()


def hvt_shares(plays: pd.DataFrame) -> pd.DataFrame:
    """Each player's share of his team's high-value touches (targets + carries inside the 10)."""
    # Gretch's definition: every target, plus carries inside the opponent's 10.
    if "kind" in plays:
        hv = (plays["kind"] == "rec") | (plays["yardline_100"] <= 10)
    else:  # no play type given: treat every row as a carry
        hv = plays["yardline_100"] <= 10
    p = plays.assign(hvt=hv.astype(int))
    pl = p.groupby(["season", "week", "posteam", "player_id"], as_index=False)["hvt"].sum()
    tm = pl.groupby(["season", "week", "posteam"])["hvt"].transform("sum")
    pl["hvt_share"] = np.where(tm > 0, pl["hvt"] / tm.where(tm > 0, 1), 0.0)
    return pl


def gl_shares(carries: pd.DataFrame) -> pd.DataFrame:
    """Each player's share of his team's carries inside the opponent's 5 (G1)."""
    c = carries[carries["yardline_100"] <= 5]
    pl = c.groupby(["season", "week", "posteam", "player_id"], as_index=False).size().rename(columns={"size": "gl"})
    pl["gl_share"] = pl["gl"] / pl.groupby(["season", "week", "posteam"])["gl"].transform("sum")
    return pl


def rebuild_hvt() -> pd.DataFrame:
    """Recompute only the high-value-touch columns of the features file (no play models needed)."""
    p = load_pbp()
    tgt = p[(p["pass_attempt"] == 1) & p["receiver_player_id"].notna() & (p["sack"].fillna(0) == 0)]
    car = p[(p["rush_attempt"] == 1) & p["rusher_player_id"].notna()]
    plays = pd.concat([tgt.assign(kind="rec", player_id=tgt["receiver_player_id"]),
                       car.assign(kind="rush", player_id=car["rusher_player_id"])], ignore_index=True)
    h = hvt_shares(plays[["season", "week", "posteam", "player_id", "kind", "yardline_100"]])
    f = pd.read_csv(FEATURES).drop(columns=["hvt", "hvt_share"])
    f = f.merge(h[["season", "week", "player_id", "hvt", "hvt_share"]], on=["season", "week", "player_id"], how="outer")
    f.to_csv(FEATURES, index=False)
    return f


def build_gl() -> pd.DataFrame:
    p = load_pbp()
    car = p[(p["rush_attempt"] == 1) & p["rusher_player_id"].notna()]
    g = gl_shares(car.assign(player_id=car["rusher_player_id"]))
    g[["season", "week", "player_id", "gl", "gl_share"]].to_csv(GL, index=False)
    return g


def add_gl_features(d: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    d = d.merge(g[["season", "week", "player_id", "gl_share"]], on=["season", "week", "player_id"], how="left")
    d = d.sort_values(["player_id", "season", "week"])
    s = d["gl_share"].fillna(0).groupby([d["player_id"], d["season"]])
    d["us_gl_share"] = s.transform(lambda x: x.expanding().mean())
    d["u3_gl_share"] = s.transform(lambda x: x.rolling(3, min_periods=1).mean())
    return d.drop(columns=["gl_share"])


def scrape_to_week(ts: pd.Timestamp, games: pd.DataFrame) -> tuple[int, int] | None:
    g = games[games["game_type"] == "REG"].copy()
    g["gameday"] = pd.to_datetime(g["gameday"])
    last = g.groupby(["season", "week"])["gameday"].max().reset_index()
    nxt = last[last["gameday"] > ts].sort_values("gameday")
    if nxt.empty:
        return None
    r = nxt.iloc[0]
    return int(r["season"]), int(r["week"])


def marginal_value(week: pd.DataFrame, pid) -> float:
    """A started player's points minus the best benched player at his position that week."""
    me = week[week["espn_player_id"] == pid].iloc[0]
    bench = week[(week["lineup_slot_id"] == 20) & (week["pos"] == me["pos"])]
    return float(me["pts"] - (bench["pts"].max() if len(bench) else 0.0))


def flips(margin: float, winner_marginal: float) -> bool:
    return winner_marginal > margin


# --------------------------------------------------------------------------
# X1 / X2: play models and features
# --------------------------------------------------------------------------

def load_pbp() -> pd.DataFrame:
    parts = []
    for f in sorted(RAW.glob("play_by_play_*.csv.gz")):
        d = pd.read_csv(f, usecols=lambda c: c in PBP_COLS, low_memory=False)
        parts.append(d[d["season_type"] == "REG"])
    p = pd.concat(parts, ignore_index=True)
    p = p[p["two_point_attempt"].fillna(0) != 1]
    p["loc"] = p["pass_location"].map({"left": 0, "middle": 1, "right": 2})
    return p


def _hgb(kind):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    kw = dict(max_depth=4, max_iter=200, learning_rate=0.1, min_samples_leaf=100, random_state=0)
    return HistGradientBoostingClassifier(**kw) if kind == "c" else HistGradientBoostingRegressor(**kw)


def build_features() -> pd.DataFrame:
    p = load_pbp()
    tgt = p[(p["pass_attempt"] == 1) & p["receiver_player_id"].notna() & (p["sack"].fillna(0) == 0)].copy()
    car = p[(p["rush_attempt"] == 1) & p["rusher_player_id"].notna()].copy()
    pas = p[(p["pass_attempt"] == 1) & p["passer_player_id"].notna() & (p["sack"].fillna(0) == 0)].copy()
    TF = ["air_yards", "yardline_100", "down", "ydstogo", "loc"]
    CF = ["yardline_100", "down", "ydstogo", "qb_scramble"]
    specs = [
        (tgt, TF, [("p_catch", "complete_pass", "c"), ("e_yds", "receiving_yards", "r"), ("p_td", "pass_touchdown", "c")]),
        (car, CF, [("e_yds", "rushing_yards", "r"), ("p_td", "rush_touchdown", "c")]),
        (pas, TF, [("e_yds", "passing_yards", "r"), ("p_td", "pass_touchdown", "c"), ("p_int", "interception", "c")]),
    ]
    seasons = sorted(p["season"].unique())
    for df, feats, outs in specs:
        for name, _, _ in outs:
            df[name] = np.nan
        for s in seasons[1:]:  # season s is scored by models fit on seasons < s
            tr, te = df["season"] < s, df["season"] == s
            for name, ycol, kind in outs:
                y = df.loc[tr, ycol].fillna(0)
                m = _hgb(kind).fit(df.loc[tr, feats], y.astype(int) if kind == "c" else y)
                df.loc[te, name] = m.predict_proba(df.loc[te, feats])[:, 1] if kind == "c" else m.predict(df.loc[te, feats])
    tgt = tgt.assign(kind="rec", player_id=tgt["receiver_player_id"], td=tgt["pass_touchdown"].fillna(0))
    car = car.assign(kind="rush", player_id=car["rusher_player_id"], td=car["rush_touchdown"].fillna(0))
    pas = pas.assign(kind="pass", player_id=pas["passer_player_id"], td=0.0)
    allp = pd.concat([tgt, car, pas], ignore_index=True).dropna(subset=["e_yds"])
    panel = pd.concat([pd.read_csv(f, usecols=["player_id", "position"]) for f in
                       [ROOT / "data" / "history" / "nfl" / "player_week_panel_2013_2022.csv", ROOT / "data" / "processed" / "panel.csv"]])
    pos = panel.drop_duplicates("player_id").set_index("player_id")["position"].to_dict()
    x = aggregate_xfp(allp, pos)
    h = hvt_shares(pd.concat([tgt, car], ignore_index=True)[["season", "week", "posteam", "player_id", "kind", "yardline_100"]])
    out = x.merge(h[["season", "week", "player_id", "hvt", "hvt_share"]], on=["season", "week", "player_id"], how="outer")
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(FEATURES, index=False)
    return out


def add_xfp_features(d: pd.DataFrame, f: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date and last-3 expected points, TD luck, and high-value-touch share on lab rows."""
    d = d.merge(f, on=["season", "week", "player_id"], how="left").sort_values(["player_id", "season", "week"])
    g = d.groupby(["player_id", "season"], sort=False)
    d["us_xfp"] = g["xfp"].transform(lambda s: s.expanding().mean())
    d["u3_xfp"] = g["xfp"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    d["us_tdoe"] = g["tdoe"].transform(lambda s: s.expanding().mean())
    d["us_hvt_share"] = g["hvt_share"].transform(lambda s: s.fillna(0).expanding().mean())
    d["u3_hvt_share"] = g["hvt_share"].transform(lambda s: s.fillna(0).rolling(3, min_periods=1).mean())
    return d.drop(columns=["xfp", "tdoe", "hvt", "hvt_share"])


# --------------------------------------------------------------------------
# X3: third source
# --------------------------------------------------------------------------

def x3() -> dict:
    from sklearn.isotonic import IsotonicRegression
    from src.playoffs import name_key
    from src.round3 import _boot_players
    games = pd.read_csv(RAW / "games.csv", low_memory=False)
    e = pd.read_parquet(require(FPECR), columns=["fp_page", "ecr_type", "scrape_date", "player", "pos", "ecr"])
    e = e[(e["ecr_type"] == "wp") & e["pos"].isin(["QB", "RB", "WR", "TE"])].copy()
    e["scrape_date"] = pd.to_datetime(e["scrape_date"])
    sw = {d: scrape_to_week(d, games) for d in e["scrape_date"].unique()}
    e["sw"] = e["scrape_date"].map(sw)
    e = e.dropna(subset=["sw"])
    e["season"] = e["sw"].map(lambda t: t[0]); e["week"] = e["sw"].map(lambda t: t[1])
    e["key"] = name_key(e["player"]).to_numpy()
    e = e.sort_values("scrape_date").drop_duplicates(["season", "week", "key", "pos"], keep="last")
    from src.sources import ours_by_target_week
    r = pd.read_csv(ROOT / "outputs" / "experiments" / "round3" / "e1_rows.csv.gz")
    # registered "ours" is hgb_all_vegas_rbv, not e1_rows' hgb_all_vegas (review finding)
    r = r.drop(columns=["pred"]).merge(ours_by_target_week().rename(columns={"ours": "pred"}),
                                       on=["player_id", "season", "week"], how="left").dropna(subset=["pred"])
    r = r.merge(e[["season", "week", "key", "pos", "ecr"]], on=["season", "week", "key", "pos"], how="inner")
    r["lr"] = np.log(r["ecr"])
    r["ecr_pts"] = np.nan
    for s in sorted(r["season"].unique()):
        for pos in ("QB", "RB", "WR", "TE"):
            te = (r["season"] == s) & (r["pos"] == pos)
            if s == r["season"].min():  # first season: earlier weeks of the same season
                for w in sorted(r.loc[te, "week"].unique()):
                    tr = te & (r["week"] < w)
                    if tr.sum() < 20:
                        continue
                    iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(r.loc[tr, "lr"], r.loc[tr, "pts"])
                    tw = te & (r["week"] == w)
                    r.loc[tw, "ecr_pts"] = iso.predict(r.loc[tw, "lr"])
            else:
                tr = (r["season"] < s) & (r["pos"] == pos)
                iso = IsotonicRegression(increasing=False, out_of_bounds="clip").fit(r.loc[tr, "lr"], r.loc[tr, "pts"])
                r.loc[te, "ecr_pts"] = iso.predict(r.loc[te, "lr"])
    r = r.dropna(subset=["ecr_pts"])
    r[["season", "week", "player_id", "espn_player_id", "ecr", "ecr_pts"]].to_csv(OUT / "x3_rows.csv.gz", index=False)
    r["avg2"] = (r["pred"] + r["proj"]) / 2
    r["avg3"] = (r["pred"] + r["proj"] + r["ecr_pts"]) / 3
    res = {"rows": int(len(r)), "rows_by_season": {int(k): int(v) for k, v in r.groupby("season").size().items()}}
    for c in ("pred", "proj", "ecr_pts", "avg2", "avg3"):
        err = (r["pts"] - r[c]).abs()
        res[c] = dict(mae=float(err.mean()), by_season={int(k): float(v) for k, v in err.groupby(r["season"]).mean().items()})
    diff = (r["pts"] - r["avg3"]).abs() - (r["pts"] - r["avg2"]).abs()
    lo, hi = _boot_players(diff, r["player_id"])
    bys = {int(k): float(v) for k, v in diff.groupby(r["season"]).mean().items()}
    res["avg3_vs_avg2"] = dict(diff=float(diff.mean()), ci_lo=lo, ci_hi=hi, by_season=bys,
                               passes=bool(sum(v < 0 for v in bys.values()) >= 3 and hi < 0))
    return res


# --------------------------------------------------------------------------
# X4: blocking
# --------------------------------------------------------------------------

def x4() -> dict:
    POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
    rp = pd.concat([pd.read_csv(LEAGUE / "roster_points_espn_proj.csv").rename(columns={})[
                        ["season", "scoring_period", "team_id", "espn_player_id", "pos_id", "lineup_slot_id", "pts"]],
                    pd.read_csv(LEAGUE / "roster_points_wk18_2023_2025.csv")])
    rp["pos"] = rp["pos_id"].map(POS)
    rp["pts"] = rp["pts"].fillna(0.0)
    tx = pd.read_csv(LEAGUE / "transactions.csv")
    adds = tx[(tx["status"] == "EXECUTED") & (tx["item_type"] == "ADD") & tx["tx_type"].isin(["FREEAGENT", "WAIVER"])]
    m = pd.read_csv(LEAGUE / "matchups.csv")
    m = m[(m["playoff_tier"] == "WINNERS_BRACKET") & (m["season"] < 2026)]
    rows = []
    for r in m.itertuples():
        weeks = (15, 16) if r.matchup_period == 15 else (17, 18)
        home_won = r.winner == "HOME"
        w_team, l_team = (r.home_team_id, r.away_team_id) if home_won else (r.away_team_id, r.home_team_id)
        margin = abs(r.home_points - r.away_points)
        win_adds = adds[(adds["season"] == r.season) & (adds["team_id"] == w_team) &
                        adds["scoring_period"].between(weeks[0] - 1, weeks[1])]
        detail, total = [], 0.0
        for pid in win_adds["espn_player_id"].unique():
            for wk in weeks:
                wkdf = rp[(rp["season"] == r.season) & (rp["scoring_period"] == wk) & (rp["team_id"] == w_team)]
                me = wkdf[wkdf["espn_player_id"] == pid]
                if len(me) and not me["lineup_slot_id"].isin([20, 21]).iloc[0]:
                    v = marginal_value(wkdf, pid)
                    total += v
                    detail.append(dict(player=int(pid), week=wk, pos=me["pos"].iloc[0], pts=float(me["pts"].iloc[0]), marginal=v))
        rows.append(dict(season=int(r.season), period=int(r.matchup_period), winner=int(w_team), loser=int(l_team),
                         margin=float(margin), winner_marginal_from_adds=round(total, 2),
                         flips=flips(margin, total), adds=detail))
    n_flip = sum(x["flips"] for x in rows)
    # Breakdowns and a sensitivity check added after the review (not part of the registered rule):
    # a blocked team would start a replacement K or D/ST, not a zero, so score K/DST adds against
    # the 25th percentile of K/DST points started across the league that week.
    started = rp[~rp["lineup_slot_id"].isin([20, 21])]
    q25 = started[started["pos"].isin(["K", "DST"])].groupby(["season", "scoring_period", "pos"])["pts"].quantile(0.25)
    for x in rows:
        kd = [a for a in x["adds"] if a["pos"] in ("K", "DST")]
        sk = [a for a in x["adds"] if a["pos"] not in ("K", "DST")]
        x["kdst_marginal"] = round(sum(a["marginal"] for a in kd), 2)
        x["skill_marginal"] = round(sum(a["marginal"] for a in sk), 2)
        x["kdst_vs_replacement"] = round(sum(a["pts"] - float(q25.get((x["season"], a["week"], a["pos"]), 0.0)) for a in kd), 2)
        x["flips_kdst_only"] = flips(x["margin"], x["kdst_marginal"])
        x["flips_skill_only"] = flips(x["margin"], x["skill_marginal"])
        x["flips_with_replacement"] = flips(x["margin"], x["skill_marginal"] + x["kdst_vs_replacement"])
    return dict(matchups=len(rows), flips=n_flip,
                flips_kdst_only=sum(x["flips_kdst_only"] for x in rows),
                flips_skill_only=sum(x["flips_skill_only"] for x in rows),
                flips_with_replacement_kdst=sum(x["flips_with_replacement"] for x in rows),
                decision="keep blocking on the checklist" if n_flip >= 1 else "drop checklist item 4",
                rows=rows)


def g1a() -> dict:
    """T1 RB regression, with and without season-to-date goal-line carry share."""
    from sklearn.linear_model import LinearRegression
    p = load_pbp()
    rec = p[(p["pass_attempt"] == 1) & p["receiver_player_id"].notna() & (p["sack"].fillna(0) == 0)]
    car = p[(p["rush_attempt"] == 1) & p["rusher_player_id"].notna()]
    td = pd.concat([rec.assign(player_id=rec["receiver_player_id"], td=rec["pass_touchdown"].fillna(0)),
                    car.assign(player_id=car["rusher_player_id"], td=car["rush_touchdown"].fillna(0))])
    td = td.groupby(["season", "week", "player_id"], as_index=False)["td"].sum()
    f = pd.read_csv(FEATURES)[["season", "week", "player_id", "tdoe"]].dropna()
    g = td.merge(f, on=["season", "week", "player_id"])
    g["xtd"] = g["td"] - g["tdoe"]
    pos = pd.concat([pd.read_csv(x, usecols=["player_id", "position"]) for x in
                     [ROOT / "data" / "history" / "nfl" / "player_week_panel_2013_2022.csv", ROOT / "data" / "processed" / "panel.csv"]]) \
        .drop_duplicates("player_id").set_index("player_id")["position"]
    g = g[g["player_id"].map(pos) == "RB"]
    gl = pd.read_csv(GL)[["season", "week", "player_id", "gl_share"]]
    g = g.merge(gl, on=["season", "week", "player_id"], how="left").fillna({"gl_share": 0}).sort_values(["player_id", "season", "week"])
    gg = g.groupby(["player_id", "season"])
    g["n"] = gg.cumcount() + 1
    for a, b in [("td", "act_rate"), ("xtd", "exp_rate"), ("gl_share", "gl_rate")]:
        g[b] = gg[a].transform(lambda x: x.expanding().mean())
    g["next_td"] = gg["td"].shift(-1)
    r = g[(g["n"] >= 3) & g["next_td"].notna() & g["season"].between(2014, 2022)]
    m0 = LinearRegression().fit(r[["act_rate", "exp_rate"]], r["next_td"])
    m1 = LinearRegression().fit(r[["act_rate", "exp_rate", "gl_rate"]], r["next_td"])
    w0, w1 = float(m0.coef_[0]), float(m1.coef_[0])
    return dict(rows=int(len(r)), w_actual_without_gl=round(w0, 3), w_actual_with_gl=round(w1, 3),
                w_expected_with_gl=round(float(m1.coef_[1]), 3), w_gl=round(float(m1.coef_[2]), 3),
                drop_fraction=round(1 - w1 / w0, 3), explains=bool(w1 < w0 / 2))


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = argv[0] if argv else "build"
    if cmd == "build":
        f = build_features()
        print(f.shape, f.groupby("season").size().to_dict())
    elif cmd == "hvt":
        print(rebuild_hvt().shape)
        return 0
    elif cmd == "gl":
        print(build_gl().shape)
        return 0
    elif cmd in ("x3", "x4", "t1", "g1a"):
        res = {"x3": x3, "x4": x4, "t1": t1, "g1a": g1a}[cmd]()
        (OUT / f"{cmd}.json").write_text(json.dumps(res, indent=1, default=float))
        print(json.dumps(res, indent=1, default=float)[:4000])
    return 0


# --------------------------------------------------------------------------
# T1: do touchdowns follow opportunity?
# --------------------------------------------------------------------------

def t1() -> dict:
    from scipy.stats import spearmanr
    p = load_pbp()
    rec = p[(p["pass_attempt"] == 1) & p["receiver_player_id"].notna() & (p["sack"].fillna(0) == 0)]
    car = p[(p["rush_attempt"] == 1) & p["rusher_player_id"].notna()]
    td = pd.concat([rec.assign(player_id=rec["receiver_player_id"], td=rec["pass_touchdown"].fillna(0)),
                    car.assign(player_id=car["rusher_player_id"], td=car["rush_touchdown"].fillna(0))])
    td = td.groupby(["season", "week", "player_id"], as_index=False)["td"].sum()
    f = pd.read_csv(FEATURES)[["season", "week", "player_id", "tdoe"]].dropna()
    g = td.merge(f, on=["season", "week", "player_id"], how="inner")
    g["xtd"] = g["td"] - g["tdoe"]
    pos = pd.concat([pd.read_csv(x, usecols=["player_id", "position"]) for x in
                     [ROOT / "data" / "history" / "nfl" / "player_week_panel_2013_2022.csv", ROOT / "data" / "processed" / "panel.csv"]]) \
        .drop_duplicates("player_id").set_index("player_id")["position"]
    g["pos"] = g["player_id"].map(pos)
    g = g[g["pos"].isin(["RB", "WR", "TE"])].sort_values(["player_id", "season", "week"])
    gg = g.groupby(["player_id", "season"])
    g["n"] = gg.cumcount() + 1
    g["act_rate"] = gg["td"].transform(lambda s: s.expanding().mean())
    g["exp_rate"] = gg["xtd"].transform(lambda s: s.expanding().mean())
    g["next_td"] = gg["td"].shift(-1)
    rows = g[(g["n"] >= 3) & g["next_td"].notna()].copy()
    rho = lambda d, c: float(spearmanr(d[c], d["next_td"]).correlation)
    by_season = {}
    for s, d in rows.groupby("season"):
        by_season[int(s)] = dict(n=int(len(d)), actual=round(rho(d, "act_rate"), 4), expected=round(rho(d, "exp_rate"), 4),
                                 by_pos={k: dict(actual=round(rho(x, "act_rate"), 4), expected=round(rho(x, "exp_rate"), 4))
                                         for k, x in d.groupby("pos")})
    test = [s for s in by_season if s >= 2023]
    rep = [s for s in by_season if 2014 <= s <= 2022]
    win = lambda ss: sum(by_season[s]["expected"] > by_season[s]["actual"] for s in ss)
    # blend weights: regression of next-game TDs on both rates, per position, fit on 2014-2022
    from sklearn.linear_model import LinearRegression
    blend = {}
    for k, d in rows[rows["season"].between(2014, 2022)].groupby("pos"):
        m = LinearRegression().fit(d[["act_rate", "exp_rate"]], d["next_td"])
        blend[k] = dict(w_actual=round(float(m.coef_[0]), 3), w_expected=round(float(m.coef_[1]), 3))
    return dict(rows=int(len(rows)), by_season=by_season,
                expected_wins_test=f"{win(test)} of {len(test)}", expected_wins_replication=f"{win(rep)} of {len(rep)}",
                holds=bool(win(test) >= 3 and win(rep) >= 7), blend_2014_2022=blend,
                note="Rule applied to RB, WR, and TE rows pooled per season; per-position values reported alongside.")


if __name__ == "__main__":
    sys.exit(main())
