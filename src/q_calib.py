"""Improvement #1 (rule registered in docs/improvements.md): calibrate Questionable players' chance to play,
with each team's past Questionable play rate.

    LAB_PANEL=... LAB_TAG=... python -m src.q_calib rows      # once per lab frame (main and replication)
    python -m src.q_calib eval

Rule: Brier score on Questionable rows, 2023-2026 walk-forward, better than the current model in 3 of 4 seasons,
and calibration within 0.05 in every 0.1 bin with 30 or more rows.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "experiments" / "improve"
TEST = (2023, 2024, 2025, 2026)


def shrunk_team_rate(played: pd.Series, prior: float, k: float = 20.0) -> float:
    return float((played.sum() + prior * k) / (len(played) + k))


def calibration_bins(p: pd.Series, y: pd.Series, min_n: int = 30) -> pd.DataFrame:
    b = (np.floor(p.clip(0, 0.999) * 10) / 10).round(1)
    g = pd.DataFrame({"bin": b, "p": p, "y": y}).groupby("bin").agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean")).reset_index()
    g["gap"] = (g["p"] - g["y"]).abs()
    return g[g["n"] >= min_n]


def rows() -> Path:
    """Chance-to-play rows with walk-forward classifier predictions, for the lab frame set by LAB_* env vars."""
    from src.points_lab import GAMES, TAG, build_frame
    from src.round3 import AV_F, POSITIONS, availability_rows, load_injuries
    from sklearn.ensemble import HistGradientBoostingClassifier
    d = build_frame()
    a = availability_rows(d, pd.read_csv(GAMES, low_memory=False), load_injuries())
    a["p_model"] = np.nan
    for s in sorted(a["season"].unique())[1:]:
        for pos in POSITIONS:
            tr, te = (a["season"] < s) & (a["position"] == pos), (a["season"] == s) & (a["position"] == pos)
            if te.any() and tr.sum() > 100:
                clf = HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=40, random_state=0)
                a.loc[te, "p_model"] = clf.fit(a.loc[tr, AV_F], a.loc[tr, "played"]).predict_proba(a.loc[te, AV_F])[:, 1]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"avail_rows_{TAG or 'main'}.csv.gz"
    a.to_csv(f, index=False)
    return f


def calibrated(a: pd.DataFrame, season: int) -> pd.Series:
    """Logistic recalibration of Questionable rows: classifier logit, shrunk team Q rate, final practice status."""
    from sklearn.linear_model import LogisticRegression
    q = a[a["report_status"] == "Questionable"].copy()
    tr, te = q[q["season"] < season], q[q["season"] == season]
    prior = float(tr["played"].mean())
    rate = {t: shrunk_team_rate(g["played"], prior) for t, g in tr.groupby("team")}
    lg = lambda p: np.log(np.clip(p, 1e-3, 1 - 1e-3) / (1 - np.clip(p, 1e-3, 1 - 1e-3)))
    X = lambda x: np.column_stack([lg(x["p_model"]), lg(x["team"].map(rate).fillna(prior)),
                                   x["pr_Did"], x["pr_Limited"], x["pr_Full"]])
    tr = tr.dropna(subset=["p_model"])
    m = LogisticRegression(C=1.0, max_iter=1000).fit(X(tr), tr["played"])
    return pd.Series(m.predict_proba(X(te))[:, 1], index=te.index)


def _lg(p):
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def fit_live(rows: pd.DataFrame) -> dict:
    """Fit the Questionable recalibration on every Questionable row available (for live use)."""
    from sklearn.linear_model import LogisticRegression
    q = rows[(rows["report_status"] == "Questionable")].dropna(subset=["p_model"])
    prior = float(q["played"].mean())
    rate = {t: shrunk_team_rate(g["played"], prior) for t, g in q.groupby("team")}
    X = np.column_stack([_lg(q["p_model"]), _lg(q["team"].map(rate).fillna(prior)), q["pr_Did"], q["pr_Limited"], q["pr_Full"]])
    return dict(model=LogisticRegression(C=1.0, max_iter=1000).fit(X, q["played"]), rate=rate, prior=prior)


def apply_questionable(f: pd.DataFrame, live: dict) -> pd.DataFrame:
    """Replace p_play on Questionable rows with the recalibrated value; other rows are unchanged."""
    f = f.copy()
    m = (f["report_status"] == "Questionable") & f["p_play"].notna()
    if m.any():
        x = f[m]
        X = np.column_stack([_lg(x["p_play"]), _lg(x["team"].map(live["rate"]).fillna(live["prior"])),
                             x["pr_Did"], x["pr_Limited"], x["pr_Full"]])
        f.loc[m, "p_play"] = live["model"].predict_proba(X)[:, 1]
    return f


def combine_rows(frames: list[pd.DataFrame]) -> pd.DataFrame:
    """Stack the lab frames' rows; where a key appears twice, keep the first row that has a prediction.
    The main frame's 2022 rows have none (2022 is its warm-up season), so the replication frame's 2022
    rows are kept instead of dropped (red team RT-11)."""
    a = pd.concat(frames, ignore_index=True)
    a = a.assign(_has=a["p_model"].notna()).sort_values("_has", ascending=False, kind="stable")
    return a.drop_duplicates(["player_id", "season", "week", "t"]).drop(columns="_has").sort_index()


def live_from_rows() -> dict | None:
    files = sorted(OUT.glob("avail_rows_*.csv.gz"))
    if not files:
        return None
    a = combine_rows([pd.read_csv(f) for f in files])
    from src.round3 import INJ
    inj = pd.read_csv(INJ, usecols=["gsis_id", "season", "week", "team", "game_type"], low_memory=False)
    inj = inj[inj["game_type"] == "REG"].drop_duplicates(["gsis_id", "season", "week"], keep="last")
    a = a.merge(inj.rename(columns={"gsis_id": "player_id", "week": "t"})[["player_id", "season", "t", "team"]],
                on=["player_id", "season", "t"], how="left")
    return fit_live(a)


def evaluate() -> dict:
    a = combine_rows([pd.read_csv(f) for f in sorted(OUT.glob("avail_rows_*.csv.gz"))]).dropna(subset=["p_model"])
    from src.round3 import INJ
    inj = pd.read_csv(INJ, usecols=["gsis_id", "season", "week", "team", "game_type"], low_memory=False)
    inj = inj[inj["game_type"] == "REG"].drop_duplicates(["gsis_id", "season", "week"], keep="last")
    a = a.merge(inj.rename(columns={"gsis_id": "player_id", "week": "t"})[["player_id", "season", "t", "team"]],
                on=["player_id", "season", "t"], how="left")
    a["p_new"] = np.nan
    for s in TEST:
        c = calibrated(a, s)
        a.loc[c.index, "p_new"] = c
    q = a[(a["report_status"] == "Questionable") & a["season"].isin(TEST)].dropna(subset=["p_new"])
    br = {c: {int(s): round(float(((g[c] - g["played"]) ** 2).mean()), 4) for s, g in q.groupby("season")} for c in ("p_model", "p_new")}
    wins = sum(br["p_new"][s] < br["p_model"][s] for s in br["p_new"])
    bins = calibration_bins(q["p_new"], q["played"])
    old_bins = calibration_bins(q["p_model"], q["played"])
    res = dict(rows=int(len(q)), seasons_in_training=sorted(int(s) for s in a["season"].unique()), brier=br,
               new_better_seasons=f"{wins} of {len(br['p_new'])}", max_bin_gap=round(float(bins["gap"].max()), 3),
               bins=bins.round(3).to_dict("records"), old_bins=old_bins.round(3).to_dict("records"),
               passes=bool(wins >= 3 and bins["gap"].max() <= 0.05))
    return res


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[0] == "rows":
        print(rows())
    else:
        r = evaluate()
        (OUT / "q_calib.json").write_text(json.dumps(r, indent=1))
        print(json.dumps({k: v for k, v in r.items() if "bins" not in k}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
