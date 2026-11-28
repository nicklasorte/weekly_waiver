"""Manager profiles (source #1, rule in docs/source_mining_plan.md): which in-game habits are stable
enough to plan trades and claims around. Team IDs and in-game behavior only.

    python -m src.profiles
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "data" / "history" / "league"
OUT = ROOT / "outputs" / "profiles"
POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE", 5: "K", 16: "DST"}
SLOTS = {"QB": 1, "RB": 2, "WR": 3, "TE": 1, "K": 1, "DST": 1}
METRICS = ["bench_loss", "espn_gap", "zero_starts", "dst_change", "adds"]


def _lineup(r: pd.DataFrame, by: str) -> list:
    """Indexes of the best lineup by column `by`: QB, 2 RB, 3 WR, TE, FLEX (RB/WR/TE), K, D/ST."""
    pick, left = [], []
    for p, k in SLOTS.items():
        s = r[r["pos"] == p].sort_values(by, ascending=False)
        pick += list(s.index[:k])
        if p in ("RB", "WR", "TE"):
            left += list(s.index[k:])
    if left:
        pick.append(r.loc[left, by].idxmax())
    return pick


def best_points(r: pd.DataFrame, col: str) -> float:
    return float(r.loc[_lineup(r, col), col].sum())


def week_metrics(r: pd.DataFrame) -> dict:
    actual = float(r.loc[r["started"], "pts"].sum())
    espn = float(r.loc[_lineup(r, "proj"), "pts"].sum())
    return dict(bench_loss=best_points(r, "pts") - actual, espn_gap=actual - espn,
                zero_starts=int(((r["pts"] <= 0) & r["started"]).sum()))


def dst_changes(wk: pd.DataFrame) -> pd.Series:
    """1 when a team starts a different D/ST than the last one it started that season, 0 when the same, NaN
    for its first week and for weeks with no D/ST started (an empty week is not two changes; RT-13)."""
    wk = wk.sort_values(["team_id", "season", "week"])
    prev = wk.groupby(["team_id", "season"])["dst"].transform(lambda s: s.ffill().shift())
    ch = (prev != wk["dst"]).astype(float)
    return ch.where(wk["dst"].notna() & prev.notna())


def team_seasons() -> pd.DataFrame:
    rp = pd.read_csv(L / "roster_points_espn_proj.csv")
    rp = rp[rp["pos_id"].isin(POS)].assign(pos=lambda x: x["pos_id"].map(POS))
    rp["pts"], rp["proj"] = rp["pts"].fillna(0.0), rp["proj"].fillna(0.0)
    rp["started"] = ~rp["lineup_slot_id"].isin([20, 21])
    rows = []
    for (s, w, t), r in rp.groupby(["season", "scoring_period", "team_id"]):
        if r["proj"].sum() == 0:
            continue
        m = week_metrics(r.reset_index(drop=True))
        dst = r.loc[r["started"] & (r["pos"] == "DST"), "espn_player_id"]
        rows.append(dict(season=s, week=w, team_id=t, dst=int(dst.iloc[0]) if len(dst) else None, **m))
    wk = pd.DataFrame(rows).sort_values(["team_id", "season", "week"])
    wk["dst_change"] = dst_changes(wk)
    ts = wk.groupby(["season", "team_id"]).agg(weeks=("week", "size"), bench_loss=("bench_loss", "mean"),
                                               espn_gap=("espn_gap", "mean"), zero_starts=("zero_starts", "mean"),
                                               dst_change=("dst_change", "mean")).reset_index()
    tx = pd.read_csv(L / "transactions.csv")
    adds = tx[(tx["status"] == "EXECUTED") & (tx["item_type"] == "ADD") & (tx["season"] <= 2025)]
    a = adds.groupby(["season", "team_id"]).size().rename("n_adds").reset_index()
    ts = ts.merge(a, on=["season", "team_id"], how="left")
    ts["adds"] = np.where(ts["season"] <= 2025, ts["n_adds"].fillna(0) / ts["weeks"], np.nan)
    assert not ts.duplicated(["season", "team_id"]).any()
    return ts.drop(columns=["n_adds"])


def stability(ts: pd.DataFrame) -> dict:
    mgr = pd.read_csv(L / "teams.csv")[["season", "team_id", "manager"]]
    ts = ts.merge(mgr, on=["season", "team_id"], how="left")
    assert not ts.duplicated(["season", "team_id"]).any()
    res = {}
    for m in METRICS:
        pairs = {}
        for s in sorted(ts["season"].unique())[:-1]:
            a = ts[ts["season"] == s][["team_id", "manager", m]]
            b = ts[ts["season"] == s + 1][["team_id", "manager", m]]
            x = a.merge(b, on="team_id", suffixes=("_a", "_b"))
            x = x[(x["manager_a"] == x["manager_b"])].dropna(subset=[f"{m}_a", f"{m}_b"])
            if len(x):
                pairs[f"{s}-{s + 1}"] = dict(n=int(len(x)), rho=round(float(x[f"{m}_a"].corr(x[f"{m}_b"], method="spearman")), 3))
        ok = all(p["n"] >= 10 for p in pairs.values()) and len(pairs) > 0
        mean = float(np.mean([p["rho"] for p in pairs.values()])) if pairs else float("nan")
        res[m] = dict(pairs=pairs, mean_rho=round(mean, 3), stable=bool(ok and mean >= 0.3))
    return res


def main(argv=None) -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    ts = team_seasons()
    st = stability(ts)
    cur = ts[ts["season"] == ts["season"].max()].copy()
    names = pd.read_csv(L / "teams.csv")
    names = names[names["season"] == names["season"].max()][["team_id", "team_name"]]
    keep = [m for m in METRICS if st[m]["stable"]]
    if "adds" in keep:  # 2026 transactions stop at Week 4: use the latest full season (2025)
        last = ts[ts["adds"].notna()]["season"].max()
        cur = cur.drop(columns=["adds"]).merge(ts[ts["season"] == last][["team_id", "adds"]].rename(
            columns={"adds": f"adds_{int(last)}"}), on="team_id", how="left")
        keep = [k if k != "adds" else f"adds_{int(last)}" for k in keep]
    cur = cur.merge(names, on="team_id")[["team_id", "team_name", "weeks"] + keep].round(2)
    ts.round(3).to_csv(OUT / "team_seasons.csv", index=False)
    cur.to_csv(OUT / "profiles_2026.csv", index=False)
    (OUT / "stability.json").write_text(json.dumps(dict(stability=st, stable_traits=keep), indent=1))
    print(json.dumps(st, indent=1))
    print(cur.to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
