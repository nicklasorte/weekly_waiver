"""Improvement #4: does game wind add to the Vegas projection for D/ST and K?

Rule (docs/improvements.md): weekly rank correlation with points rises in 3 of 4 seasons (2023-2026), for D/ST or K.
Wind is nflverse's game-time reading (0 for domes and closed roofs), so it stands in for a forecast; a real
forecast would be noisier. Both projections are linear fits on earlier seasons, walk-forward.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import streamers as S  # noqa: E402

games = pd.read_csv(S.ROOT / "data" / "raw" / "games.csv", low_memory=False)
g = games[games["game_type"] == "REG"].copy()
g["wind_eff"] = np.where(g["roof"].isin(["dome", "closed"]), 0.0, g["wind"].fillna(g["wind"].median()))
w = pd.concat([g[["season", "week", "home_team", "wind_eff"]].rename(columns={"home_team": "team"}),
               g[["season", "week", "away_team", "wind_eff"]].rename(columns={"away_team": "team"})])
wind = w.set_index(["season", "week", "team"])["wind_eff"].to_dict()
u = S.unit_weeks(games)
u["f_wind"] = [wind.get((int(s), int(wk), t), np.nan) for s, wk, t in zip(u["season"], u["week"], u["team"])]
u = u.dropna(subset=["f_vegas", "f_wind"])
res = {}
for pos in ("DST", "K"):
    x = u[u["pos"] == pos].copy()
    x["p_v"], x["p_vw"] = np.nan, np.nan
    for s in S.TEST_SEASONS:
        tr, te = x[x["season"] < s], x["season"] == s
        A = np.column_stack([np.ones(len(tr)), tr["f_vegas"]])
        x.loc[te, "p_v"] = np.column_stack([np.ones(te.sum()), x.loc[te, "f_vegas"]]) @ np.linalg.lstsq(A, tr["pts"], rcond=None)[0]
        B = np.column_stack([np.ones(len(tr)), tr["f_vegas"], tr["f_wind"]])
        coef = np.linalg.lstsq(B, tr["pts"], rcond=None)[0]
        x.loc[te, "p_vw"] = np.column_stack([np.ones(te.sum()), x.loc[te, "f_vegas"], x.loc[te, "f_wind"]]) @ coef
        res.setdefault(pos, {}).setdefault("wind_coef", {})[int(s)] = round(float(coef[2]), 3)
    t = x[x["season"].isin(S.TEST_SEASONS)].dropna(subset=["p_v", "p_vw"])
    rho = {}
    for col in ("p_v", "p_vw"):
        rho[col] = {int(s): round(float(np.mean([gg[col].corr(gg["pts"], method="spearman") for _, gg in ts.groupby("week")
                                                  if len(gg) >= 6 and gg[col].nunique() > 1])), 4) for s, ts in t.groupby("season")}
    up = sum(rho["p_vw"][s] > rho["p_v"][s] for s in rho["p_v"])
    res[pos].update(rows=int(len(t)), rank_corr_vegas=rho["p_v"], rank_corr_vegas_wind=rho["p_vw"], rises=f"{up} of {len(rho['p_v'])}",
                    passes=bool(up >= 3))
res["decision"] = {p: ("add wind" if res[p]["passes"] else "no change") for p in ("DST", "K")}
out = S.ROOT / "outputs" / "experiments" / "improve" / "improve4_wind.json"
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
