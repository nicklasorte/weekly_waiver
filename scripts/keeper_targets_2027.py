"""Cheap future-keeper targets on rival rosters (method registered in docs/rules/keeper_set.md).

    .venv/bin/python -I scripts/keeper_targets_2027.py
        -> outputs/draft/keeper_targets_2027.csv (targets only) and outputs/draft/keeper_targets_2027.json

A rival player is a target if the 2.5th percentile of his 2027 keeper surplus S, at his cost round, is above 0.
S = E[max(0, VOR) | position, Nov 27, 2026 dynasty rank] (pairs 2021-2025) - slot value (2023-2025 league picks)
+ the young-player bias (forward residuals 2022-2025) for players aged 24 or younger in 2027.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src import draft as D  # noqa: E402
import keeper_set_backtest as K  # noqa: E402

SEASON, ME = 2027, 7
L = K.load()
pp = K.pairs(L, SEASON)
pp["age"] = pp["season"] - pd.to_datetime(pp["birthdate"], errors="coerce").dt.year
resid = D.forward_residuals(pp, range(2022, 2026))
picks = K.pick_vor0(L, range(2023, 2026))
assert picks["vor0"].notna().all()

live = pd.read_csv(D.LEAGUE / "rosters_live_2026_wk13.csv", dtype={"espn_player_id": str})
assert not live["espn_player_id"].duplicated().any(), "a player on two live rosters"
d26 = L["dr"][L["dr"]["season"] == 2026].set_index("espn_player_id")
r = live[(live["team_id"] != ME) & live["pos"].isin(D.POOL)].copy()
r["kept_2026"] = r["espn_player_id"].map(d26["keeper"]).fillna(0).astype(int) == 1
r = r[~r["kept_2026"]].copy()
r["drafted_2026"] = r["espn_player_id"].isin(d26.index)
r["cost_round"] = r["espn_player_id"].map(d26["round"]).fillna(15).astype(int)
dy = L["dy"][L["dy"]["season"] == SEASON]
dmap = dy.dropna(subset=["espn_id"]).drop_duplicates("espn_id").set_index("espn_id")
r["listed"] = r["espn_player_id"].isin(dmap.index)
n_listed = dy.groupby("pos").size()
r["pos_rank"] = r["espn_player_id"].map(dmap["pos_rank"]).fillna(r["pos"].map(n_listed + 1))
birth = r["espn_player_id"].map(L["espn"]["birthdate"])
r["age_2027"] = SEASON - pd.to_datetime(birth, errors="coerce").dt.year
r["young"] = r["age_2027"] <= D.YOUNG_AGE
unmatched_age = int(r["age_2027"].isna().sum())

players = r.rename(columns={"espn_player_id": "key", "cost_round": "cost"})[["key", "pos", "pos_rank", "cost", "young"]]
S, draws = D.boot_surplus(pp, picks, players, resid=resid, n=K.B, seed=0)
S0, _ = D.boot_surplus(pp, picks, players, resid=None, n=1, seed=0)
r["S"] = r["espn_player_id"].map(S)
r["S_uncorrected"] = r["espn_player_id"].map(S0)
r["lo"] = r["espn_player_id"].map({k: np.percentile(v, 2.5) for k, v in draws.items()})
r["hi"] = r["espn_player_id"].map({k: np.percentile(v, 97.5) for k, v in draws.items()})
r["target"] = r["lo"] > 0
cols = ["name", "team_id", "pos", "cost_round", "drafted_2026", "pos_rank", "age_2027", "S", "lo", "hi", "S_uncorrected"]
t = r[r["target"]].sort_values("S", ascending=False)[cols].rename(columns={"name": "player"})
t.round(1).to_csv(D.OUT / "keeper_targets_2027.csv", index=False)

# young-player bias and its bootstrap interval (rows resampled within age group)
rng = np.random.default_rng(0)
yb = [D.young_bias(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for _, g in resid.groupby(resid["age"] <= D.YOUNG_AGE)]))
      for _ in range(2000)]
res = dict(
    rival_players=int(len(live[live["team_id"] != ME])), eligible_skill=int(len(r)),
    listed_in_dynasty=int(r["listed"].sum()), missing_age=unmatched_age,
    fit_pairs=int(len(pp)), slot_picks=int(len(picks)), dynasty_scrape=str(dy["scrape_date"].iloc[0]),
    young_bias=dict(value=round(D.young_bias(resid), 1), ci=[round(float(v), 1) for v in np.percentile(yb, [2.5, 97.5])],
                    young_rows=int((resid["age"] <= D.YOUNG_AGE).sum()), older_rows=int((resid["age"] > D.YOUNG_AGE).sum()),
                    seasons=sorted(int(s) for s in resid["season"].unique())),
    slot_value_by_round={int(k): round(v, 1) for k, v in D.slot_means(picks).items()},
    targets=int(len(t)), targets_by_cost_round={int(k): int(v) for k, v in t["cost_round"].value_counts().sort_index().items()},
    target_rows=t.round(1).to_dict("records"))
(D.OUT / "keeper_targets_2027.json").write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: v for k, v in res.items() if k != "target_rows"}, indent=1))
print(t.round(1).to_string(index=False))
