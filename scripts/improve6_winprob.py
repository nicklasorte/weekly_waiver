"""Improvement #6: two-week win-probability lineups against ESPN lineups (rule: docs/improvements.md, clarification)."""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402

L = lab.ROOT / "data" / "history" / "league"
POS = {1: "QB", 2: "RB", 3: "WR", 4: "TE"}
rp = pd.read_csv(L / "roster_points_espn_proj.csv")
rp = rp[rp["pos_id"].isin(POS)].assign(pos=lambda x: x["pos_id"].map(POS))
rp["pts"], rp["proj"] = rp["pts"].fillna(0.0), rp["proj"].fillna(0.0)
m = pd.read_csv(L / "matchups.csv")
m = m[(m["playoff_tier"] == "WINNERS_BRACKET") & (m["season"] < 2026)]

# spreads: 80% error band by position and tier, from lab rows of earlier seasons
d = lab.build_frame()
p = lab._load_pred(d, lab.DEFAULT_PROJECTION)
SIG = {}
for s in (2023, 2024, 2025):
    mk = lab.eval_mask(d) & p.notna() & (d["season"] < s)
    lo, hi, _ = lab.tier_quantiles(d, p, mk)
    SIG[s] = {k: (hi[k] - lo[k]) / (2 * 1.2816) for k in lo.index}


def tiers(week_df):
    r = week_df.groupby("pos")["proj"].rank(ascending=False, method="first")
    n = week_df["pos"].map(lab.STARTABLE)
    return np.where(r <= n / 2, "top", np.where(r <= n, "starter", "fringe"))


def lineups(roster):
    qb, rb, wr, te = (roster[roster["pos"] == k].index.tolist() for k in ("QB", "RB", "WR", "TE"))
    for q in itertools.combinations(qb, 1):
        for t in itertools.combinations(te, 1):
            for r in itertools.combinations(rb, 2):
                for w in itertools.combinations(wr, 3):
                    used = set(q + t + r + w)
                    for f in [i for i in rb + wr + te if i not in used] or [None]:
                        yield list(q + t + r + w) + ([f] if f is not None else [])


def best(roster, score):
    return max(lineups(roster), key=score)


rows = []
for g in m.itertuples():
    weeks = (15, 16) if g.matchup_period == 15 else (17, 18)
    for me, opp in ((g.home_team_id, g.away_team_id), (g.away_team_id, g.home_team_id)):
        known = 0.0
        tot = {"wp": 0.0, "espn": 0.0}
        differ = False
        for k, w in enumerate(weeks):
            wk = rp[(rp["season"] == g.season) & (rp["scoring_period"] == w)].copy()
            if wk["proj"].sum() == 0:
                continue  # no ESPN projections (Week 18)
            wk["tier"] = tiers(wk)
            wk["sig"] = [SIG[g.season].get((ps, t), 6.0) for ps, t in zip(wk["pos"], wk["tier"])]
            R, O = wk[wk["team_id"] == me], wk[wk["team_id"] == opp]
            l0 = best(R, lambda L_: R.loc[L_, "proj"].sum())
            o0 = best(O, lambda L_: O.loc[L_, "proj"].sum())
            mu_o, var_o = O.loc[o0, "proj"].sum(), (O.loc[o0, "sig"] ** 2).sum()
            later = (R.loc[l0, "proj"].sum() - mu_o) if k == 0 else 0.0  # first week: assume a similar margin next week
            later_var = ((R.loc[l0, "sig"] ** 2).sum() + var_o) if k == 0 else 0.0
            def wp(L_):
                mu = known + R.loc[L_, "proj"].sum() - mu_o + later
                sd = math.sqrt((R.loc[L_, "sig"] ** 2).sum() + var_o + later_var)
                return mu / sd
            l1 = best(R, wp)
            differ |= set(l1) != set(l0)
            tot["wp"] += R.loc[l1, "pts"].sum()
            tot["espn"] += R.loc[l0, "pts"].sum()
            known += R.loc[l0, "pts"].sum() - O.loc[o0, "pts"].sum()  # realized margin carried into week 2
        rows.append(dict(season=int(g.season), period=int(g.matchup_period), team=int(me), differ=bool(differ),
                         wp_pts=round(tot["wp"], 1), espn_pts=round(tot["espn"], 1), diff=round(tot["wp"] - tot["espn"], 1)))
r = pd.DataFrame(rows)
dif = r[r["differ"]]
better = int((dif["diff"] > 0).sum())
res = dict(team_matchups=int(len(r)), differ=int(len(dif)), better=better, worse=int((dif["diff"] < 0).sum()),
           mean_diff_when_differ=round(float(dif["diff"].mean()), 2) if len(dif) else None,
           passes=bool(len(dif) and better >= 6 and better >= (2 / 3) * len(dif)), rows=r.to_dict("records"))
res["decision"] = "use win-probability lineups in close two-week matchups" if res["passes"] else "ESPN keeps setting lineups"
(lab.OUT / "improve" / "improve6_winprob.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))
