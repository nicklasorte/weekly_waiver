"""Improvement #2 check: 80% next-game range coverage for startable players on league-started rows, 2024-2026.

Rule (docs/improvements.md): coverage 0.75-0.85 for startable players at every position.
Each test season uses error quantiles from earlier seasons only. Pooled (old) and tier-aware (new) are both reported.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402

d = lab.build_frame()
p = lab._load_pred(d, lab.DEFAULT_PROJECTION)
e1 = pd.read_csv(lab.ROOT / "outputs" / "experiments" / "round3" / "e1_rows.csv.gz")
started = set(zip(e1.loc[~e1["lineup_slot_id"].isin([20, 21]), "player_id"], e1["season"], e1["week"]))
tier = lab.projection_tier(d, p)
res = {}
for s in (2024, 2025, 2026):
    m = lab.eval_mask(d) & p.notna() & (d["season"] < s)
    lo_t, hi_t, _ = lab.tier_quantiles(d, p, m)
    e = (d.loc[m, "y"] - p[m]).groupby(d.loc[m, "position"])
    lo_p, hi_p = e.quantile(0.1), e.quantile(0.9)
    te = lab.eval_mask(d) & p.notna() & (d["season"] == s)
    t = d[te].assign(pred=p[te], tier=tier[te])
    t = t[[k in started for k in zip(t["player_id"], t["season"], t["y_week"])]]
    t = t[t["tier"] != "fringe"]
    for kind in ("pooled", "tier"):
        lo = t["position"].map(lo_p) if kind == "pooled" else pd.Series([lo_t.get(k) for k in zip(t["position"], t["tier"])], index=t.index)
        hi = t["position"].map(hi_p) if kind == "pooled" else pd.Series([hi_t.get(k) for k in zip(t["position"], t["tier"])], index=t.index)
        t[f"in_{kind}"] = ((t["y"] >= t["pred"] + lo) & (t["y"] <= t["pred"] + hi)).astype(float)
    res[s] = t
allr = pd.concat(res.values())
cov = {k: {pos: round(float(g[f"in_{k}"].mean()), 3) for pos, g in allr.groupby("position")} for k in ("pooled", "tier")}
n = {pos: int(len(g)) for pos, g in allr.groupby("position")}
out = dict(rows=n, coverage=cov, passes=bool(all(0.75 <= v <= 0.85 for v in cov["tier"].values())))
f = Path(lab.OUT) / "improve" / "improve2_ranges.json"
f.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
