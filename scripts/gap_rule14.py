"""Rule #14 (docs/improvements.md): playoff-week ranges from playoff-week quantiles of earlier seasons.

    python scripts/gap_rule14.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.points_lab as lab  # noqa: E402

d = lab.build_frame()
p = lab._load_pred(d, lab.DEFAULT_PROJECTION)
e1 = pd.read_csv(lab.ROOT / "outputs" / "experiments" / "round3" / "e1_rows.csv.gz")
st = e1[~e1["lineup_slot_id"].isin([20, 21])]
started = set(zip(st["player_id"], st["season"], st["week"]))
tier = lab.projection_tier(d, p)
rows = []
for s in (2024, 2025, 2026):
    m = lab.eval_mask(d) & p.notna() & (d["season"] < s)
    lo_a, hi_a, _ = lab.tier_quantiles(d, p, m)                         # all weeks (current method)
    lo_p, hi_p, _ = lab.tier_quantiles(d, p, m & (d["y_week"] >= 14))  # playoff weeks only (rule #14)
    te = lab.eval_mask(d) & p.notna() & (d["season"] == s) & (d["y_week"] >= 14)
    t = d[te].assign(pred=p[te], tier=tier[te])
    t = t[np.array([k in started for k in zip(t["player_id"], t["season"], t["y_week"])], dtype=bool) & (t["tier"] != "fringe").to_numpy(dtype=bool)]
    k = list(zip(t["position"], t["tier"]))
    for name, lo, hi in (("all_weeks", lo_a, hi_a), ("playoff", lo_p, hi_p)):
        l = pd.Series([lo.get(x, lo_a.get(x)) for x in k], index=t.index)
        h = pd.Series([hi.get(x, hi_a.get(x)) for x in k], index=t.index)
        t[f"in_{name}"] = ((t["y"] >= t["pred"] + l) & (t["y"] <= t["pred"] + h)).astype(float)
    rows.append(t)
a = pd.concat(rows)
cov = {n: round(float(a[f"in_{n}"].mean()), 3) for n in ("all_weeks", "playoff")}
by_pos = {pos: dict(n=int(len(g)), playoff=round(float(g["in_playoff"].mean()), 3),
                    all_weeks=round(float(g["in_all_weeks"].mean()), 3)) for pos, g in a.groupby("position")}
passes = 0.77 <= cov["playoff"] <= 0.83 and all(v["playoff"] >= 0.70 for v in by_pos.values() if v["n"] >= 50)
out = dict(rows=int(len(a)), coverage=cov, by_position=by_pos, passes=passes)
(Path(lab.OUT) / "improve" / "playoff_ranges.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
