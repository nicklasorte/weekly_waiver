"""Improvement #3: hgb_all_vegas_rbv against hgb_all_vegas on the same frame, on RB rows with vacated carries.

Rule (docs/improvements.md, same as E6): lower MAE in 3 of 4 seasons, ties counted as ties, and the
player-bootstrap 95% interval below zero.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402

d = lab.build_frame()
a, b = lab._load_pred(d, "hgb_all_vegas_rbv"), lab._load_pred(d, "hgb_all_vegas")
m = lab.eval_mask(d) & (d["position"] == "RB") & (d["vacated_report"] > 0) & a.notna() & b.notna()
diff = (d.loc[m, "y"] - a[m]).abs() - (d.loc[m, "y"] - b[m]).abs()
by = diff.groupby(d.loc[m, "player_id"]).agg(["sum", "size"])
idx = np.random.default_rng(0).integers(0, len(by), (2000, len(by)))
boots = by["sum"].to_numpy()[idx].sum(1) / by["size"].to_numpy()[idx].sum(1)
lo, hi = np.percentile(boots, [2.5, 97.5])
bys = {int(k): round(float(v), 4) for k, v in diff.groupby(d.loc[m, "season"]).mean().items()}
better = sum(v < -1e-9 for v in bys.values())
ties = sum(abs(v) <= 1e-9 for v in bys.values())
same = (a[d["position"] != "RB"] - b[d["position"] != "RB"]).abs().max()
res = dict(rows=int(m.sum()), diff=round(float(diff.mean()), 4), ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
           by_season=bys, better_seasons=better, tied_seasons=ties, non_rb_max_abs_diff=float(same),
           passes=bool(better >= 3 and hi < 0))
res["decision"] = "keep citing E6 for handcuffs" if res["passes"] else "checklist drops the E6 claim; rbv's gain is not established"
out = Path(lab.OUT) / "improve" / "improve3_rescore.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
