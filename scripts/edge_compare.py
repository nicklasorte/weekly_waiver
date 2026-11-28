"""Paired comparisons for X1 and X2 against hgb_all_vegas_rbv, for the lab set by LAB_* env vars."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402


def paired(d, a, b, mask):
    pa, pb = lab._load_pred(d, a), lab._load_pred(d, b)
    m = lab.eval_mask(d) & pa.notna() & pb.notna() & mask
    diff = (d.loc[m, "y"] - pa[m]).abs() - (d.loc[m, "y"] - pb[m]).abs()
    by = diff.groupby(d.loc[m, "player_id"]).agg(["sum", "size"])
    idx = np.random.default_rng(0).integers(0, len(by), (2000, len(by)))
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    lo, hi = np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])
    bys = {int(k): round(float(v), 4) for k, v in diff.groupby(d.loc[m, "season"]).mean().items()}
    return dict(a=a, b=b, n=int(m.sum()), diff=round(float(diff.mean()), 4), ci_lo=round(float(lo), 4),
                ci_hi=round(float(hi), 4), better_seasons=sum(v < 0 for v in bys.values()), seasons=len(bys), by_season=bys)


d = lab.build_frame()
res = {"x1_all": paired(d, "hgb_rbv_xfp", "hgb_all_vegas_rbv", d["position"].notna()),
       "x2_rb": paired(d, "hgb_rbv_hvt", "hgb_all_vegas_rbv", d["position"] == "RB")}
if (Path(lab.PREDS) / "hgb_rbv_gl.csv.gz").exists():
    res["g1b_rb"] = paired(d, "hgb_rbv_gl", "hgb_all_vegas_rbv", d["position"] == "RB")
for pos in lab.POSITIONS:
    res[f"x1_{pos}"] = paired(d, "hgb_rbv_xfp", "hgb_all_vegas_rbv", d["position"] == pos)
out = Path(lab.OUT) / "edge_compare.json"
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: {x: v[x] for x in ("n", "diff", "ci_lo", "ci_hi", "better_seasons", "seasons")} for k, v in res.items()}, indent=0))
