"""Improvement #7 comparison on WR and TE rows: hgb_rbv_routes against hgb_all_vegas_rbv (lab set by LAB_* env vars).
Seasons without route data (2026; 2014-2016) are reported but can't support the rule."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402
import numpy as np  # noqa: E402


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
res = {"wr_te": paired(d, "hgb_rbv_routes", "hgb_all_vegas_rbv", d["position"].isin(["WR", "TE"]))}
for pos in ("WR", "TE"):
    res[pos] = paired(d, "hgb_rbv_routes", "hgb_all_vegas_rbv", d["position"] == pos)
(Path(lab.OUT) / "improve" / "improve7_routes.json").parent.mkdir(parents=True, exist_ok=True)
(Path(lab.OUT) / "improve" / "improve7_routes.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: {x: v[x] for x in ("n", "diff", "ci_lo", "ci_hi", "by_season")} for k, v in res.items()}, indent=1))
