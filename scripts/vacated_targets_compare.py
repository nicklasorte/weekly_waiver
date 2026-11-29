"""Paired comparison for docs/rules/vacated_targets.md: hgb_all_vegas_rbv_vt against hgb_all_vegas_rbv.

Run once per frame (LAB_* env vars pick it). Writes <lab OUT>/improve/vacated_targets.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402
from src.round3 import teammate_vacated_targets  # noqa: E402

A, B = "hgb_all_vegas_rbv_vt", "hgb_all_vegas_rbv"


def paired(d, pa, pb, mask):
    m = lab.eval_mask(d) & pa.notna() & pb.notna() & mask
    diff = (d.loc[m, "y"] - pa[m]).abs() - (d.loc[m, "y"] - pb[m]).abs()
    by = diff.groupby(d.loc[m, "player_id"]).agg(["sum", "size"])
    idx = np.random.default_rng(0).integers(0, len(by), (2000, len(by)))
    s, c = by["sum"].to_numpy(), by["size"].to_numpy()
    lo, hi = np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])
    bys = {int(k): float(v) for k, v in diff.groupby(d.loc[m, "season"]).mean().items()}
    return dict(n=int(m.sum()), players=int(len(by)), diff=float(diff.mean()), ci_lo=float(lo), ci_hi=float(hi),
                by_season=bys, fell=sum(v < -1e-9 for v in bys.values()),
                tied=sum(abs(v) <= 1e-9 for v in bys.values()), seasons=len(bys))


d = lab.build_frame()
pa, pb = lab._load_pred(d, A), lab._load_pred(d, B)
vt = teammate_vacated_targets(d)
wrte = d["position"].isin(["WR", "TE"])
qbrb = lab.eval_mask(d) & ~wrte & pa.notna() & pb.notna()
res = dict(tag=lab.TAG or "main", a=A, b=B,
           qb_rb_max_abs_diff=float((pa[qbrb] - pb[qbrb]).abs().max()),
           affected=paired(d, pa, pb, wrte & (vt > 0)),
           affected_WR=paired(d, pa, pb, (d["position"] == "WR") & (vt > 0)),
           affected_TE=paired(d, pa, pb, (d["position"] == "TE") & (vt > 0)),
           unaffected_wr_te=paired(d, pa, pb, wrte & (vt == 0)),
           all_rows=paired(d, pa, pb, d["position"].notna()))
out = Path(lab.OUT) / "improve" / "vacated_targets.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
