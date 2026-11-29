"""Power check for docs/rules/vacated_targets.md, run before the rule is registered.

Uses only the base model (hgb_all_vegas_rbv) and outcomes, never the new idea. A simulated "new" model is
the base plus a model-to-model perturbation (resampled from hgb_rbv_routes - hgb_all_vegas_rbv on WR/TE rows,
the closest earlier WR/TE feature change) plus a pull toward the outcome on affected rows sized to a true
affected-row MAE gain. Reports how often the 2023-2026 part of the rule (3 of 4 seasons, interval below 0) passes.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402
from src.round3 import teammate_vacated_targets  # noqa: E402

d = lab.build_frame()
b, r = lab._load_pred(d, "hgb_all_vegas_rbv"), lab._load_pred(d, "hgb_rbv_routes")
vt = teammate_vacated_targets(d)
m = lab.eval_mask(d) & d["position"].isin(["WR", "TE"]) & b.notna() & r.notna() & (vt > 0)
y, base = d.loc[m, "y"].to_numpy(), b[m].to_numpy()
pert = (r - b)[lab.eval_mask(d) & d["position"].isin(["WR", "TE"]) & b.notna() & r.notna()].to_numpy()
season, pid = d.loc[m, "season"].to_numpy(), d.loc[m, "player_id"].to_numpy()
codes, inv = np.unique(pid, return_inverse=True)
rng = np.random.default_rng(1)
res = {"rows": int(m.sum()), "perturbation_sd": round(float(pert.std()), 4), "by_true_gain": {}}
def subset_gain(k, noise):
    new = base + noise
    return (np.abs(y - (new + k * (y - new))) - np.abs(y - base)).mean()


cal = [rng.choice(pert, len(base)) for _ in range(20)]  # calibration draws, not reused below
for gain in (0.0, -0.015, -0.026, -0.04):
    # pull toward y by a fixed fraction k, set so the expected subset MAE change equals `gain`;
    # each simulated sample then varies around it
    lo_k, hi_k = 0.0, 0.5
    for _ in range(25):
        k = (lo_k + hi_k) / 2
        g = np.mean([subset_gain(k, c) for c in cal])
        lo_k, hi_k = (k, hi_k) if g > gain else (lo_k, k)
    passes, means = [], []
    for _ in range(200):
        new = base + rng.choice(pert, len(base))
        diff = np.abs(y - (new + k * (y - new))) - np.abs(y - base)
        bys = [diff[season == s].mean() for s in (2023, 2024, 2025, 2026)]
        s_, c_ = np.bincount(inv, diff), np.bincount(inv)
        idx = rng.integers(0, len(codes), (1000, len(codes)))
        hi = np.percentile(s_[idx].sum(1) / c_[idx].sum(1), 97.5)
        passes.append(sum(v < 0 for v in bys) >= 3 and hi < 0)
        means.append(diff.mean())
    res["by_true_gain"][str(gain)] = dict(pass_rate=round(float(np.mean(passes)), 3),
                                          sim_mean_sd=round(float(np.std(means)), 4))
out = Path(lab.OUT) / "improve" / "vacated_targets_power.json"
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
