"""Can a correct keeper rule pass the registered backtest (docs/rules/keeper_set.md)? Synthetic check.

    .venv/bin/python -I scripts/keeper_set_power.py   -> outputs/draft/keeper_set_power.json

36 team-seasons with the league's real keeper counts (outputs/draft/keeper_set_counts.json) and 13 eligible
players each. A player's expected surplus is N(-10, 30); his realized surplus adds N(0, noise) luck. The "correct"
rule knows the expected surplus exactly; the rival chooser ranks by expected surplus plus N(0, chooser_sd).
The pass rule is one comparison of the two registered ones: pooled total above 0 and the team-season bootstrap
2.5th percentile above 0.
"""
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "outputs" / "draft"
c = json.loads((OUT / "keeper_set_counts.json").read_text())
ks = [int(k) for v in c["seasons"].values() for k, n in v["keeper_count_hist"].items() for _ in range(n)]
rng = np.random.default_rng(1)


def trial(chooser_sd, noise, n=13):
    d = []
    for k in ks:
        mu = rng.normal(-10, 30, n)
        real = mu + rng.normal(0, noise, n)
        rule = np.argsort(-mu)[:k]
        rule = rule[mu[rule] > 0]
        rival = np.argsort(-(mu + rng.normal(0, chooser_sd, n)))[:k]
        d.append(real[rule].sum() - real[rival].sum())
    d = np.array(d)
    b = d[rng.integers(0, len(d), (2000, len(d)))].sum(1)
    return bool(d.sum() > 0 and np.percentile(b, 2.5) > 0)


res = {"team_seasons": len(ks), "trials": 300, "pass_rate": {}}
for sd in (15, 30, 50):
    for noise in (60, 80):
        res["pass_rate"][f"chooser_sd={sd},luck_sd={noise}"] = round(float(np.mean([trial(sd, noise) for _ in range(300)])), 2)
(OUT / "keeper_set_power.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
