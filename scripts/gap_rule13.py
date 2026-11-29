"""Rule #13 (docs/improvements.md): first game back after 2+ missed team games, residual relative to the season.

    python scripts/gap_rule13.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import src.points_lab as lab  # noqa: E402
from src.gaps import first_game_back  # noqa: E402

d = lab.build_frame()
p = lab._load_pred(d, lab.DEFAULT_PROJECTION)
games = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
m = lab.eval_mask(d) & p.notna() & d["season"].between(2023, 2026)
t = d[m].assign(res=(d["y"] - p)[m])
t["back"] = first_game_back(t, games).to_numpy()
counts = t[t["back"]].groupby("season").size().to_dict()
if min(counts.values()) < 30 or len(counts) < 4:
    raise SystemExit(f"stop: rows per season {counts}; the rule becomes 3 of 3 and must be re-registered")
rel = t["res"] - t.groupby("season")["res"].transform(lambda s: s[~t.loc[s.index, "back"]].mean())
t["rel"] = rel


def effect(x):
    by = x.groupby("player_id")["rel"].agg(["sum", "size"])
    idx = np.random.default_rng(0).integers(0, len(by), (2000, len(by)))
    b = by["sum"].to_numpy()[idx].sum(1) / by["size"].to_numpy()[idx].sum(1)
    return round(float(x["rel"].mean()), 3), [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]


back = t[t["back"]]
per = {int(s): round(float(g["rel"].mean()), 3) for s, g in back.groupby("season")}
pooled, ci = effect(back)
qb, qb_ci = effect(back[back["position"] == "QB"])
other, other_ci = effect(back[back["position"] != "QB"])
passes = sum(v < 0 for v in per.values()) >= 3 and ci[1] < 0
out = dict(rows=int(len(back)), rows_by_season={int(k): int(v) for k, v in counts.items()}, by_season=per,
           pooled=pooled, ci=ci, passes=passes,
           offsets=dict(QB=dict(mean=qb, ci=qb_ci, n=int((back["position"] == "QB").sum())),
                        other=dict(mean=other, ci=other_ci, n=int((back["position"] != "QB").sum()))))
(Path(lab.OUT) / "improve" / "first_game_back.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
