"""Rule #12 (docs/improvements.md): return rates after an Out tag. Fit 2014-2022, test 2023-2025.

    python scripts/gap_rule12.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.gaps import return_rates  # noqa: E402

inj = pd.read_csv(ROOT / "data" / "history" / "nfl" / "injuries_2013_2026.csv", low_memory=False)
inj = inj[inj["position"].isin(["QB", "RB", "WR", "TE"])]
cols = ["player_id", "season", "week"]
pan = pd.concat([pd.read_csv(ROOT / "data" / "processed" / f, usecols=cols, low_memory=False)
                 for f in ("panel_2013_2022.csv", "panel.csv")]).drop_duplicates()
games = pd.read_csv(ROOT / "data" / "raw" / "games.csv", low_memory=False)
train = return_rates(inj[inj["season"].between(2014, 2022)], pan, games)
test = return_rates(inj[inj["season"].between(2023, 2025)], pan, games)
gap = {k: round(abs(train[k]["rate"] - test[k]["rate"]), 4) for k in train}
out = dict(train=train, test=test, abs_gap=gap, passes=all(v <= 0.10 for v in gap.values()))
p = ROOT / "outputs" / "experiments" / "improve" / "out_return_rates.json"
p.write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
