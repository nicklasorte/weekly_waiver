"""Baseline counts for docs/rules/zero_starts.md: zero-point skill starts, Weeks 1-17, 2023-2026."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SKILL_SLOTS = [0, 2, 4, 6, 23]  # QB, RB, WR, TE, FLEX
r = pd.read_csv(ROOT / "data/history/league/roster_points_espn_proj.csv")
s = r[r.lineup_slot_id.isin(SKILL_SLOTS) & r.scoring_period.between(1, 17)]
z = s[s.pts == 0]
t = pd.DataFrame({"starts": s.groupby("season").size(), "zero": z.groupby("season").size()})
t["rate"] = (t.zero / t.starts).round(4)
print(t.to_string())
print("all:", len(z), "of", len(s), round(len(z) / len(s), 4))
print("team 7:", len(z[z.team_id == 7]), "of", len(s[s.team_id == 7]))
print("Weeks 14-17:", len(z[z.scoring_period >= 14]), "of", len(s[s.scoring_period >= 14]))
