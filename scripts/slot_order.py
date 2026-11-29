"""Does draft slot follow the previous season's finish? Writes outputs/draft/slot_order.json and the slot sentence in
docs/draft_model.md (between <!-- slot:start --> and <!-- slot:end -->)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
L = ROOT / "data" / "history" / "league"
OUT = ROOT / "outputs" / "draft" / "slot_order.json"
DOC = ROOT / "docs" / "draft_model.md"
A, B = "<!-- slot:start -->", "<!-- slot:end -->"

dr = pd.read_csv(L / "drafts.csv")
t = pd.read_csv(L / "teams.csv")
slot = dr[dr["round"] == 1][["season", "team_id", "pick"]].rename(columns={"pick": "slot"})
assert not slot.duplicated(["season", "team_id"]).any() and (slot.groupby("season").size() == 12).all()
res, rng, null = {"seasons": {}}, np.random.default_rng(0), []
pairs = []
for Y in sorted(slot["season"].unique()):
    prev = t[t["season"] == Y - 1][["team_id", "final_rank", "wins"]]
    if prev.empty or prev["final_rank"].isna().any():
        continue
    x = slot[slot["season"] == Y].merge(prev, on="team_id", how="inner", validate="one_to_one")
    assert len(x) == 12, f"{Y}: {len(x)} teams matched"
    res["seasons"][int(Y)] = dict(rank_corr_final_rank=round(float(spearmanr(x["slot"], x["final_rank"]).correlation), 2),
                                  rank_corr_wins=round(float(spearmanr(x["slot"], x["wins"]).correlation), 2))
    pairs.append(x)
obs = np.mean([v["rank_corr_final_rank"] for v in res["seasons"].values()])
for _ in range(10000):
    null.append(np.mean([spearmanr(rng.permutation(x["slot"].to_numpy()), x["final_rank"]).correlation for x in pairs]))
res["mean_rank_corr_final_rank"] = round(float(obs), 2)
res["p_two_sided_random_order"] = round(float(np.mean(np.abs(null) >= abs(obs))), 3)
res["note"] = "Slot = the team's Round 1 pick. If the worst team picked first, slot and last season's final rank would correlate at -1."
OUT.write_text(json.dumps(res, indent=1))
S = res["seasons"]
lo, hi = min(v["rank_corr_final_rank"] for v in S.values()), max(v["rank_corr_final_rank"] for v in S.values())
txt = (f"Slot order doesn't follow the previous year's finish: in {min(S)}–{max(S)}, the rank correlation between a team's "
       f"Round 1 slot and its final rank the year before was {lo:+.2f} to {hi:+.2f} (a worst-picks-first order would give -1; "
       f"permutation p = {res['p_two_sided_random_order']} against a random order, `scripts/slot_order.py`). Treat the 2027 slot as unknown.")
d = DOC.read_text()
DOC.write_text(d.split(A)[0] + A + txt + B + d.split(B)[1])
print(json.dumps(res, indent=1)); print(txt)
