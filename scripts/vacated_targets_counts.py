"""Step (a) for docs/rules/vacated_targets.md: data counts before the rule is registered (no outcomes).

Counts affected WR/TE rows (vacated_tgt > 0) on the scored rows by season, checks key uniqueness and how
well the injury report joins to the lab frame. Run once per frame (LAB_* env vars pick the frame).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import src.points_lab as lab  # noqa: E402
from src.round3 import load_injuries, teammate_vacated_targets  # noqa: E402

d = lab.build_frame()
dup = int(d.duplicated(lab.KEY).sum())
vt = teammate_vacated_targets(d)
m = lab.eval_mask(d) & d["position"].isin(["WR", "TE"])
aff = m & (vt > 0)
inj = load_injuries()
seasons = set(lab.TEST_SEASONS)
# Join check: injury-report Out entries for skill players in the test seasons whose player_id the frame knows that season.
o = inj[(inj["report_status"] == "Out") & inj["season"].isin(seasons)]
known = set(zip(d["player_id"], d["season"]))
o_skill = o[[(p, s) in known for p, s in zip(o["player_id"], o["season"])]]
# Out entries in the frame's season that were matched through next_status (the teammate played the week before).
matched_next = d[d["next_status"] == "Out"]
res = dict(
    tag=lab.TAG or "main", frame_rows=int(len(d)), duplicate_keys=dup,
    scored_wr_te_rows=int(m.sum()), affected_rows=int(aff.sum()),
    affected_by_season={int(k): int(v) for k, v in aff.groupby(d.loc[aff, "season"]).size().items()},
    affected_by_position={k: int(v) for k, v in aff.groupby(d.loc[aff, "position"]).size().items()},
    affected_players=int(d.loc[aff, "player_id"].nunique()),
    vacated_tgt_median_affected=round(float(vt[aff].median()), 4) if aff.any() else None,
    scored_rows_all=int((lab.eval_mask(d)).sum()),
    status_rows_seen=int((d["next_status"].fillna("") != "").sum()),
    out_reports_test_seasons=int(len(o)), out_reports_for_frame_players=int(len(o_skill)),
    out_status_on_frame_rows=int(len(matched_next)),
)
out = Path(lab.OUT) / "improve" / "vacated_targets_counts.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
