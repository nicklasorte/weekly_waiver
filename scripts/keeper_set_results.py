"""Write the keeper-set results into docs/rules/keeper_set.md from the result files.

    .venv/bin/python -I scripts/keeper_set_results.py
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "draft"
DOC = ROOT / "docs" / "rules" / "keeper_set.md"
b = json.loads((OUT / "keeper_set_backtest.json").read_text())
t = json.loads((OUT / "keeper_targets_2027.json").read_text())


def cmp(name, c):
    bs = ", ".join(f"{k} {v:+.1f}" for k, v in c["by_season"].items())
    return (f"| Rule − {name} | {c['total']:+.1f} | {c['ci'][0]:+.1f} to {c['ci'][1]:+.1f} | {bs} | "
            f"{c['team_seasons_better']} / {c['worse']} / {c['same']} |")


tot = b["totals"]
lines = [
    "## Results",
    "",
    f"Written by `scripts/keeper_set_results.py` from `outputs/draft/keeper_set_backtest.json`, "
    f"`outputs/draft/keeper_set_backtest_rows.csv`, and `outputs/draft/keeper_targets_2027.json`.",
    "",
    f"**Outcome: {b['outcome']}.** The v2 flags stay; `keeper_set_v3` isn't built, and `src.trades` is unchanged.",
    "",
    f"Units: {b['team_seasons']} team-seasons, {b['keepers']} actual keepers. Players kept: rule {b['players_kept']['rule']}, "
    f"v2 {b['players_kept']['v2']}, actual {b['players_kept']['actual']}. The rule chose the same set as the team in "
    f"{b['rule_same_set_as_actual']} team-seasons and the same set as v2 in {b['rule_same_set_as_v2']}. "
    f"2026 uses Weeks 1–{b['realized_2026_weeks']}, scaled to 17.",
    "",
    f"Pooled realized surplus: rule {tot['rule']:+.1f}, actual {tot['actual']:+.1f}, v2 {tot['v2']:+.1f}.",
    "",
    "| Comparison (all 3 seasons) | Pooled total | 95% interval | By season | Better / worse / same |",
    "|---|---|---|---|---|",
    cmp("actual", b["rule_vs_actual"]),
    cmp("v2", b["rule_vs_v2"]),
    "",
    "2024–2025 only (complete seasons; reported, doesn't decide):",
    "",
    "| Comparison | Pooled total | 95% interval | By season | Better / worse / same |",
    "|---|---|---|---|---|",
    cmp("actual", b["complete_seasons_only"]["actual"]),
    cmp("v2", b["complete_seasons_only"]["v2"]),
    "",
    "### Future-keeper targets",
    "",
    f"{t['eligible_skill']} eligible rival skill players ({t['rival_players']} rival roster rows; "
    f"{t['listed_in_dynasty']} listed in the {t['dynasty_scrape']} dynasty ranks). Fit pairs {t['fit_pairs']}, "
    f"slot picks {t['slot_picks']}.",
    "",
    f"Young-player bias (aged 24 or younger minus older, forward residuals {t['young_bias']['seasons'][0]}–"
    f"{t['young_bias']['seasons'][-1]}, {t['young_bias']['young_rows']} young and {t['young_bias']['older_rows']} older rows): "
    f"{t['young_bias']['value']:+.1f} points (interval {t['young_bias']['ci'][0]:+.1f} to {t['young_bias']['ci'][1]:+.1f}). "
    "Residual rows are resampled within age group, so every draw has both groups.",
    "",
    f"Targets (2.5th percentile of S above 0): {t['targets']}. The interval covers the estimate of the expected "
    "surplus, not one player's season, which varies far more.",
    "",
    "| Player | Team | Pos | Cost round | Dynasty rank | Age 2027 | S | Interval |",
    "|---|---|---|---|---|---|---|---|",
] + [f"| {r['player']} | {r['team_id']} | {r['pos']} | {r['cost_round']}{'' if r['drafted_2026'] else ' (undrafted)'} | "
     f"{r['pos']}{int(r['pos_rank'])} | {int(r['age_2027'])} | {r['S']:+.1f} | {r['lo']:+.1f} to {r['hi']:+.1f} |"
     for r in t["target_rows"]]
text = DOC.read_text()
new = re.sub(r"<!-- results:start -->.*<!-- results:end -->",
             "<!-- results:start -->\n" + "\n".join(lines) + "\n<!-- results:end -->", text, flags=re.S)
DOC.write_text(new)
print("\n".join(lines))
