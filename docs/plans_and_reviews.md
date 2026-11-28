# Plans and reviews

This file indexes every plan in this repo and records the independent reviews of Nov 28, 2026. For each finding it gives the severity and what was done about it. Each plan's own doc holds its registered pass rules and generated results.

## Plans

- [edge_gaps_plan.md](edge_gaps_plan.md): ten untested gaps ranked by the decision they change (Nov 28). System overview in the [README](../README.md#system-overview).

| Plan | What it covers | Status |
|---|---|---|
| [playoff_plan_2026.md](playoff_plan_2026.md) | 2026 playoff approach: waiver board, insurance, D/ST streaming | In use, Weeks 13–17 |
| [playoff_weekly_prompt.md](playoff_weekly_prompt.md) | The weekly run prompt for playoff weeks | In use; updated Nov 28 after the red-team review |
| [experiments_points_prediction.md](experiments_points_prediction.md) | Weekly points model: rounds 1 and 2 | Done; picked `hgb_all_vegas` |
| [experiments_round3.md](experiments_round3.md) | Round 3: blend, chance to play, vacated carries, ranges | Done; adopted `hgb_all_vegas_rbv` |
| [streamers.md](streamers.md) | K and D/ST streaming | Done; Vegas for D/ST |
| [edge_research.md](edge_research.md) | What top researchers do, and tests X1–X4, T1, S1/S2, G1 | Done; no model change |
| [draft_model.md](draft_model.md) | 2027 draft system, D1–D8, and keepers | Built; refresh in July 2027 |
| [system_map.md](system_map.md) | What is built, and which tool drives each live decision | Current |
| [gaps_research.md](gaps_research.md) | What published research uses that this system does not | Current |
| [improvements.md](improvements.md) | Ranked improvements with pass rules, and their results | Done Nov 28 (#10 waits on an API key) |
| [moneyball.md](moneyball.md) | Where this league misprices value, and how to exploit it | Current |
| [source_mining_plan.md](source_mining_plan.md) | Ranked plan for new data sources, by the league mispricing each targets | Plan |
| [next_season_system.md](next_season_system.md) | 2027 system design | Plan |
| [comparison_protocol.md](comparison_protocol.md) | Three-arm comparison (retired in favor of historical replay) | Retired |

The live draft page is `draft_page/index.html`, also published as a private claude.ai artifact.

## Review 1: edge experiments (code and methods)

An independent reviewer that hadn't seen the drafting read the code, data, and registered rules. It found no leakage and no decision flips.

| Finding | Severity | Status |
|---|---|---|
| RotoWire (Sleeper) QB projections skipped −2 per interception | Changes a number | Fixed: rescored from Sleeper's stats. RotoWire is now the best single source; S1 no longer passes. |
| "Every X4 flip came from K and D/ST" was false (2 of 3) | Changes a number | Fixed: the counts are computed by the results script |
| X4 scored a blocked K or D/ST as 0 | Changes a number | Fixed: a sensitivity line with a replacement-level start gives 1 of 9 |
| X2 counted only targets inside the 10 | Changes a number | Fixed: every target counts. X2 still fails. |
| "Ours" in S1/X3 was `hgb_all_vegas`, not the registered `hgb_all_vegas_rbv` | Changes a number | Fixed |
| S2 adoption also required S1 to pass | Cosmetic | Fixed |
| T1 pooled positions and used different rows without saying so | Cosmetic | Fixed: disclosed |
| The X1 replication counted 2014, which can't differ | Cosmetic | Fixed: disclosed |

## Review 2: draft model (code and methods)

| Finding | Severity | Status |
|---|---|---|
| Replays drafted players that other teams had already kept | Changes a decision | Fixed: keepers are off the pool from the start. An assertion now stops any replay that drafts an unavailable player. |
| 70 ranked players who played were scored as 0 (panel name-join failure) | Changes a decision | Fixed: season totals come from nflverse weekly stats, and a 1% coverage gate stops the run |
| The D4 test pool kept later-round keepers | Changes a decision | Fixed. The league-fit simulator now wins 3 of 4 seasons. |
| VONA's next-best counted the candidate himself | Changes a number | Fixed, with a test |
| Keeper windows differed between D6 and D7 | Changes a number | Fixed: one replay function for both |
| Comparison unfair to Nick (Deebo scored 0; position "XX") | Changes a decision | Fixed. Nick's actual picks now beat the assistant, 4,498 against 4,366. |
| Two prose claims unsupported | Cosmetic | Fixed |
| The test runner stopped before the last class | Cosmetic | Fixed |

## Review 3: claims against populations

28 findings: 7 changed a decision, 2 changed a number, and 19 were wording. The decision-level ones were the X4 narrowing to K and D/ST (now a judgment call limited to D/ST), the conflict with the never-spend-priority-on-a-kicker rule (resolved), keeper noise (now stated), the D7 rerun disclosure, and the unreported K/DST round check (now D8). Every results section now names its population, and causal lines are hedged.

## Side finding: the weekly panel

The shared panel dropped players whose stats name carried a suffix (Jr., Sr., II, III) or a nickname (Gabe/Gabriel Davis, Kenny/Kenneth Gainwell). That was 567 player-weeks in 2022–2026 from suffixes alone, plus about 1% more from nicknames.

- **Fix:** `join_key` strips suffixes, a last-name fallback inside the same team and week handles nicknames, and a coverage gate stops the build if more than 1% of a season's fantasy points go unmatched.
- **Result:** both panels now match 99.8–100% of stat rows.
- **Reruns:** the default projection and all lab comparisons were rerun on the fixed panels.

## Review 4: red team (false positives and false negatives)

| # | Weak point | Severity | Status |
|---|---|---|---|
| 1 | Chance to play: Doubtful players got about 0.45; 0.6% played. The model is blind before game statuses post. | High | Fixed: Doubtful is capped at 0.01 and Out at 0, with a test. The ranges warn when no report exists yet. Questionable recalibration (#1) improved Brier in 4 of 4 seasons but missed its calibration bar, so it isn't adopted. |
| 2 | 80% ranges cover only 51–63% for startable players | High | Fixed (#2): tier-aware ranges cover 78–81% for league starters. |
| 3 | The ours+ESPN blend picks the better player 50% of the time on close calls | High | Fixed: ESPN orders lineups, close calls included. The blend no longer overrides ESPN. |
| 4 | The `hgb_all_vegas_rbv` "win" mixed two panel versions; overall it's a null | Medium | Re-scored (#3): not established (2 of 4 seasons). The checklist no longer cites E6. |
| 5 | Refit noise moves projections more than the 1-point tie threshold | Medium | Done (#9): bagged spread and `is_tie` |
| 6 | Timing: closing Vegas lines and final injury reports in training | Medium | Started (#5): weekly run-time snapshots from Week 14; backtests can use them once a season accumulates |
| 7 | D/ST gaps of 1 point or less are coin flips | Medium | Fixed: a D/ST move needs a Vegas gap of 3 points or more, with a test |
| 8 | Keeper surpluses are within noise | Medium | Done (#8): monotone curve from 416 picks, P(surplus > 0) per keeper |
| 9 | Many comparisons; the core winners hold under a week-block bootstrap | Low | No action |
| 10 | Several "no effect" findings can't rule out a real effect | Low | Disclosed: minimum detectable effects |
| 11 | Stale docs and outputs | Low | Fixed in this pass |

## Open issues worked on Nov 28

- **Replication panel bug:** fixed. Both panels were rebuilt, and the replications were rerun.
- **RotoWire pregame check:** a pregame Week 13 snapshot was saved on Nov 28 (`data/external/sleeper_snapshots/`). The comparison runs Monday with `python -m src.sleeper_snapshot compare --season 2026 --week 13`. The rule was registered in `src/sleeper_snapshot.py` before the first comparison.
- **K and D/ST draft timing:** D8 ran. There's no gain from drafting them before Round 14.
- **Live draft page:** built and published.
