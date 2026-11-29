# Plans and reviews

This file indexes every plan in this repo and records the independent reviews of Nov 28, 2026. For each finding it gives the severity and what was done about it. Each plan's own doc holds its registered pass rules and generated results.

## Plans

- [news_plan.md](news_plan.md): how news enters each weekly decision, what league timing data shows, and a five-step plan for a news layer (Nov 29).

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
| 1 | Chance to play: Doubtful players got about 0.45; 0.6% played. The model is blind before game statuses post. | High | Fixed: Doubtful is capped at 0.01 and Out at 0, with a test. The ranges warn when no report exists yet. Questionable recalibration (#1) improved Brier in 4 of 4 seasons but missed its calibration bar; Nick adopted it anyway, and it's live (labeled in review 5). |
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

## Review 5: framework review and red team (Nov 28, 2026)

Two independent agents: a code and methods review, and a red team that followed the weekly prompt as a live run. Calendar correction from the red team: Tuesday Dec 1 is the Week 13 run, and the semifinal is Weeks 14–15.

| # | Finding | Source | Severity | Status |
|---|---|---|---|---|
| 1 | Trade search counted Out players (Purdy, Walker) as healthy for four weeks; with them at 0, the top six Week 13 trades were worth −0.2 to −4.5, not +15.6 to +18.9 | Both | High | Fixed: Out, Doubtful, IR, and suspended players count as 0; `--case` adds injury cases, and a trade must pass in every one (`min_gain`). Test first (`test_review5`). |
| 2 | `keeper_change` hid the loss of Emmett Johnson, the only player the #8 rule keeps | Both | High | Fixed: `gives_keeper` flags a trade that gives a player `keepers_v2.json` keeps; the prompt says not to offer those |
| 3 | Questionable recalibration is live, but three docs said it wasn't adopted or called it validated | Review | High | Fixed: labeled "adopted by Nick despite missing its calibration bar" in improvements.md (generator), this file, and the weekly prompt |
| 4 | Chance to play counted unplayed games as missed when the target was past the next week (Pollard 0.92, 0.55, 0.35 for Weeks 12–14) | Red team | High | Fixed: `gap` counts completed weeks only, and `features_for` stops unless the target is the last completed week plus one. Test first |
| 5 | Trade noise scaled by √weeks, though one projection is reused every week | Review | Medium | Fixed: scales by weeks |
| 6 | "78–81% coverage for league starters" excluded the fringe tier (a quarter of starters); two-game ranges are pooled and ignore `p_play`; Week 14+ coverage 0.74 | Both | Medium | Labeled in improvements.md and the prompt. Fitting playoff-week quantiles and multiplying the two-game range by `p_play` are open |
| 7 | The 3-point D/ST rule leaves points: gaps of 2–3 points gain about +3.7 on average (66% pick the better unit) | Red team | Medium | Open: a new rule (expected gain over the two-week matchup) needs Nick's approval to register |
| 8 | Rival D/ST advice had rolling waivers backwards | Red team | Medium | Fixed in the prompt |
| 9 | Trades were listed as a Moneyball edge with no evidence of league mispricing (no trades in the export) | Red team | Medium | Fixed: moved to judgment in moneyball.md |
| 10 | `is_tie` measures refit wobble, not outcome spread; it labels 11% of pairs ties, and the higher projection wins only 55% of 1–2 point gaps | Red team | Medium-low | Labeled in the prompt; it drives no decision. Correlated-refit concern not measured |
| 11 | #1 evaluation and live fit dropped 2022 Questionable rows (414) in a de-duplication | Both | Number only | Open: verdict unchanged (Brier better 4 of 4, still fails calibration) |
| 12 | `as_of` can't find RotoWire snapshots (different directory), raises on times without a zone, and same-minute snapshots overwrite | Review | Number only | Open; must be fixed before any snapshot backtest |
| 13 | An empty D/ST week counts as two changes in profiles (team 8's whole 0.125) | Review | Cosmetic | Open; corrected mean 0.43, still stable |
| 14 | Profiles are underpowered (a true 0.3 correlation passes 43% of the time) | Red team | Low | Noted; no decision rests on it this month |
| 15 | `roster.yaml` has no status field, so the insurance board treats Purdy as the starter; edge item 1 said "by projection" | Red team | Low | Item 1 now says the ESPN order. Status field in `roster.yaml` open |
| 16 | Small #3 and #6 notes (142 of 143 rows, Week 1 margin carried, tier ranking population) | Review | Cosmetic | Open |

Checked and held: no evaluation trains on the season it scores; the live Questionable model isn't biased against its walk-forward version (both agents simulated it); both results sections regenerate exactly; the top trade's numbers recompute; 190 tests passed before the fixes and 197 after.

Week 13 trade search rerun with the fixes (`outputs/playoffs/2026/trade_search_live_wk13_review5.csv`; cases: as listed, Walker back with Johnson at ESPN's 6.08, Purdy back): 239 trades pass in every case, none gives away Johnson. Top: Breece Hall and Matthew Golden to team 5 for Bijan Robinson (+12.5 in every case; team 5 +2.0 by our projections, not checked on ESPN's).

## Red team review (Nov 28, 2026)

Run with the `red-team-review` skill after review 5. Report, findings RT-17 to RT-30, and fix status: [reviews/red-team/2026-11-28-framework.md](../reviews/red-team/2026-11-28-framework.md). Review 5's rows #1–#16 are RT-01 to RT-16 there. Rules that came out of it are in [REVIEW.md](../REVIEW.md).

## Gap review (Nov 28, 2026)

Report, findings RT-31 to RT-59, the ranked edge plan, and fix status: [reviews/red-team/2026-11-28-gaps.md](../reviews/red-team/2026-11-28-gaps.md). Plan items 1–8 built; rules #12 and #13 passed and are live, #14 failed; the keeper-set rule (item 9) waits for a registered test before July.

## Build round (Nov 28, 2026, evening)

Six workstreams, each with its rule registered in `docs/rules/` before it ran, tests committed before code, and results written by script.

| Item | Rule file | Result | Live change |
|---|---|---|---|
| Wire-pickup model retest (E3 pooled) | `e3_pooled.md` | Pass: +0.43 per pick per week (+0.13 to +0.75), 48 clusters; playoff window alone +0.50 (−0.07 to +1.07) | Board ranks free agents by `wire_ppg`; roster keeps `shrunk_ppg` |
| Playoff-week ranges v2 | `playoff_ranges_v2.md` | Fail: 0.757 against 0.77 | None |
| Vacated targets for WR/TE (RT-55) | `vacated_targets.md` | Fail by +0.0002 on the interval (power about 48%) | None; re-register with 2027 rows |
| Lock advice for every slot; opponent holes | `edge_tools.md` | Deterministic, fixture-tested; fixed a name-suffix join that dropped Kyle Pitts | Checklist items 1 and 4 |
| Keeper-set rule (RT-40) | `keeper_set.md` | Fail against actual keepers and v2 (test is underpowered) | None; v2 flags stay. 2027 targets listed |
| D7 v2 bench picks (RT-43) | `d7_v2.md` | Fail: beat Nick in 1 of 3 drafts (−13.8 total), beat D7 in 3 of 3 | None |
| Rival keeper forecast (RT-44) | `keeper_forecast.md` | Pass: 58 of 80 keepers against 43; count model recall 66%, precision 64% | `rival_keepers_2027.csv` |
| Rookie offset in D4 (RT-46) | `rookie_offset.md` | Pass: 3 of 4 seasons, offset 8.5 picks | Live in `assist` once the 2027 class is in the ID map |
| Second undrafted keeper costs Round 14 (RT-47) | (deterministic) | Fixed in `keepers()` and the forecast | `keeper_option_values` and `keepers_v2` still charge Round 15 (open) |
| Slot order (RT-48) | (script) | Correlations −0.18 to −0.33, p = 0.14 | `docs/draft_model.md` fixed |
| Decision grader (RT-50, RT-59) | `decision_grades.md` | Team 7: −1.42 points a week against ESPN's order (−3.17 to +0.21), losses from RB, QB, and FLEX choices; TE departures gained | `src/grade.py`, prompt step 7 |
| Untested rules (RT-59) | `untested_rules.md` | P_FLAG 0.85 kept; insurance order not shown better (4% power); Wednesday DNP not testable | None |
| League history | — | 2026 transactions through Week 12 (458 rows, totals match ESPN); waiver order: team 7 #2 behind team 11 | `waiver_order_2026_wk13.csv` |

Still open: Round 14 in `keeper_option_values` and `keepers_v2`; free-agent weekly projections for the opponent block check; a daily practice-report source; the stale round-3 E3 result files (superseded by `e3_pooled`); props (needs Nick's Odds API key); the repeat-keeper rule (commissioner); RotoWire and trending tests after Week 17.

## Open issues worked on Nov 28

- **Replication panel bug:** fixed. Both panels were rebuilt, and the replications were rerun.
- **RotoWire pregame check:** a pregame Week 13 snapshot was saved on Nov 28 (`data/external/sleeper_snapshots/`). The comparison runs Monday with `python -m src.sleeper_snapshot compare --season 2026 --week 13`. The rule was registered in `src/sleeper_snapshot.py` before the first comparison.
- **K and D/ST draft timing:** D8 ran. There's no gain from drafting them before Round 14.
- **Live draft page:** built and published.
