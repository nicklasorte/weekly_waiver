# Red team review: game-importance model and ten impact measures

- **Date:** 2026-12-07
- **Target:** weekly_waiver@2b5da25, `playoff_race/importance/` (IMPACT_METRICS.md, impact_metrics.py, important_games.py, README.md)
- **Reviewer:** independent agent (fresh context, given the target, sources, and pass conditions only). Same model family as the drafter.
- **Verdict:** ship with fixes
- **Prior review:** none for this target (reviews/red-team/2026-12-06-live13.md covers live13)

## Summary

The pipeline reproduces byte for byte and the data plumbing matches ESPN, but the headline "most important game" is a statistical tie: the top three M1 games sit within 1.7 points, and a different seed (6) or shrinkage weight (K = 12) changes #1. The doc also misstates one count, M10 rewards reshuffles among eliminated teams, and nothing tests these scripts.

## Findings

### RT-01: The M1 #1 game is a three-way tie (major) — CONFIRMED
- **Location:** IMPACT_METRICS.md results table and "What the comparison shows" item 1; README.md; fig28 headline.
- **Evidence:** seed 13: Fearsome/Hounds 64.7, Mahomes/Zorpwave 63.2, Mahomes wk10 63.0; seed-to-seed spread up to 1.0. Re-ran `important_games.py --seed 6`: Mahomes wk10 63.4, Mahomes/Zorpwave 63.3, Fearsome/Hounds 63.3. Reviewer: K = 12 puts Mahomes/Zorpwave first (65.8 vs 62.2).
- **Failure scenario:** the group is told one game was "the" biggest when a rerun would name another.
- **Suggested fix:** present the top three as tied; show a seed range; reword fig28's headline.

### RT-02: "Two games fall just under 2" should be 13 (major) — CONFIRMED
- **Location:** IMPACT_METRICS.md:47.
- **Evidence:** `(m1/m6 < 2).sum()` on impact_metrics_2026.csv = 13. The math claim (M1 ≥ 2×M6 before rounding) holds; minimum unrounded ratio 1.99999999999995 (reviewer).
- **Suggested fix:** change the count.

### RT-03: M10 counts reshuffles among eliminated teams (major) — CONFIRMED
- **Location:** impact_metrics.py `seed=(rk + 1).mean(0)`; IMPACT_METRICS.md M10 row ("Seeds set semifinal matchups").
- **Evidence:** Pro Bowlers vs Anton's Haircut (Week 13, both eliminated, M1 = 0.0) scores M10 = 2.56. Reviewer: capping seeds at 5 moves the M10 top game from Mahomes wk10 to Fearsome/Hounds wk13; Spearman between the two versions 0.28.
- **Suggested fix:** count only seeds 1–4 (5 = out), or rename M10 "whole-table reshuffle."

### RT-04: Week 13 has a second open game (minor) — CONFIRMED
- **Location:** README.md "Week 13 status."
- **Evidence:** matchup 74: Pro Bowlers 86.08 + Javonte Williams (proj 13.73) vs Anton's Haircut 94.44, no one left. ESPN 47%/53% at 01:23Z. No playoff effect (M1 0.0, M8 0) but it feeds M10.
- **Suggested fix:** name it as open.

### RT-05: The 81% Interns win probability has no committed source (minor) — CONFIRMED
- **Location:** README.md, IMPACT_METRICS.md, impact_metrics.py docstring, fig_team_paths.py `P_INTERNS`, fig33.
- **Evidence:** not in espn_schedule_2026_pull.json; latest committed snapshot shows 65% (01:23Z). The 81% came from a 6:24 AM ET browser read that wasn't saved.
- **Suggested fix:** save that read (or re-pull) into the repo and cite it.

### RT-06: M8/M9 results stated as if the Interns already won (minor) — CONFIRMED
- **Location:** IMPACT_METRICS.md "What the comparison shows" item 6.
- **Evidence:** flip_changes_field_2026.csv: 24 field-changing flips if the Interns win, 29 if Grim Keeper wins; the closest call becomes Wk 4 Tails vs Hounds by 1.24.
- **Suggested fix:** give both scenarios.

### RT-07: The two scripts duplicate the simulation (minor) — CONFIRMED (reviewer mutants d, e)
- **Location:** impact_metrics.py week loop and `mu` line; IMPACT_METRICS.md says it "shares the simulation."
- **Evidence:** dropping K or shifting the week loop in important_games.py left impact_metrics_2026.csv byte-identical.
- **Suggested fix:** one shared simulation function.

### RT-08: No tests cover these scripts (minor) — CONFIRMED
- **Evidence:** 0 of 8 mutants caught by tests/; README checks caught 2 of 8. A regression test against the committed summary would catch 7 of 8.
- **Suggested fix:** add tests (seeding, odds sum to 4, M1 ≥ 2×M6, summary regression, Week 13 provisional scores).

### RT-09: Doc wording differs from code (minor) — CONFIRMED
- M7: in upsets the code swaps the two expectations; doc says "both teams at their expected score." Alternatives give the same top two (reviewer).
- important_games.py:148 comment says pending outcomes use "ESPN's numbers"; code uses the season model.
- IMPACT_METRICS.md:3 "each crowns a different game": 10 measures crown 5 games.
- README "24 to 29 of the 78 games": 77 are eligible.
- "22 of 77" add uncertainty holds at seed 13 only (21 at seed 99).
- The M9 1/n floor never activates; early-week M9 rests on 128–600 matching sims.
- Tables use "pts" for both odds points and fantasy points.

## Load-bearing assumption (not tested)

Fixing a game's actual score updates points for but not team strength, so blowouts score high on M1 mostly through the points-for tiebreak (Mahomes wk10: M1 63.0, M7 41.7). A strength-updating model would weight them differently; the doc doesn't say so.

## Checks run

| Check | Result |
|---|---|
| P1 fresh clone reproduces committed CSVs (seed 13) | Pass, 8 of 8 files identical |
| P2 doc numbers match CSVs | Fail on one count (RT-02); 81% unverifiable (RT-05) |
| P3 code matches definitions | Pass with caveats (RT-03, RT-09) |
| P4 rank-agreement claims | Pass except RT-02 |
| P5 top game per measure, seeds 99 and 1–6, K 2 and 12 | M1 #1 changes (RT-01); all others stable at seed 99 |
| P6 matchups vs raw JSON, standings vs ESPN | Pass |
| P7 mutation check | 0 of 8 caught by tests (RT-08) |
| Refutation pass (drafter re-ran seed 6, the <2 count, matchup 74 M10, comment text) | RT-01, -02, -03, -04, -09 reproduced |

## Not run

- A strength-updating model (would test the load-bearing assumption).
- Whether sched.json weeks 1–14 for 2023–2025 are all regular season.
- Reviewer calibration with planted errors (skipped: low-stakes target).

## Refuted

0 candidate findings dropped.

This is a fantasy-league analysis, but the same-model caveat stands: a human should read the doc before it goes to the group.

## Fix status (2026-12-07, after review)

| ID | Status | Evidence |
|---|---|---|
| RT-01 | Fixed | `stability.py` sweeps 8 seeds and K = 2, 12 → `impact_seed_range_2026.csv`; three games flagged `tied_for_first`. Doc, README, and fig28 present a three-way tie. Test `test_top_game_tie_is_reported`. |
| RT-02 | Fixed | Doc now cites the rounded-CSV count (12 after the rerun; was 13 in the reviewed run). Test `test_m1_at_least_twice_m6`. |
| RT-03 | Fixed | M10 caps seeds at 5 (seeds 5–12 = out). Matchup 74 now scores 0.0; M10 top game is Fearsome over Hounds (1.57); Spearman vs M1 0.89. Test `test_m10_ignores_eliminated_teams`. |
| RT-04 | Fixed | README and doc name Pro Bowlers vs Anton's Haircut as open. |
| RT-05 | Fixed | `espn_winprob_2026-12-07T1124Z.json` holds the 6:24 AM ESPN read; fig33 and fig_team_paths load it. Test `test_interns_win_prob_has_a_committed_source`. |
| RT-06 | Fixed | M8 computed for both Monday results (24 games / 6.46 pts if the Interns win; 29 / 1.24 if Grim Keeper wins). Test `test_closest_call_given_for_both_monday_results`. |
| RT-07 | Fixed | `sim_core.simulate_week` used by both scripts; playoff draws seeded from (seed, week) so the season stream is shared. Base-model outputs byte-identical after the refactor. Test `test_both_scripts_share_one_simulation`. |
| RT-08 | Fixed | `tests/test_importance.py`, 12 tests (written before the fixes; 5 failed first). Mutation check: 8 of 8 mutants caught (K = 0, top-5 seeding, flipped fix_score result, uncapped M10, Week 13 projections dropped, M3 missing factor 2, shrinkage denominator off by one, playoff seed shift). |
| RT-09 | Fixed | M7 wording, pending-game comment, "five different games," 77 games, seed-specific M4 count, M9 floor note, "odds points" units, strength-update limit, provisional marks on Week 13. |

Not fixed here: `tests/test_live13.py` has 2 failures from the Sunday 8:23 PM snapshot (Interns team projection 10 points off, the D/ST issue flagged that night; one stat correction for Tyler Allgeier). They predate this review and are outside its target.
