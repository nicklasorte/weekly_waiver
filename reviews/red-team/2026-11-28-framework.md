# Red team review: weekly_waiver framework

- **Date:** 2026-11-28
- **Target:** `weekly_waiver@3cae8c8` (after the review 5 fixes)
- **Reviewer:** two independent agents. Agent A ran the code and a mutation check. Agent B covered decisions, numbers, and the prior findings. Both are the same model family as the drafter.
- **Verdict:** ship with fixes. Don't send the top trade, and don't run the Dec 1 claims, until RT-17, RT-18, and RT-19 are fixed.
- **Prior review:** `docs/plans_and_reviews.md`, review 5. Its rows #1–#16 are numbered RT-01 to RT-16 here.

## Summary

The most serious problem is the top trade: Breece Hall and Matthew Golden to team 5 for Bijan Robinson. It clears its bar only because our model projects Golden at 10.49, while ESPN has him at 13.62 to 15.16. With Golden at ESPN's Week 12 value, our gain falls from +12.5 to 0.

The second problem is the chance-to-play numbers. Any run made during a week that's partly played gives every player a missed game that never happened. Pollard drops from 0.92 to 0.55, and Cousins from 0.96 to 0.39. Run on Dec 1 with stale data, that misdirects the insurance board and the claims.

The keeper flag also misses Golden, who sits 0.005 below the cutoff that flags Johnson.

## Prior findings

| ID | Finding | Status | Evidence |
|---|---|---|---|
| RT-01 | Trades counted Out players as healthy | Fixed | `src/trades.py:23-31`; review 5 tests pass; the CSV reproduces exactly (agent A, 918 s) |
| RT-02 | `keeper_change` hid the loss of Johnson | Fixed for Johnson; Golden missed | `gives_keeper` works; see RT-19 |
| RT-03 | Questionable model mislabeled | Fixed | `docs/improvements.md:54`, `src/availability.py`, prompt step 3 |
| RT-04 | Unplayed games counted as missed | Regressed | Guard uses any final score; data uses full weeks. See RT-18 |
| RT-05 | Trade noise scaled by √weeks | Fixed | `trades.py:77`; mutant T3 caught |
| RT-06 | Coverage labels; two-game range | Labeled, but the published numbers are wrong | See RT-24; the two-game range times `p_play` is still open |
| RT-07 | 3-point D/ST rule leaves points | Open | Gaps of 2–3: better unit 63%, +3.5 points (765 pairs); prompt still says "coin flip" |
| RT-08 | Rival waiver advice backwards | Fixed | Prompt step 4; can't be applied (RT-23) |
| RT-09 | Trades listed as a proven edge | Fixed | `moneyball.md:15`; a contradiction remains (RT-28) |
| RT-10 | `is_tie` misread | Labeled in prompt; README contradicts it | RT-27 |
| RT-11 | 2022 Questionable rows dropped | Open | `q_calib.py:102,113` |
| RT-12 | `as_of` snapshot bugs | Open | `as_of('lines',2026,14,'2026-11-29T00:00')` raises `TypeError` |
| RT-13 | Empty D/ST week counts as two changes | Open | `profiles.py:63` |
| RT-14 | Profiles underpowered | Noted | No change |
| RT-15 | `roster.yaml` has no status field | Partly fixed | Edge item 1 now says ESPN order; no status field yet |
| RT-16 | Small count notes | Open | `improvements.md:11` says 143 rows, line 56 says 142 |

## Findings

### RT-17: The top trade depends on our low Golden projection (critical) — CONFIRMED

- **Location:** `outputs/playoffs/2026/trade_search_live_wk13_review5.csv` row 1; `docs/plans_and_reviews.md` review 5.
- **Evidence:** The roster file has Golden at 10.49. ESPN has him at 13.62 for Week 12 and 15.16 for Week 13 (`espn_proj_2026_wk12.csv`, `espn_proj_2026_wk13.csv`), and his 2026 average is 14.69. With only Golden at ESPN's Week 12 value, our gain is −0.01 against a noise bar of 5.0. With ESPN values for our whole roster, it's +5.9. With Bijan at 16 instead of 18.65, it's +1.9.
  - "+12.5 in every case" carries no weight here, because no injury case touches the players traded.
  - Team 5's side can't be checked on ESPN's numbers. With Golden at ESPN's value, team 5's gain becomes +14.5.
- **Failure scenario:** Nick sends a 2-for-1 that's roughly even on ESPN's numbers and gives away two keeper candidates.
- **Suggested fix:** Score both sides of a trade on our projections and on ESPN's. List a trade only if both views clear the noise bar.
- **Failing test:** none. This is a data and method finding.

### RT-18: Chance to play counts a missed game that never happened (critical) — CONFIRMED

- **Location:** `src/availability.py:52-58`, compared with `src/points_lab.py:147-152,165-166`.
- **Evidence:** The guard treats a week as done once any of its games has a final score. Today that's Week 12, with 5 of 16 games final. `build_frame` keeps a week only after its last game is played, so the data stops at Week 11. Targeting Week 13 gives all 294 players a gap of 1, including the 91 whose teams already played Week 12. Changes in `play_probability` from Week 12 to Week 13:

  | Player | Week 12 | Week 13 |
  |---|---|---|
  | Pollard | 0.92 | 0.55 |
  | Emmett Johnson | 0.99 | 0.55 |
  | Cousins | 0.96 | 0.39 |

  Across 250 players, the mean is 0.53, against 0.87 with the correct gap. Prompt step 1's `make data` skips files already on disk (`fetch.py:201`), so a Dec 1 run can be stuck on Nov 27 data.
  - The `w <= last` clause added in review 5 never changes anything (mutant A2 is equivalent).
- **Failure scenario:** The whole roster is flagged under 0.85 and the insurance board is reordered. Dec 1 claims then go to the wrong players.
- **Suggested fix:** Set `last` to the smaller of the last week with every game final and the frame's latest week, using `last_complete_week` in both places. Change step 1 to `FORCE=1 make data`.
- **Failing test:** `/tmp/rtA/tests_rt/test_redteam.py` `GamesAheadOfFrame`, 2 tests, `AssertionError: 1 != 0`.

### RT-19: The keeper flag misses Golden, and keeper value counts one keeper (critical) — CONFIRMED

- **Location:** `outputs/draft/keepers_v2.json`; `src/trades.py:35`.
- **Evidence:** Golden's P(surplus) is 0.6953 against the 0.70 cutoff; Johnson's is 0.7188. Their surpluses are 34.4 and 35.0. The uncertainty is about ±0.03, so Johnson, Golden, Mayer (0.69), Hall (0.67), and Purdy (0.66) are all within two standard errors of the cutoff. `keeper_change` is 0.0 for Hall and Golden because it counts only the best option value (Purdy, 51.8). Team 7 kept 3 players in 2026 (`drafts.csv`).
- **Failure scenario:** The top trade gives away two near-cutoff keepers and shows no keeper cost.
- **Suggested fix:** Flag every player within two standard errors of the cutoff. Value the best two or three keepers, net of their round costs.

### RT-20: A bye reads as an injury on the insurance board (major) — CONFIRMED

- **Location:** `src/availability.py:125`; `src/playoffs.py:522`.
- **Evidence:** The Week 13 byes are BAL, IND, LV, and NYJ, so Hall and Mayer get 0 to play. Their risk-weighted loss then equals their full loss, and edge item 1 lists them as "might sit".
- **Failure scenario:** The prompt's "insure the top of that list first" points at a bye.
- **Suggested fix:** Use the next week each team plays.

### RT-21: The checklist suggests a Week 13 claim that doesn't matter (major) — CONFIRMED

- **Evidence:** Team 7 is 10–1 and the next best teams are 7–4 (`teams.csv`), so the #1 seed is clinched. Checklist item 2 for Week 13 says the Bills D/ST (+4.5) is "worth a move", but the Bills are on waivers (`free_agents_k_dst_2026_wk12.csv`).
- **Failure scenario:** A won claim on rolling waivers sends team 7 to the back of the order before the semifinal claims.
- **Suggested fix:** Add a "does this week matter" check, and price the waiver spot (edge gaps plan, gap 5).

### RT-22: The trade search ignores playoff byes (major) — CONFIRMED

- **Location:** `src/trades.py:78`.
- **Evidence:** The Week 14 byes are ARI and DAL. 46 of the 239 listed trades involve a Week 14 bye player, and only 15 still pass with those players at 0 for Week 14. For example, Collins and Rice for Pickens goes from +9.3 to −2.8. The top 18 trades aren't affected.
- **Suggested fix:** Sum lineup points week by week, with a bye column.
- **Failing test:** `ByeWeek`; the hand-worked value is +2.0, and the search returns 12.0.

### RT-23: Lineup locks before Sunday aren't covered (major) — CONFIRMED

- **Evidence:** In Week 14, Cousins and Hockenson play Thursday Dec 10. If Purdy is back, the Cousins-or-Purdy call has to be made before Purdy's status posts. Other early games: Purdy on Thursday in Week 15; Collins on Thursday and Golden on Friday in Week 16; Chase on Thursday in Week 17. The prompt and `moneyball.md:9` say to set the lineup "after Saturday-night news". Gap 2 of the edge gaps plan covers only Weeks 15–16.
- **Suggested fix:** Add a table of lock times for our starters and their backups to prompt step 5.

### RT-24: The range-coverage numbers come from misaligned rows (major) — CONFIRMED

- **Location:** `scripts/improve2_ranges.py:19`.
- **Evidence:** The join pairs started players with the wrong season and week, so only 2,500 of the 4,187 "started" rows are real starts. The buggy join reproduces the published 0.777, 0.814, 0.797, and 0.792 exactly. Corrected values are QB 0.805, RB 0.782, TE 0.772, and WR 0.793. Fringe coverage is 0.54–0.58, the fringe tier is 19% of starters, and Week 14+ coverage is 0.71. The pass verdict survives.
- **Suggested fix:** Align the keys and regenerate the results section.

### RT-25: The rival waiver rule can't be applied (major) — CONFIRMED

- **Evidence:** No file holds the current waiver order, and the 2026 transactions export stops at Week 4. Nothing in the procedure covers the semifinal opponent's lineup, injuries, or D/ST.
- **Suggested fix:** Add the waiver order and the opponent's roster to the step 1 data pull.

### RT-26: The new tests miss most mutations (major) — CONFIRMED

- **Evidence:** 5 of 20 mutants were caught. Missed mutants include dropping SUSPENSION, removing case-folding, checking the partner in the base case only, the RB cap on either side, `>` to `>=` on the noise bar, a guard set to `last + 2`, and dropping the REG filter. The full table is in Checks run.
- **Suggested fix:** Add a test for each missed mutant, with a value worked out by hand.

### RT-27: A `--case` name that matches no player is ignored (major) — CONFIRMED

- **Location:** `src/trades.py:59-60`.
- **Evidence:** `--case "W3=30"` runs with no warning, and the trade still shows as passing every case.
- **Suggested fix:** Raise an error on names that aren't in the roster.
- **Failing test:** `CaseTypo`.

### RT-28: Numbers in the docs don't trace to files (major for traceability) — PLAUSIBLE

- **Evidence:** No result file holds these numbers:
  - "1,604 close calls at 50%" (prompt step 3).
  - "72–80%" for D/ST gaps (`edge.py:69`, `moneyball.md:10`). The recompute gives 0.67 for gaps of 3–4 points and 0.75 for 4 or more, and 0.62–0.68 in Weeks 14 and later.
  - "11% / 55%" (review 5, #10).
  - "48 picks; +8 and +10" (`moneyball.md`).
  - "Team 1 made 7 of 10 recorded trades", which also conflicts with "the export has no trades".
- **Suggested fix:** Write each number from a script, or remove it.

### RT-29: Stale and contradictory text (minor) — CONFIRMED

- `README.md:48` says the model flags calls outside the tie band, but the prompt says `is_tie` drives no decision.
- `improvements.md:5` says "Week 14 claims (Dec 1)", but Dec 1 is Week 13.
- `improvements.md:65` and `scripts/improve_results.py:18` still regenerate the pre-fix trade (Hall and Johnson, +18.9). The pre-fix `trade_search_live_wk13.csv` has no label.
- Prompt step 2 says the model projection "lost". It was −0.20 (95% interval −0.71 to +0.25), which is a lean, not a loss.
- `moneyball.md:11` labels status rates 2023–2026, but they come from 2022–2026 rows.

### RT-30: Smaller code and reproducibility issues (minor) — CONFIRMED

- `effective_proj` matches status codes exactly: "IR", "Suspended", and " OUT" keep full projections (`StatusSpellings` fails).
- The `--keepers` default is relative to the working directory, and a missing file is silently ignored (`KeepersPath` fails).
- NaN spreads are dropped from the noise sum.
- A fresh clone skips 2 tests without `data/raw/` (551 MB).
- `pyarrow` is used but not in `requirements.txt`.
- `draft.interim_2027` reads a hardcoded `/tmp/dp` path.
- `playoff_race/*.py` hardcodes `/home/claude/pr/out/`.

## Pre-mortem: how this framework could lose the semifinal or cost a bad trade

1. The Hall and Golden for Bijan trade is about even on ESPN's numbers and gives away two keeper candidates (RT-17, RT-19).
2. Dec 1 claims go to the wrong players because of stale data, the phantom missed game, the bye artifact, and a Week 13 D/ST claim that costs waiver priority (RT-18, RT-20, RT-21).
3. The Week 14 Thursday QB lock gets decided by default, before Purdy's status posts (RT-23).

## Hardest questions

1. "Why use 10.5 for Golden when ESPN says 13.6–15.2 and he averages 14.7?" Not answered.
2. "ESPN sets your lineups because it beats your model. Why do trades use your model?" Not answered.
3. "Where are you in the waiver order?" Not answered (RT-25).
4. "When do you decide Cousins or Purdy in Week 14?" Not answered (RT-23).
5. "Is a 0.70 keeper cutoff meaningful when five players sit between 0.66 and 0.72?" Partly answered: the keepers are labeled interim, with a July recheck.

## Checks run

| Check | Result |
|---|---|
| Fresh clone, `unittest discover`, no data | 194 OK, 2 skipped |
| Same, with `data/raw` copied | 197 OK |
| Reproduce `trade_search_live_wk13_review5.csv` | Identical: 239 rows, every column |
| Guard on live data | Target 13 passes with the wrong gap; target 14 raises |
| Callers passing a target past the next week | None |
| Byes, Weeks 13–17, against listed trades | RT-22 |
| Edge cases: empty roster, 1-for-1, all-zero, NaN fields | No crashes; NaN spread noted |
| Secrets and personal-data scan | Clean |
| Results regeneration | Byte-identical; stale row 11 (RT-29) |
| Top-trade sensitivity, chance-to-play probe, D/ST gaps, coverage, keeper P(surplus) uncertainty, status rates, E7 by week | See RT-17 to RT-28 |
| Lead reviewer's own check of RT-17, RT-18, RT-21, RT-22 against the files | Confirmed: Golden 10.49 vs. ESPN 13.62/15.16; any-score vs. full-week rule in the code; 10–1 vs. 7–4; byes as stated; agent A's 6 failing tests fail |

Mutation check (tests run: `test_review5`, `test_trades`, `test_availability`, `test_edge`):

| Mutant | Result |
|---|---|
| T1 drop SUSPENSION | Missed |
| T2 drop `.str.upper()` | Missed |
| T3 noise × √weeks | Caught |
| T4 max instead of min over cases | Caught |
| T5 partner checked in base case only | Missed |
| T6 RB cap `>` to `>=` | Missed |
| T7 no RB cap on the partner | Missed |
| T8 `> noise` to `>=` | Missed |
| T9 `gives_keeper` any to all | Missed |
| T10 sort by `my_gain` | Missed |
| T11 `min_gain` equals the base case | Missed |
| T12 CLI drops the as-given case | Missed |
| A1 guard `last + 2` | Missed |
| A2 drop `w <= last` | Missed (equivalent) |
| A3 `last` from max week regardless of scores | Missed |
| A4 `w < last` | Caught |
| A5 guard `>=` | Caught |
| A6 no REG filter | Missed |
| A7 `last` from the frame only | Caught |
| E1 revert the edge wording | Missed |

## Not run

- **Calibration with planted errors:** skipped because the stakes are moderate. A clean area is weaker evidence because of this.
- **`make data`, `make panel`, the injury refresh:** they need the network and would replace the data under test.
- **`make playoffs` and `ranges` CLIs:** they need the gitignored `roster.yaml`. `play_probability` was called directly instead.
- **Team 5's side on ESPN's projections:** no ESPN data for other rosters. This would show whether team 5 would accept.
- **The 1,604-close-call recompute:** the definition isn't in the repo.
- **RT-11's row count:** not recomputed.
- **Review by a human or a different model family:** both reviewers share the drafter's model family.

## Refuted

13 candidate findings were dropped:

- 9 attempted breaks failed: ESPN's order in playoff weeks; the top trade with Walker and Purdy both back; the coverage verdict; the kicker wind coefficient; D/ST 0.35 vs. 0.24; the D4 offsets; the test suite; Bijan injured; Week 14 byes on our roster.
- 4 others: rounding at `min_gain == noise`; a NaN status crash; the guard breaking a caller; the CSV failing to reproduce.

## Lessons (proposed, not applied)

- Projection disagreements decided two findings across reviews: the Johnson projection in review 5 and the Golden projection here. A new pass condition would prevent the next one: "any decision that rests on our projection also clears the bar on ESPN's".
- "Last completed week" is defined twice in the code. Reviews 4, 5, and this one each found a timing bug at that boundary. A rule for `REVIEW.md`: one function defines it, and every caller uses it.
