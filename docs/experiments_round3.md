# Round 3 experiments: plan and results

**Status:** plan registered Fri Nov 27, 2026, before any round-3 code ran. Results are added below the plan in a later commit; the plan doesn't change.

Code: `src/round3.py`. Run all: `python -m src.round3 all`. Outputs: `outputs/experiments/round3/`.

## New data for this round

- **`data/history/league/roster_points_espn_proj.csv`:** every rostered player every scoring period, 2023–2025 Weeks 1–17 and 2026 Weeks 1–11, with ESPN's weekly projection. That's 11,496 rows with projections on 99.3–99.8% of them, pulled Nov 27, 2026 from the league API in a signed-in browser. The row counts match `roster_points.csv` exactly for 2023–2025, and points agree on all 10,551 overlapping rows.
- **`data/history/nfl/injuries_2022_2026.csv`:** nflverse weekly injury reports (game status and practice status), QB/RB/WR/TE/FB, 8,385 rows.

The repo found earlier that injury reports don't predict *points*. Here they're used for a different question: whether a player *plays*.

## Shared definitions

- **Lab frame:** `build_frame()` (`src/points_lab.py:124`). Scored rows: `eval_mask()` (`:143`), meaning 2+ games so far and a next appearance.
- **Points model:** `hgb_all_vegas` walk-forward predictions, loaded with `_load_pred()` (`:220`). The prediction on the row for week w is for the player's next appearance.
- **Next team game:** the first regular-season week after w in which the player's current team plays (`data/raw/games.csv`). "Played" means the player has a panel row that week.
- **Clusters:** every bootstrap resamples whole players (2,000 draws) unless stated otherwise.
- **Walk-forward:** to predict season S, a model sees only seasons before S.

## E1: our model against ESPN's projection

- **Rows:** rostered QB/RB/WR/TE player-weeks in this league with an ESPN projection, matched to nflverse by name (suffixes and punctuation stripped) and season, where the player played and our model has a forecast. Our forecast for week t comes from his lab row whose next appearance is t.
- **Seasons:** 2023, 2024, 2025, and 2026 Weeks 1–11. **Truth:** ESPN's actual points (league scoring).
- **E1a (main):** MAE of `hgb_all_vegas` against MAE of ESPN's projection.
- **E1b:** the average of the two.
- **Rule E1:** a forecast "beats ESPN" if its MAE is lower in at least 3 of 4 seasons and the 95% interval for (its MAE − ESPN MAE) lies entirely below zero. If both E1a and E1b beat ESPN, the lower MAE is the recommended projection; within 0.01 of each other, E1a wins (simpler). If neither beats ESPN, ESPN's projection stays the lineup default. RMSE and rank correlation are reported alongside. Because ESPN's projection is a mean and ours a median, MAE favors ours, so RMSE is reported for balance.

## E2: chance he plays

- **Rows:** every lab row in 2023–2026 whose team has a next game in the season. **Target:** played (1/0).
- **Features:** games played so far, team games missed so far, last-game snap share, 3-game and season snap share, whether he missed the team's previous game, and next-game report status (Out / Doubtful / Questionable / none) and practice status from that week's injury report. Reports are published before kickoff.
- **Models:** gradient-boosted classifier per position. Baselines: the overall played rate, and played rate by report status (fit on training seasons).
- **E2 rule, part A:** the classifier must have a lower Brier score than the status-rate baseline in at least 3 of 4 seasons. If not, the status-rate baseline is used for part B.
- **E2 rule, part B:** expected points = P(plays) × the points model's prediction. Scored on all rows, with actual = points if played, 0 if not. Expected points "beats points-only" if MAE is lower in at least 3 of 4 seasons and the interval for the difference lies entirely below zero.

## E3: a model built for waiver pickups

- **Model:** gradient boosting (squared error, so it predicts the mean) trained only on wire rows (`on_wire`), Weeks 2–14, target `fwd3` (average points over the next 3 team games, 0 if he didn't play), with the `hgb_all_vegas` features. Walk-forward, saved as `outputs/experiments/preds/wire_fwd3.csv.gz`.
- **Test:** added to the playoff-window backtest as `wire_ppg`. `attach_model` (`src/playoffs.py:184`) gains a column argument; existing outputs don't change. Same population as round 2's P1: 2023–2025, decision Weeks 10–13, 12 season-by-position clusters, compared against `shrunk_ppg` with `summarize()` (`:257`).
- **Rule E3:** `wire_ppg` becomes the scorer's default only if its difference against `shrunk_ppg` is above zero with the interval entirely above zero. Otherwise `shrunk_ppg` stays and `wire_ppg` is available as an option.

## E4: calibrated 10/50/90 ranges

- **Method:** conformalized quantile regression. Start from the round-2 quantile predictions (`quantile_preds()`, `src/points_lab.py:317`). For test season S, compute each position's score max(q10 − y, y − q90) on earlier test seasons, take its 80th percentile Q, and widen the interval to [q10 − Q, q90 + Q]. A negative Q narrows it.
- **Rule E4 (same as round 2's Q1):** adopt if pooled 2024–2026 coverage is 0.77–0.83 at all four positions and the mean width is no wider than the error-based intervals (`intervals()`, `:273`) at 3 or more positions. If coverage fails anywhere, keep the error-based intervals. If coverage passes but it's wider at 2 or more positions, keep the error-based intervals and report both.

## E5: does the two-week range hold?

- **Rows:** 2024–2026 scored rows with two more appearances. Truth = the sum of the next two games.
- **E5a (current method):** `two_game_range()` (`src/points_lab.py:301`) applied to each player's error-based 10/50/90.
- **E5b (fallback, registered now):** the 2·prediction plus the position's empirical two-game error quantiles from earlier seasons.
- **Rule E5:** keep E5a if its coverage is 0.77–0.83 at every position. If not, switch to E5b if it passes. If neither passes, flag the two-week range as unreliable in the output.
- **Descriptive only:** the correlation between same-team QB and WR/TE errors in the same week, to show how much stacks widen a lineup total.

## E6: RB backups when the starter is out

- **Feature:** for each RB row, the teammate RB with the highest season-to-date carry share (other than himself, 2+ games). `vacated_report` = that teammate's carry share if his next-game report status is Out or Doubtful, else 0. That's known before kickoff.
- **Oracle check (labeled, not usable live):** `vacated_oracle` uses whether the teammate actually played.
- **Model:** the `hgb_all_vegas` RB model plus `vacated_report`, walk-forward.
- **Rule E6:** the feature "helps" if RB MAE falls on the rows where `vacated_report` > 0 in at least 3 of 4 seasons with the interval below zero, and RB MAE on all rows rises by no more than 0.01. Otherwise, no lift.

## E7: replay real lineup decisions

- **Rows:** every team-week in this league, 2023–2025 Weeks 1–14 and 2026 Weeks 1–11, using each team's full roster that week.
- **Lineups compared** (1 QB, 2 RB, 3 WR, 1 TE, 1 FLEX, 1 K, 1 D/ST), each scored on ESPN's actual points:
  - **ESPN:** start the highest ESPN projections.
  - **Model:** QB/RB/WR/TE ranked by E2 expected points from the player's latest game before the week plus that week's injury report; K, D/ST, and unmatched players use ESPN's projection.
  - **Blend:** the average of ESPN and Model for QB/RB/WR/TE.
  - **Manager:** what the manager actually started.
  - **Hindsight:** the best possible lineup.
- **Rule E7:** Model (or Blend) "beats ESPN" if it scores more per team-week in at least 3 of 4 seasons and the 95% interval (resampling team-seasons) lies entirely above zero. If both beat ESPN, the higher scorer is recommended; ties within 0.1 points go to Model.

## Not run

**Sportsbook player props:** this needs a props data source that isn't publicly available to the repo.

## Stop condition

Done when E1–E7 each have a result file, every rule has a stated outcome, every number in the results section is read from a result file, and the full test suite passes.

---

## Replication on 2014–2022 (registered Nov 27, 2026, after the 2023–2026 round-3 runs, before any replication run)

The 2023–2026 results were computed first; this section was written after seeing them and before any older season was downloaded.

- **Why:** several tests rest on few independent units: E3 has 12 season-by-position clusters, and E6 has 139 player-weeks. nflverse covers 2013 on, so the tests that don't need ESPN data can be rerun on nine seasons no model here has been tested on.
- **Data:** `make data` for 2013–2021, and a separate panel `data/processed/panel_2013_2022.csv` built with `build(range(2013, 2023), prior_seasons=[2013])` (`src/features.py:571`). Fitting the empirical-Bayes priors on 2013 only means no later season leaks into them. The 2022–2026 panel and every round-1 to round-3 result stay as they are.
- **Test seasons:** 2014–2022, walk-forward, each trained on all earlier seasons back to 2013. Lab outputs go to `outputs/experiments/replication_2014_2022/`.
- **Rerun with the same rules and thresholds:**
  - Round 1's R1: `hgb_all_vegas` against `shrunk_ewm4_prev`.
  - E2: availability model and expected points.
  - E3: wire model in the playoff backtest, 2015–2022, so the wire model has 2+ training seasons. That's 32 clusters.
  - E4, E5, E6.
- **Can't replicate:** E1 and E7, because this league's ESPN history starts in 2023.
- **How results combine:** a 2023–2026 decision stands only if the replication agrees in direction. If the replication fails the rule where 2023–2026 passed, or the reverse, the finding is reported as not replicated and the repo default doesn't change on its strength.


---

## Results (added after the runs)

2023–2026 runs and the 2014–2022 replication, Nov 27, 2026. Raw outputs: `outputs/experiments/round3/*.json` and `outputs/experiments/replication_2014_2022/`. Every number below is read from those files.

**Data note:** after registration, the injury file was extended to `data/history/nfl/injuries_2013_2026.csv` for the replication. The 2023–2026 results were rerun afterward and came out byte-identical.

**Replication threshold:** "at least 3 of 4 seasons" (75%) becomes at least 7 of 9 seasons for 2014–2022, or 6 of 8 for E3's 2015–2022.

### Summary

| Exp. | Question | 2023–2026 | 2014–2022 | Decision |
|---|---|---|---|---|
| E1 | Beat ESPN's projection? | Model alone: no (worse by 0.10). Average of model and ESPN: yes (-0.06, 4 of 4) | Not testable | Use the average for point estimates |
| E2 | Does chance-he-plays help? | Yes (-0.25 MAE, 4 of 4) | Yes (-0.23, 9 of 9) | **Adopt**: replicated |
| E3 | Wire model for playoff pickups? | No (+0.05, interval crosses 0) | No (+0.57, interval -0.12 to +1.28) | Keep `shrunk_ppg` |
| E4 | Calibrated 10/50/90? | Fails coverage (QB, TE) | Fails coverage (TE) | Keep error-based intervals |
| E5 | Two-week range holds? | Normal approximation fails; empirical passes | Same | **Switch to empirical** (done in `ranges`) |
| E6 | RB backup when starter reported out? | Helps on 139 rows | Helps on 354 rows | **Helps**: replicated, small |
| E7 | Better lineups than ESPN? | Model: no (-2.11 pts per week). Average: no (-0.24) | Not testable | ESPN stays the lineup default |
### E1: our model against ESPN

7,155 rostered player-weeks in this league where the player played (2023: 1984, 2024: 2001, 2025: 1959, 2026: 1211).

| Forecast | MAE | RMSE | Rank corr |
|---|---:|---:|---:|
| ESPN projection | 5.542 | 7.021 | 0.355 |
| `hgb_all_vegas` | 5.641 | 7.416 | 0.307 |
| Average of the two | 5.477 | 7.074 | 0.353 |

- **ESPN beats our model alone** by 0.10 MAE (interval +0.03 to +0.16). It's better in every season, by less each year: 2023 +0.16, 2026 +0.01.
- **The average beats ESPN** by 0.06 MAE (interval -0.10 to -0.03, 4 of 4 seasons). That passes E1. The two forecasts make different mistakes, so averaging them helps.
- **ESPN ranks players better** (rank correlation 0.355 against 0.307). It likely uses news and depth-chart information our public data doesn't have.
- **Caveat:** rostered players only, and only weeks they played. ESPN's ability to zero out a player who's ruled out isn't counted here; E7 counts it.
### E2: chance he plays

- **Classifier against the status-rate baseline (part A):** Brier score 0.109–0.121 against 0.182–0.185 in 2023–2026, and 0.108–0.135 against 0.166–0.207 in 2014–2022. Better in every season of both periods, so the classifier is used.
- **Expected points (part B):** P(plays) × points, on the team's next game after an appearance, counting missed games as 0. MAE 3.802 against 4.050 for points alone (-0.25, interval -0.28 to -0.22, 4 of 4, 19,164 rows). In 2014–2022: 3.988 against 4.221 (-0.23, 9 of 9, 43,947 rows).
- **Context:** players played the team's next game 83.5% of the time (2023–2026). Knowing who won't play is worth about 0.24 points per player per week, more than any input tested in round 1.
### E3: wire model for playoff pickups

- **2023–2026:** `wire_ppg` minus `shrunk_ppg` = +0.05 actual points per pick per week (interval -0.64 to +0.77, better in 6 of 12 clusters).
- **2015–2022:** +0.57 (interval -0.12 to +1.28, 21 of 32 clusters).
- **Decision:** `shrunk_ppg` stays the default, since the interval crosses zero in both periods. It's positive in both, though, and the replication is close; it's the best candidate to retest after the 2026 season adds data.
### E4: calibrated quantile ranges

| Position | Calibrated coverage 2024–26 | 2014–22 | Error-based coverage 2024–26 | 2014–22 |
|---|---:|---:|---:|---:|
| QB | 0.838 | 0.826 | 0.789 | 0.800 |
| RB | 0.794 | 0.816 | 0.794 | 0.794 |
| WR | 0.793 | 0.824 | 0.787 | 0.795 |
| TE | 0.869 | 0.875 | 0.790 | 0.821 |

The calibration fixed QB under-coverage, but TE stays too wide in both periods (0.87). The calibration is pooled per position, and the uncorrected TE quantiles were already too wide. **Keep the error-based intervals,** which cover 0.79–0.82 everywhere.
### E5: two-week range

| Position | Normal approx. 2024–26 | 2014–22 | Empirical 2024–26 | 2014–22 |
|---|---:|---:|---:|---:|
| QB | 0.740 | 0.776 | 0.795 | 0.815 |
| RB | 0.745 | 0.750 | 0.801 | 0.799 |
| TE | 0.749 | 0.780 | 0.782 | 0.821 |
| WR | 0.767 | 0.768 | 0.793 | 0.798 |

- **The normal approximation is too narrow.** It covers only 0.74–0.78. The empirical two-game errors pass at every position in both periods.
- **Switched:** `python -m src.points_lab ranges` now uses the empirical errors.
- **Stacks:** same-team QB and pass-catcher errors in the same week correlate at 0.24 (9,539 pairs; 0.25 in 2014–2022). A QB-WR stack makes a lineup's weekly range noticeably wider than two independent players would.
### E6: RB backup when the starter is reported out

- **2023–2026:** on the 139 RB rows where the top teammate was reported Out or Doubtful, MAE changed by -0.19 (interval -0.32 to -0.06, better in 4 of 4 seasons). All RB rows: -0.015.
- **2014–2022:** -0.31 on 354 rows (interval -0.47 to -0.14, 7 of 9). All RB rows: -0.014.
- **Decision: helps, and replicated.** It's narrow (a few hundred player-weeks a decade) but real for handcuff decisions. It isn't yet in the default projection; next step is adding it to `hgb_all_vegas` for RBs.
- **Oracle check:** knowing who actually sat (not usable live) gives about the same lift (-0.17). The injury report captures most of the signal.
### E7: replaying real lineup decisions

636 team-weeks, 2023–2025 Weeks 1–14 and 2026 Weeks 1–11. Points per team-week:

| Lineup | Points |
|---|---:|
| Hindsight (best possible) | 125.4 |
| ESPN projections | 114.9 |
| Average of model and ESPN | 114.7 |
| What managers actually started | 114.4 |
| Model (expected points) | 112.8 |

- **ESPN's projections set the best lineup.** The model loses 2.1 points a week (interval -2.86 to -1.36); the average loses 0.24 (interval -0.76 to +0.27, not significant). The model covered 79% of skill players; the rest used ESPN's number.
- **Managers in this league start 0.55 points a week below ESPN's projections.** Starting ESPN's top projection would be a small upgrade for the league as a whole.
- **Why E1 and E7 differ:** E1 counts only weeks the player played. In lineup decisions, ESPN's late news on who's out matters more than the average's small edge on points.
### Round 1 replicated on 2014–2022

| Comparison | 2023–2026 | 2014–2022 | Replicated? |
|---|---|---|---|
| `hgb_all_vegas` against best average (R1) | -0.164 (4 of 4) | -0.227 (9 of 9) | Yes |
| Usage added to points (ridge) | -0.119 (4 of 4) | -0.125 (9 of 9) | Yes |
| Vegas added (boosting) | -0.029 (4 of 4) | -0.024 (8 of 9) | Yes |
| Vegas added (ridge) | -0.002 (3 of 4, interval crosses 0) | -0.014 (8 of 9, interval below 0) | No; passes only in 2014–2022 |

The leaderboard order of the 23 ideas nearly matches across periods (rank correlation 0.988): the same top three, the same bottom two, and only a few middle ideas swap places (`outputs/experiments/replication_2014_2022/LEADERBOARD.md`).

### What changed in the repo

- `src/points_lab.py ranges`: two-week ranges now use empirical two-game errors (E5).
- No default projection changed. E2's availability adjustment and E6's RB feature are validated but not yet wired into the weekly tools.

### Recommended next builds

1. **Add P(plays) to the roster ranges and the playoff insurance board,** using this week's injury report (E2).
2. **Show the average of our model and ESPN** next to ESPN's number in the waiver report (E1), but keep ESPN's projection for lineup order (E7).
3. **Add the RB vacated-share feature** to the default projection (E6).
4. **Retest E3** after the 2026 season, when it gets four more clusters.

### Built after round 3 (Nov 27, 2026)

- **`src/availability.py`:** the E2 classifier for live use. `play_probability()` builds features exactly as in training (pinned by `tests/test_availability.py`); `refresh-injuries` pulls this week's nflverse reports.
- **Roster ranges** (`python -m src.points_lab ranges`) now include `p_play`, injury and practice status, and `exp_next`.
- **Playoff insurance board** (`make playoffs`) now includes `p_play_next` and `risk_weighted_loss`, sorted by risk.
- **E6 in the default projection:** new lab idea `hgb_all_vegas_rbv` (`src/lab_ideas.py`) adds `vacated_report` for RBs. It's now the projection behind the roster ranges (`DEFAULT_PROJECTION` in `src/points_lab.py`). Gate checks before switching: `hgb_all_vegas` reproduced bit-for-bit after the frame gained the new column; QB/WR/TE projections are identical to `hgb_all_vegas` (max difference 0.0); and the RB gain on the 139 starter-out rows is −0.189, matching the registered E6 result exactly. Overall MAE 4.052 against 4.056. The playoff scorer's `model_ppg` and the registered round-3 result files still use `hgb_all_vegas`.
- **E1 in the roster ranges:** `python -m src.points_lab ranges ... --espn <csv>` adds ESPN's projection and the average of it and our median (`blend`). The average is left blank when ESPN projects 0, because that means ESPN expects him out or on a bye, and E1 validated the average only on games played. ESPN projections for the roster are saved as `data/history/league/espn_proj_2026_wk12.csv` and `wk13.csv`, pulled Nov 27, 2026.
