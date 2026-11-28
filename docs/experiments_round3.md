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
