# Predicting weekly fantasy points: experiment plan and results

**Status:** plan registered Fri Nov 27, 2026, before the full runs. Three smoke-trial ideas (`last`, `ewm4`, `position_mean`) were run once to test the code path. Results are added below the plan in a later commit, and the plan above them doesn't change.

## Question

How accurately can a player's points in his next game be predicted from public data, and which inputs carry the signal? Scoring is the league's: half PPR, full PPR for TEs.

## Data

- **Source:** nflverse 2022–2026, built by `make data` and `make panel` into `data/processed/panel.csv`. That's 26,215 QB, RB, WR, and TE player-weeks; a snapshot is in `data/history/nfl/`.
- **2026 cutoff:** weeks not fully played are dropped (2026 runs through Week 11), so a Thursday-only week can't become a target.
- **Vegas lines:** implied team totals come from nflverse `games.csv` (`spread_line`, `total_line`).

## Design

- **Target:** the player's points in his next appearance in the same season.
- **Scored rows:** players with at least 2 games so far who have a next appearance. That's 16,170 player-weeks in the test seasons: 2023 (4,536), 2024 (4,594), 2025 (4,603), and 2026 through Week 11 (2,437). Missed games aren't scored, so this measures points when a player plays, not availability.
- **Walk-forward:** to predict season S, an idea sees only seasons before S. Tests in `tests/test_points_lab.py` check that features never use future weeks, that targets never cross seasons, and that training is strictly earlier than testing.
- **Metrics:** MAE (main), RMSE, R², and rank correlation (mean Spearman within each season, week, and position, for groups of 10 or more). MAE is also reported by season and by position.
- **Comparisons:** paired MAE difference with a bootstrap that resamples whole players, 2,000 draws.

## Experiments

1. **Baselines:** position mean, last game, season average, last 3 or 5 games, and exponentially weighted averages (half-life 2, 4, 8).
2. **Shrinkage:** season or weighted average pulled toward the position average, or toward the player's previous-season average, by k games of weight tuned on training seasons.
3. **Usage against points:** ridge regression on points history only, usage only (snaps, targets, carries, shares), and both.
4. **Previous season:** adds the player's prior-season points per game.
5. **Vegas:** adds the implied team total for the game being predicted. In this repo Vegas tested dead for ranking the waiver wire; this tests it for all players.
6. **Nonlinear:** gradient boosting with MAE loss and squared-error loss, and an average of ridge and boosting.
7. **Stability:** split-half reliability of each stat by position, and the number of games at which signal equals noise.
8. **Uncertainty:** coverage of 80% intervals built from earlier seasons' errors, for the best idea.

## Decision rules (fixed before the full runs)

- **R1, default projection.** The idea with the lowest pooled MAE becomes the repo's default projection if it beats the best simple baseline (the lowest-MAE idea from experiments 1–2) in at least 3 of 4 test seasons and its 95% bootstrap interval for the MAE difference lies entirely below zero. Otherwise the best simple baseline is the default. If two ideas tie within 0.01 MAE, the simpler one wins: baseline over shrinkage over ridge over boosting.
- **R2, does an input matter?** An input group (usage, previous season, Vegas) "adds signal" only if adding it to the same model lowers MAE in at least 3 of 4 seasons with a bootstrap interval below zero. Otherwise it's reported as no measurable lift.
- **R3, intervals.** An interval method is acceptable if its coverage is between 0.77 and 0.83 at every position, pooled over 2024–2026. Otherwise it's flagged.

## How to add an idea

Write a function in `src/lab_ideas.py`:

```python
@idea("my_idea", "one-line description")
def _(train, test):
    return test["ewm4"] * 1.05   # any array, one value per test row
```

Then run `python -m src.points_lab run my_idea` and `python -m src.points_lab compare my_idea ewm4`. The result lands in `outputs/experiments/leaderboard.csv`; `python -m src.points_lab report` rebuilds `LEADERBOARD.md`. A new idea takes about a minute to test end to end.


---

## Results (added after the runs)

Runs on Nov 27, 2026, 16,170 scored player-weeks, data revision `63bb52f…` (see `outputs/backtests/playoff_window/REVISION.txt`). Raw outputs: `outputs/experiments/leaderboard.csv`, `comparisons.csv`, `stability.csv`, `intervals_*.csv`.

### Answer

- **Best projection: gradient boosting on points history, usage, previous season, and the Vegas implied team total (`hgb_all_vegas`).** MAE 4.056 against 4.220 for the best simple baseline. It's better in all 4 test seasons, and the 95% interval for the difference (−0.196 to −0.132) is below zero, so it passes R1 and becomes the default projection.
- **The gain over a good average is small.** A well-built average (`shrunk_ewm4_prev`) gets 89% of the way from "position average" (MAE 5.556) to the best model. The best model explains about 40% of the variance in next-game points (R² 0.397); the rest is week-to-week noise no input here captures.
- **Last week's points is the worst single predictor except the position average** (MAE 5.250). Every multi-game average beats it by 0.8 to 1.0 points per player per week.
- **Usage adds real signal over points alone. Previous season and Vegas add a little, and only in some models** (R2, below).
- **For ranking players (start/sit, waiver order), the ridge model and the ridge-plus-boosting average rank best** (rank correlation 0.605 for both, against 0.595 for boosting and 0.584 for the best average).

### Leaderboard

| Idea | MAE | RMSE | Rank corr | MAE 2023 | 2024 | 2025 | 2026 | QB | RB | WR | TE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hgb_all_vegas | 4.056 | 5.923 | 0.595 | 4.056 | 4.113 | 4.024 | 4.010 | 6.181 | 4.110 | 3.703 | 3.609 |
| ens_ridge_hgb | 4.062 | 5.792 | 0.605 | 4.033 | 4.113 | 4.048 | 4.047 | 6.136 | 4.126 | 3.732 | 3.583 |
| hgb_all | 4.085 | 5.974 | 0.576 | 4.074 | 4.136 | 4.063 | 4.049 | 6.346 | 4.137 | 3.708 | 3.618 |
| hgb_points_usage | 4.088 | 5.992 | 0.575 | 4.074 | 4.149 | 4.053 | 4.065 | 6.348 | 4.133 | 3.714 | 3.625 |
| shrunk_ewm4_prev_median | 4.112 | 6.008 | 0.584 | 4.031 | 4.200 | 4.082 | 4.155 | 6.314 | 4.134 | 3.778 | 3.629 |
| ridge_all_vegas | 4.170 | 5.776 | 0.605 | 4.133 | 4.207 | 4.170 | 4.168 | 6.195 | 4.255 | 3.858 | 3.655 |
| ridge_all | 4.172 | 5.801 | 0.596 | 4.143 | 4.196 | 4.176 | 4.170 | 6.249 | 4.258 | 3.847 | 3.653 |
| ridge_points_usage | 4.187 | 5.815 | 0.595 | 4.143 | 4.227 | 4.181 | 4.205 | 6.228 | 4.284 | 3.863 | 3.671 |
| shrunk_ewm4_prev | 4.220 | 5.905 | 0.584 | 4.138 | 4.267 | 4.230 | 4.266 | 6.328 | 4.250 | 3.919 | 3.709 |
| ridge_usage | 4.222 | 5.875 | 0.565 | 4.188 | 4.276 | 4.188 | 4.249 | 6.450 | 4.311 | 3.874 | 3.670 |
| shrunk_prev | 4.226 | 5.913 | 0.581 | 4.155 | 4.273 | 4.236 | 4.254 | 6.361 | 4.275 | 3.910 | 3.708 |
| ewm8 | 4.248 | 6.026 | 0.575 | 4.165 | 4.276 | 4.243 | 4.361 | 6.380 | 4.265 | 3.937 | 3.760 |
| hgb_all_vegas_sq | 4.254 | 5.883 | 0.585 | 4.272 | 4.275 | 4.255 | 4.178 | 6.281 | 4.332 | 3.925 | 3.779 |
| mean | 4.255 | 6.036 | 0.572 | 4.176 | 4.281 | 4.251 | 4.359 | 6.402 | 4.279 | 3.937 | 3.762 |
| ewm4 | 4.256 | 6.037 | 0.575 | 4.168 | 4.287 | 4.250 | 4.373 | 6.375 | 4.264 | 3.954 | 3.770 |
| shrunk_ewm4 | 4.261 | 6.011 | 0.575 | 4.185 | 4.287 | 4.250 | 4.373 | 6.377 | 4.276 | 3.959 | 3.767 |
| shrunk_mean | 4.262 | 6.012 | 0.572 | 4.201 | 4.281 | 4.251 | 4.359 | 6.403 | 4.294 | 3.945 | 3.761 |
| ridge_points | 4.306 | 5.912 | 0.577 | 4.226 | 4.339 | 4.321 | 4.365 | 6.310 | 4.372 | 4.003 | 3.807 |
| ewm2 | 4.306 | 6.112 | 0.571 | 4.209 | 4.344 | 4.305 | 4.417 | 6.411 | 4.300 | 4.015 | 3.822 |
| roll5 | 4.317 | 6.129 | 0.565 | 4.229 | 4.364 | 4.306 | 4.415 | 6.528 | 4.317 | 4.011 | 3.802 |
| roll3 | 4.465 | 6.339 | 0.548 | 4.391 | 4.497 | 4.467 | 4.536 | 6.632 | 4.469 | 4.149 | 3.984 |
| last | 5.250 | 7.588 | 0.475 | 5.084 | 5.293 | 5.316 | 5.355 | 7.726 | 5.172 | 4.936 | 4.712 |
| position_mean | 5.556 | 7.139 | — | 5.439 | 5.654 | 5.575 | 5.551 | 7.174 | 6.054 | 5.225 | 4.778 |

### Registered comparisons (R1, R2)

| A | B | MAE A − B | 95% interval | Seasons A better |
|---|---:|---:|---:|---:|
| hgb_all_vegas | shrunk_ewm4_prev | -0.164 | -0.196 to -0.132 | 4 of 4 |
| ens_ridge_hgb | shrunk_ewm4_prev | -0.158 | -0.184 to -0.135 | 4 of 4 |
| ridge_all_vegas | shrunk_ewm4_prev | -0.050 | -0.076 to -0.026 | 4 of 4 |
| ewm8 | mean | -0.007 | -0.013 to +0.000 | 3 of 4 |
| shrunk_ewm4_prev | ewm4 | -0.036 | -0.050 to -0.021 | 4 of 4 |
| ridge_points_usage | ridge_points | -0.119 | -0.143 to -0.095 | 4 of 4 |
| ridge_usage | ridge_points | -0.084 | -0.117 to -0.052 | 4 of 4 |
| ridge_all | ridge_points_usage | -0.015 | -0.024 to -0.008 | 3 of 4 |
| hgb_all | hgb_points_usage | -0.003 | -0.014 to +0.007 | 2 of 4 |
| ridge_all_vegas | ridge_all | -0.002 | -0.012 to +0.009 | 3 of 4 |
| hgb_all_vegas | hgb_all | -0.029 | -0.044 to -0.015 | 4 of 4 |
| hgb_all_vegas | ens_ridge_hgb | -0.006 | -0.021 to +0.009 | 3 of 4 |

**R1:** `hgb_all_vegas` beats the best simple baseline (`shrunk_ewm4_prev`) in 4 of 4 seasons with the interval below zero. It ties `ens_ridge_hgb` within 0.01 MAE (difference −0.006); the tie rule picks the simpler model, and the ensemble contains boosting, so `hgb_all_vegas` stays the default.

**R2, input groups:**
- **Usage: adds signal.** Adding usage to points history lowers ridge MAE by 0.119 (4 of 4 seasons, interval below zero). Usage alone also beats points alone (−0.084).
- **Previous season: mixed.** It helps ridge (−0.015, 3 of 4, interval below zero) but not boosting (−0.003, interval crosses zero). It also helps the simple average: shrinking toward last season's average instead of the position average lowers MAE by 0.036 against `ewm4` (`shrunk_ewm4_prev` against `ewm4`, 4 of 4).
- **Vegas implied total: mixed.** It helps boosting (−0.029, 4 of 4, interval below zero) but not ridge (−0.002, crosses zero). The earlier finding that Vegas is dead for ranking the *waiver wire* still stands; for projecting *all* players it's a small, model-dependent lift.

### Exploratory check, not registered: how much of boosting's edge is "median versus mean"

Boosting was trained on absolute error, so it predicts each player's median outcome; averages estimate the mean. Fantasy points are right-skewed, so a median predictor wins on MAE partly by construction. Scaling the best average down per position to minimize training-season MAE (`shrunk_ewm4_prev_median`) cuts its MAE from 4.220 to 4.112. Against that fairer baseline, boosting's edge shrinks from 0.164 to 0.056 points (interval −0.083 to −0.031), better in 3 of 4 seasons and slightly worse in 2023. **About two-thirds of the headline gain is the choice of median over mean; about one-third is information.** On RMSE, which rewards the mean, ridge with Vegas is best (5.776).

Practical reading: use a median projection (boosting) to answer "what does he probably score?", and a mean projection (ridge or the ensemble) when adding players' points together, such as a lineup or a two-week matchup total.

### Stability: how fast each stat becomes signal (experiment 7)

Games of data at which a stat's average is half signal, half noise (split-half reliability with Spearman-Brown, player-seasons with 12+ games, 2022–2025). Smaller is faster.

| Stat | QB | RB | WR | TE |
|---|---:|---:|---:|---:|
| pts | 3.7 | 1.2 | 1.6 | 1.9 |
| snap | 6.4 | 0.3 | 0.2 | 0.4 |
| carry_share | 0.9 | 0.3 | 3.6 | 0.5 |
| tgt_share | — | 1.4 | 0.6 | 0.8 |
| targets | — | 1.4 | 0.8 | 0.9 |
| carries | 0.9 | 0.5 | 3.6 | 0.5 |
| wopr_opp | 0.9 | 0.5 | 0.8 | 0.9 |
| air_yards_share | — | 20.7 | 1.2 | 1.5 |

- **Role stabilizes faster than points.** Snap share is half signal after less than half a game for RB, WR, and TE; carry share after less than one game for RBs and TEs; target share after less than one game for WRs and TEs.
- **Points take 1.2–1.9 games at skill positions and 3.7 at QB.**
- **Air-yards share is noise for RBs** (about 21 games to stabilize).
- **Caveat:** limiting to players with 12+ games keeps mostly regulars, which spreads players apart and makes every stat look more stable than it is for fringe players on the wire.

### Uncertainty (R3)

80% intervals built from earlier test seasons' errors, pooled over 2024–2026 by position:

| Idea | QB | RB | WR | TE |
|---|---:|---:|---:|---:|
| `hgb_all_vegas` | 0.789 | 0.794 | 0.787 | 0.790 |
| `ens_ridge_hgb` | 0.786 | 0.797 | 0.790 | 0.787 |
| `shrunk_ewm4_prev` | 0.782 | 0.784 | 0.798 | 0.790 |

All three pass R3 (0.77–0.83). The 80% range is wide: roughly −9 to +11 points around a QB projection, and −4 to +9 around a WR's (`intervals_hgb_all_vegas.csv`). The single season worst, QB 2026 for `hgb_all_vegas`, is 0.847 on 249 rows.

### Limits

- **Selection:** only games a player actually played are scored. Injury and inactive risk is a separate problem.
- **Multiple ideas on one dataset:** 23 ideas were scored on the same rows, so the best one's edge is probably a little smaller than measured. R1 was fixed before the runs; the median check was not and is labeled exploratory.
- **No K or D/ST**, and no opponent defense, weather, or injury inputs; those tested dead elsewhere in this repo or aren't in the panel.
- **2026 is partial** (Weeks 2–11).

### Next ideas to test (each is a few lines in `src/lab_ideas.py`)

1. Predict the full distribution (quantile boosting at 10/50/90) and use it directly for start/sit risk.
2. Team-level shares: project the team's total points from Vegas, then split it by the player's usage share.
3. Recency of role change: weight games after a snap-share jump more heavily (CUSUM is already in the panel).
4. Same-team correlation: estimate how much QB-WR stacks widen a lineup's range, which matters for two-week playoff totals.
5. Feed `hgb_all_vegas` into `src/playoffs.py` as its projection and rerun the playoff backtest.

---

## Round 2 plan (registered Nov 27, 2026, before the runs)

### P: does the points model help the playoff pickup scorer?

- **Change:** `src/playoffs.py` gets a projection `model_ppg`: the lab's walk-forward `hgb_all_vegas` prediction for the player's next game, made with data through the decision week (`outputs/experiments/preds/hgb_all_vegas.csv.gz`, written at `src/points_lab.py:208`). A player with no prediction falls back to `shrunk_ppg`. The backtest loops over `METHODS` (`src/playoffs.py:183`, `:217`) and builds projections in `add_projections` (`:210`).
- **Population:** lab predictions start in 2023 (2022 is training only), so the comparison uses the 2023–2025 seasons: decision Weeks 10–13, top 3 free agents per position, scored on actual NFL Weeks 14–17. That's 12 season-by-position clusters.
- **Rule P1:** switch the scorer's default from `shrunk_ppg` to `model_ppg` only if `model_ppg − shrunk_ppg`, in actual points per pick per week, is above zero and its 95% cluster-bootstrap interval lies entirely above zero. Otherwise keep `shrunk_ppg` as the default and offer `--method model_ppg` as an option. With 12 clusters the interval will be wide, and "not shown" is the expected outcome unless the effect is large.

### Q: 10/50/90 quantile projections

- **Method:** gradient boosting with quantile loss at 0.1, 0.5, and 0.9, per position, with the same features and walk-forward split as `hgb_all_vegas` (`src/lab_ideas.py:86–89`, `:117`). Crossed quantiles are sorted.
- **Rule Q1:** use the quantile intervals instead of the error-based intervals (built from past-season residuals around `hgb_all_vegas`) if their 10–90 coverage, pooled over 2024–2026, is between 0.77 and 0.83 at all four positions, and their mean width is no wider at 3 or more of 4 positions. If coverage fails at any position, keep the error-based intervals. If coverage passes but they're wider at 2 or more positions, keep the error-based intervals and report both.
- **Use:** a roster range table (`python -m src.points_lab ranges`) gives each rostered player's next-game 10/50/90 and an approximate two-week playoff range. The two-week range treats the two games as independent and roughly normal, so it ignores streaks and stacks. That's an approximation, labeled as one in the output.

## Round 2 results (added after the runs)

### P1: the points model doesn't improve the playoff pickup scorer

Playoff-window backtest, 2023–2025, decision Weeks 10–13, top 3 free agents per position scored on actual NFL Weeks 14–17 (`outputs/backtests/playoff_window/seasons_2023_2024_2025_vs_shrunk_ppg/summary.csv`):

| Projection | Actual points per pick per week | Against `shrunk_ppg` | 95% interval | Clusters better (of 12) |
|---|---:|---:|---|---:|
| `recent4_ppg` | 6.833 | +0.059 | −0.593 to +0.643 | 6 |
| `shrunk_ppg` (current default) | 6.774 | 0 | — | — |
| `season_ppg` | 6.730 | −0.044 | −0.272 to +0.203 | 3 |
| `model_ppg` (`hgb_all_vegas`) | 6.569 | −0.205 | −0.708 to +0.245 | 6 |
| `last_week` | 6.017 | −0.757 | −2.042 to +0.356 | 5 |

**Decision under P1: keep `shrunk_ppg` as the default.** The model's difference is negative and its interval crosses zero. `--method model_ppg` stays available.

**Why the best next-game model doesn't transfer (diagnosed, not proven):**
- **It was fit on every player.** Its gains come mostly from established players, where usage and Vegas separate starters. The wire pool is fringe players, where that signal is thin.
- **It predicts one game, not four.** Over a four-week window, a stable season-long average holds up as well as a sharper one-week read.
- **It isn't overfit to the backtest.** The original 2022–2025 backtest numbers for every other method are unchanged to the last digit after adding it (regression check).

### Q1: quantile boosting fails coverage; error-based intervals stay

10–90 coverage pooled over 2024–2026 (`outputs/experiments/quantile_eval.csv`):

| Position | Quantile coverage | Quantile width | Error-based coverage | Error-based width |
|---|---:|---:|---:|---:|
| QB | 0.702 | 16.6 | 0.789 | 19.8 |
| RB | 0.769 | 11.9 | 0.794 | 13.7 |
| WR | 0.793 | 11.1 | 0.787 | 12.4 |
| TE | 0.869 | 11.7 | 0.790 | 11.8 |

**Decision under Q1: keep the error-based intervals.** Quantile coverage is out of the 0.77–0.83 range at QB (too narrow), RB (just under), and TE (too wide). The quantile model is narrower at every position, but it buys that by under-covering, which is the failure the rule exists to catch. I didn't retune it after seeing this, since that would need a new registration. A per-position calibration step (conformalized quantiles) is the natural next test.

### Roster ranges (built on the selected method)

`python -m src.points_lab ranges --season 2026 --week 11` writes `outputs/playoffs/2026/roster_ranges_wk11.csv`. Each rostered player gets a next-game median from `hgb_all_vegas`, an 80% range from earlier seasons' errors at his position, and an approximate two-game range. Players who sat out Week 11 use their latest game (Walker Week 9; Pitts and Golden Week 10).

Two things to read into it carefully:
- **Ranges are asymmetric.** An RB's range runs about 5 points below his median and 9 above, because big games are more likely than equally bad ones.
- **Teammates aren't adjusted for each other.** Walker's 18.1 comes from games when he played, and Emmett Johnson's 14.4 from games when Walker didn't. They can't both be right in the same week.
