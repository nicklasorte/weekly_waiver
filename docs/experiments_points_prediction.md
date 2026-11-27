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
