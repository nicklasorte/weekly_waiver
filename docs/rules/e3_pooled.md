# E3 pooled: wire model for ranking pickups, with more data

Registered Nov 28, 2026, before any new backtest cell was computed. The late-window numbers below were already known (round-3 E3 and its 2014–2022 replication); the mid-season window is new and hasn't been run.

## Question

Does `wire_ppg` (the round-3 E3 wire model: gradient boosting on wire rows, target `fwd3`, walk-forward, `outputs/experiments/preds/wire_fwd3.csv.gz` and `outputs/experiments/replication_2014_2022/preds/wire_fwd3.csv.gz`) pick better waiver pickups than `shrunk_ppg`?

## What was already known

- Late window (decision Weeks 10–13, outcome Weeks 14–17), from `outputs/experiments/round3/e3_cells.csv` (2023–2025, 12 clusters) and `outputs/experiments/replication_2014_2022/round3/e3_cells.csv` (2015–2022, 32 clusters): pooled over the 44 season-by-position clusters, +0.43 points per pick per week, positive in 27 of 44, cluster-bootstrap interval crossing zero (about −0.1 to +1.0).
- Cluster SD of that difference is 1.89. With the same SD, 48 clusters, and a true effect of +0.43, a simulated cluster bootstrap puts the lower bound above zero about 40% of the time (+0.6: about 64%). This rule can pass a real effect of the size seen, but it isn't a sure thing; that's the most this data supplies.

## Why 2026 needs a new window

2026 can't be scored in the late window: its outcome weeks (14–17) aren't played. Weeks 1–11 are complete (every Week 11 game has a final score in `data/raw/games.csv`; Week 12 has 5 of 16). So the retest adds a second, mid-season window that fits inside Weeks 1–11 and applies it to every season:

- **Mid window:** decision Weeks 4–7, outcome Weeks 8–11. Same pool definition, same top-3 per position, same per-game projections, same code (`src.playoffs.backtest`, with its window constants set to these weeks).
- **Seasons:** mid window 2015–2026 (2015–2022 from `data/processed/panel_2013_2022.csv` with the replication wire predictions, 2023–2026 from `data/processed/panel.csv`); late window 2015–2025 as before (2022 from the replication panel only).

## Count (before running)

- Mid-window pools (wire players with a snap that week, by position) for every season 2015–2026 and every decision week 4–7: QB 11–24, RB 24–55, TE 37–67, WR 55–91. Every pool is at least 6, so no cell is skipped.
- Clusters: season by position. Late window: 11 seasons × 4 = 44. Mid window: 12 × 4 = 48. A cluster's difference is the mean over all its decision weeks from both windows (8 weeks, or 4 for 2026). Pooled: **48 clusters**. Clustering by season and position, not by window, keeps the two windows of one season from counting as independent.

## Measure

Per decision week: (top-3 actual outcome-window points by `wire_ppg` − the same by `shrunk_ppg`) / 3 picks / 4 weeks. Cluster mean over decision weeks; pooled mean over clusters; 95% percentile interval from 4,000 cluster-bootstrap draws (seed 0).

Check before scoring: the rerun late-window cells must equal the saved `e3_cells.csv` files for `wire_ppg` and `shrunk_ppg` (to 1e-9). If they don't, the run stops and nothing is decided.

## Rule and named outcomes

- **PASS:** pooled mean > 0 and the interval's lower bound > 0. Then `wire_ppg` becomes the default for ranking pickups in `src/playoffs.py`: `score_current(method=...)` and the CLI `--method` default change from `shrunk_ppg` to `wire_ppg`, test-first, with `score_current` loading the wire predictions (a player with no prediction keeps `shrunk_ppg`, as `attach_model` does now). `src/weekly.py` doesn't change.
- **FAIL, positive:** pooled mean > 0, lower bound ≤ 0. `shrunk_ppg` stays; `wire_ppg` stays an option; no code changes.
- **FAIL, not positive:** pooled mean ≤ 0. `shrunk_ppg` stays; no code changes.
- Reported alongside, not deciding: each window on its own, and the count of positive clusters.

## Amendment 1 (Nov 28, 2026, before any pooled number was computed)

The first run stopped at the registered check, as the rule says it should. Nothing was decided from it.

- **What failed:** the late-window rerun on the current panels doesn't match the saved round-3 cells. Replication: 256 cells, none unmatched, largest gap 66.6 points; 2023–2025: 86 cells have a different pool size. The pools differ (for example, 2015 Week 10 TE: 45 wire players now, 44 saved).
- **Cause:** both panels were rebuilt on Nov 28 after the replication-panel bug fix (`docs/plans_and_reviews.md`, "Open issues worked on Nov 28"). The round-3 E3 cells and both `wire_fwd3.csv.gz` prediction files date from Nov 27, before the rebuild. So the +0.43 over 44 clusters, its interval, and the power estimate above come from the old panels and are stale.
- **What I saw before writing this:** only which cells differ and the first ten differing rows. I computed no pooled, window, or cluster difference on the current panels.

Changes to the run (the rule, the measure, the clusters, and the named outcomes don't change):

1. **Refit the wire model** on the current lab frames with the round-3 E3 code unchanged (moved into `src.round3.fit_wire`; same features, hyperparameters, and Weeks 2–14 wire training rows). Main frame: test seasons 2023–2026. Replication frame (`LAB_PANEL=data/processed/panel_2013_2022.csv LAB_TAG=replication_2014_2022`): test seasons 2014–2022. Written to `outputs/experiments/e3_pooled/preds/` (not over the round-3 files).
2. **Score both windows on the current panels** with the refit predictions: late 2015–2025, mid 2015–2026.
3. **The equality check is replaced** by a count of late-window cells that differ from the saved round-3 cells, reported, not deciding.
4. **Data check:** every decision-week pool has at least 6 players (checked above on the current panels), and every pool player with a wire prediction is counted. If more than 1% of pool player-weeks have no refit wire prediction, the run stops (they'd fall back to `shrunk_ppg` and dilute the test).

## Results

<!-- results:start -->
Written by `scripts/e3_pooled.py` from `outputs/experiments/e3_pooled/result.json`.

- **Late-window cells that differ from the saved round-3 cells** (current panels, refit model): main: 50 of 96; rep: 95 of 256.
- **Pool player-weeks with no refit wire prediction:** main_late: 0.00% of 2059; main_mid: 0.00% of 2879; rep_late: 0.00% of 5451; rep_mid: 0.00% of 5423.
- **Decision weeks scored:** 368 (season × position × window × week).
- **Pooled (decides):** +0.43 points per pick per week (95% interval +0.13 to +0.75), positive in 32 of 48 clusters.
- **Outcome:** **PASS.** `wire_ppg` becomes the pickup default in `src/playoffs.py`.

Reported alongside, not deciding:

- Late window only (2015–2025): +0.50 points per pick per week (95% interval -0.07 to +1.07), positive in 26 of 44 clusters.
- Mid window only (2015–2026): +0.40 points per pick per week (95% interval +0.01 to +0.79), positive in 30 of 48 clusters.
- Mid window, 2026 only: -0.02 points per pick per week (95% interval -0.47 to +0.26), positive in 3 of 4 clusters.
- QB: +0.33 points per pick per week (95% interval -0.32 to +1.04), positive in 7 of 12 clusters.
- RB: +0.65 points per pick per week (95% interval +0.00 to +1.39), positive in 8 of 12 clusters.
- TE: +0.39 points per pick per week (95% interval -0.15 to +0.95), positive in 8 of 12 clusters.
- WR: +0.35 points per pick per week (95% interval -0.26 to +0.97), positive in 9 of 12 clusters.
<!-- results:end -->

## Live change (after the PASS)

- `src/playoffs.py`: `DEFAULT_METHOD = "wire_ppg"`, used by `score_current(method=...)` and the CLI `--method`. `shrunk_ppg` stays available with `--method shrunk_ppg`.
- `score_current` reads the refit predictions in `outputs/experiments/e3_pooled/preds/wire_fwd3_main.csv.gz`. It stops with the refit command if the file is missing or has no rows for the planned week, instead of quietly falling back to `shrunk_ppg` for everyone. A wire player with no prediction keeps `shrunk_ppg`.
- Wire candidates only. The pooled test ranked wire players against each other, so rostered players keep `shrunk_ppg` in the lineup arithmetic. A live check before this restriction showed the wire model, fit on wire rows only, scoring rostered starters well below their shrunk averages.
- What the pass does and doesn't show: the pooled interval clears zero, but the late window alone (the playoff decision itself) still crosses zero, and the 2026 mid window is about zero. The gain is about 0.4 points per pick per week. `wire_ppg` predicts average points per team game over the next three, counting missed games as 0, so it reads lower than `shrunk_ppg` for injury-prone players.
- Tests: `tests/test_wire_default.py`, `tests/test_e3_pooled.py`.
