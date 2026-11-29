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

## Results

<!-- results:start -->
<!-- results:end -->
