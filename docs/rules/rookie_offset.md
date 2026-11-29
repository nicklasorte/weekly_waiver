# Rookie offset in the D4 simulator

Registered Nov 28, 2026, before any rookie-offset code or run. Source: red team finding RT-46 (`reviews/red-team/2026-11-28-gaps.md`): the league drafts rookies a median 8.5 picks before consensus plus position offset (p = 0.0003, n = 62).

## Data (counted before the rule)

- **Rookie flag:** the ID map's `draft_year` equals the season (`db_playerids.csv`).
- **Non-keeper skill picks with a consensus rank, 2023–2026:** 540. Rookies among them: 17 in 2023, 17 in 2024, 18 in 2025, and 10 in 2026 (62).
- **Rookies in each season's test pool** (top 200 by consensus): 24, 29, 31, and 18. Every season has rookies in both the fit and the test, so all 4 seasons are scored.

## Method

- **Rookie offset:** after the position offsets, the median of (league pick minus consensus rank minus position offset) over the training seasons' rookie non-keeper picks. It's added to each rookie's draft position in the simulator, the same way as a position offset. The noise spread by pick range is refit on residuals that include the rookie offset.
- **Comparison:** D4's league-fit simulator with the rookie offset against the same simulator without it. Leave one season out (2023–2026), the same windows, pool, and metric as D4: log loss of "taken before Nick's next pick" for every top-200 player not yet gone. 300 simulations per window. Both versions use the same random seed in each window.

## Pass rule

- **Adopt** the rookie offset if its log loss is lower in at least 3 of the 4 seasons. A season where the two log losses match to 4 decimals counts as not better.
- **If adopted,** `fit_sim` includes the offset in the live assistant (`assist`). The D6 and D7 replays keep the simulator their rules were decided with (no rookie offset) until they're rerun as a separate step.
- **If not adopted,** nothing changes.

## Can a correct effect pass?

An 8.5-pick shift moves each rookie about two-thirds of a round earlier. Across the 18 to 31 rookies in each test pool, that should change the predicted chance of being taken in the windows near each rookie's pick. If the habit holds from season to season, the offset fit on three seasons should help in most held-out seasons. 2026 has the fewest rookie picks (10), so it's the most likely season to miss.

<!-- results:start -->
<!-- results:end -->
