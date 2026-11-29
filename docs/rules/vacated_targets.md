# Rule: vacated targets for WR and TE (red-team RT-55)

Registered Nov 28, 2026, before the new idea ran. The red team's exploratory test (three features tried,
definition not recorded) is the reason to look; it isn't evidence for this rule.

## Feature

`vacated_tgt` (`teammate_vacated_targets` in `src/round3.py`): for a player's row in week t, the sum of
the season-to-date target share (`us_tgt_share`, through week t) of every teammate who:

- has a row for the same season, week t, and team (he played in week t),
- has 2 or more games this season, and
- has `report_status` **Out** on the nflverse injury report for the team's next regular-season game
  (`next_status`, the same lookup E6's `vacated_report` uses).

The player's own share never counts. Doubtful, Questionable, a missing status, and a missing share count
as 0. The idea `hgb_all_vegas_rbv_vt` (`src/lab_ideas.py`) is `hgb_all_vegas_rbv` with `vacated_tgt`
added to the WR and TE fits only; QB and RB predictions are unchanged.

**Timing.** `report_status` is the final game-status designation the team files the day before its
game (Friday for a Sunday game). It's known before kickoff and after week t's game. The lab's saved
predictions use it, so in live use the feature is 0 until the target week's report exists; a projection
run Tuesday or Wednesday doesn't see it. A teammate already out in week t has no week-t row and doesn't
count; his absence is already in the player's week-t usage.

## Data (counted before the run; `scripts/vacated_targets_counts.py`)

- Keys (`player_id`, `season`, `week`) are unique in both frames.
- Join: of 1,238 Out reports for QB/RB/WR/TE in 2023–2026, 59 are for players with no frame row that
  season, and none of those 59 names appears in the frame (they never played, not join failures).
  2014–2022: 1 of 2,743 (0.04%) is a name the frame has under another ID.
- Affected WR/TE rows (scored, `vacated_tgt > 0`): 2023–2026 2,083 of 10,668 (2023 506, 2024 584,
  2025 655, 2026 338 through Week 12; 1,385 WR, 698 TE; 432 players; median `vacated_tgt` 0.114).
  2014–2022 4,107 of 24,761 (288 to 605 a season).

## Pass rule

All three must hold. A, B, and C compare `hgb_all_vegas_rbv_vt` minus `hgb_all_vegas_rbv`, absolute
error, on scored rows (`eval_mask`) with both predictions, both ideas run fresh on the same frame. The
interval is the 95% player-cluster bootstrap (2,000 draws, seed 0).

- **A (2023–2026, affected WR/TE rows):** MAE falls in at least 3 of 4 seasons (a season with a change of
  0 within 1e-9 is a tie and doesn't count as a fall), **and** the pooled interval's upper bound is below 0.
- **B (2014–2022 replication, affected WR/TE rows):** the pooled MAE change is below 0. Zero or above fails.
- **C (2023–2026, all scored rows, every position):** the interval's upper bound is +0.002 or less.

**Outcomes.**

- Pass (A, B, and C): `DEFAULT_PROJECTION` in `src/points_lab.py` becomes `hgb_all_vegas_rbv_vt`
  (test first), and `python -m src.points_lab run hgb_all_vegas_rbv_vt` saves its predictions.
- Fail (any of A, B, C fails, including a 2-2 season split or an upper bound of exactly 0): nothing
  changes; the idea stays registered in the lab, and the default stays `hgb_all_vegas_rbv`.
- Sanity stop (not an outcome): if QB or RB predictions differ between the two ideas, the run is a bug;
  fix it and rerun before reading A to C.

## Power (`scripts/vacated_targets_power.py`, base model and outcomes only)

A simulated new model (the base plus a model-to-model perturbation taken from the route-features change,
plus a fixed pull toward the outcome on affected rows) passes part A at these rates: true change 0, 3.5%;
−0.015, 27%; −0.026 (the red team's teammate-out estimate), 48%; −0.04, 82%. The interval half-width is
about 0.029. A correct effect of the size the red team saw passes about half the time; that's what
2,083 rows supply.

<!-- results:start -->
<!-- results:end -->
