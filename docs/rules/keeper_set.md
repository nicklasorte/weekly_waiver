# Keeper-set rule (registered Nov 28, 2026, before the run)

Two reviews found that the keeper rule's probability cutoff, P(surplus > 0) ≥ 0.70, is the wrong rule, and that its error SDs are too narrow (`reviews/red-team/2026-11-28-gaps.md`, second check of RT-40 and RT-41). This file registers a replacement: a rule that picks a keeper *set*. It also registers a backtest that can fail. The rule replaces the v2 flags only if it passes.

## The rule

For the keeper decision before season *s*:

1. **Eligible players.** Each team's skill players (QB, RB, WR, TE) on its final roster of season *s* − 1 (scoring period 18, IR included), except players the team kept in season *s* − 1.
2. **Cost round** *c<sub>i</sub>*. The round the player was drafted in season *s* − 1, by any team. An undrafted player costs Round 15, and a team's second undrafted keeper costs Round 14. A third or fourth undrafted keeper also costs Round 14; the league data has none, so this is an assumption.
3. **Player value.** E[max(0, realized VOR in *s*) | position, November dynasty position rank]. The fit is a non-increasing isotonic regression on log rank, by position, over pairs from seasons 2021 to *s* − 1 (complete seasons only). The rank comes from the last FantasyPros dynasty-overall scrape in November of the year before each season. A player missing from the list gets rank (players listed at his position) + 1, and the fit clips him to its last value.
4. **Realized VOR.** Season points in Weeks 1–17 minus the replacement total, which is the *k*-th best total at the position among all players (*k* = league starters with the FLEX split, `src.draft.starters`). A mapped player with no games scores 0.
5. **Slot value.** Mean max(0, realized VOR) of non-keeper league skill picks in round *c<sub>i</sub>*, seasons 2023 to *s* − 1. Rounds 13, 14, and 15 share one pooled mean, because they hold 4 to 6 skill picks in 2023 (`outputs/draft/keeper_set_counts.json`).
6. **Surplus.** *S<sub>i</sub>* = player value − slot value.
7. **Set.** K\* is the set of at most 4 players with the largest total surplus, found by checking every subset. A player joins only if he adds more than 0. With two undrafted players, the set pays one Round 15 and one Round 14 slot.
8. **Flags.** A player is flagged if he's in K\*, or if *S<sub>i</sub>* ≥ (the smallest *S<sub>j</sub>* in K\*) − (the bootstrap SE of *S<sub>i</sub>* − *S<sub>j</sub>*). The bootstrap draws 1,000 times; each draw resamples the fit pairs within position and the slot picks within round.

Code: `src.draft.realized_vor`, `november_dynasty`, `iso_value`, `slot_means`, `set_value`, `best_keeper_set`, and `v3_flags` (`tests/test_keeper_set.py`).

## Data

Counts are in `outputs/draft/keeper_set_counts.json` (`scripts/keeper_set_backtest.py count`):

- Every team kept in 2024, 2025, and 2026: 36 team-seasons and 80 keepers (28, 21, and 31).
- All 36 team-seasons are feasible. Every eligible player and every slot pick maps to nflverse stats; every in-pool dynasty row maps to an nflverse ID.
- Fit pairs: 1,097 for 2024 (2021–2023), 1,455 for 2025, and 1,872 for 2026.
- Slot picks: 155 for 2024 (2023 only), 282 for 2025, and 417 for 2026.
- One actual keeper breaks the eligibility rule: Jaylen Warren, kept by team 2 in 2024 (Round 12) and again in 2025 (Round 13). The actual-keepers arm counts him at Round 13. The rule never considers a prior-season keeper.

**2026 realized values.** The 2026 season has Weeks 1–11 complete. The backtest uses Weeks 1–11 for the 2026 replacement level and player totals, then scales VOR by 17/11. The 2026 team-seasons stay in the pooled total, because excluding them drops a third of the units. No fit uses 2026 outcomes. The backtest also reports 2024–2025 alone; that subset doesn't decide the outcome.

## Backtest

For each team-season, *k* is the number of players the team actually kept. Three arms choose up to *k* players:

- **Rule.** K\* with at most *k* players, fit only on data before the season.
- **Actual.** The team's actual keepers, at the rounds they actually cost.
- **v2.** The current rule rebuilt with data before the season: model A (isotonic fit of preseason-ECR points on log rank, seasons before *s*) applied to the November dynasty rank, VOR against the board's replacement level, the league pick-value curve (`pick_value_curve`) fit on 2023 to *s* − 1 non-keeper skill picks at a mid-round pick, and D1 model A errors from seasons before *s* (`d1_rows.csv.gz`). Undrafted players cost Round 15. It keeps the top *k* players with P(surplus > 0) ≥ 0.70 (`v2_choice`); a player missing from the dynasty list has no value and isn't kept.

**Realized surplus** of a set: the sum of its players' max(0, realized VOR in *s*) minus the sum of its realized slot values. A realized slot value is the mean max(0, realized VOR) of that season's non-keeper league skill picks in the round, with Rounds 13–15 pooled. An empty set scores 0, which is the value of drafting with the pick.

**Pass rule.** Both of these comparisons must hold, pooled over the 36 team-seasons:

- Rule − actual: the pooled total is above 0, and the 2.5th percentile of 2,000 team-season bootstrap totals (seed 0) is above 0.
- Rule − v2: the same test.

**Outcomes.**

- **Pass**: both comparisons hold. Then `keeper_set_v3` is built test-first and writes `outputs/draft/keepers_v3.json`, and `src.trades.keeper_flags` and `main` switch to the v3 flags test-first.
- **Fail against actual**, **fail against v2**, or **fail against both**: the comparison named didn't hold. The v2 flags stay.
- **Tie**: a pooled total of exactly 0 (for example, the rule and v2 choose the same sets everywhere) doesn't beat it, so it fails that comparison.

**Can a correct rule pass?** `scripts/keeper_set_power.py` simulates 36 team-seasons with the league's keeper counts. A rule that knows each player's expected surplus passes one comparison 10%–15% of the time against a chooser with noise SD 15, 33%–42% at SD 30, and 53%–76% at SD 50, with luck SD 60–80 (`outputs/draft/keeper_set_power.json`). Luck SDs that size match the dynasty errors the second check measured (53–98). So the test can pass, but only against a clearly worse chooser. A fail doesn't show the rule is worse.

## Future-keeper targets (method, not a pass rule)

`scripts/keeper_targets_2027.py` writes `outputs/draft/keeper_targets_2027.csv`:

- Players on rival rosters (`data/history/league/rosters_live_2026_wk13.csv`, team ≠ 7), skill positions, not kept in 2026.
- Cost round: their 2026 draft round, or Round 15 if undrafted.
- *S* from the rule above for 2027: the November 27, 2026 dynasty ranks, pairs from 2021–2025, and slot picks from 2023–2025.
- **Young-player correction.** For each season from 2022 to 2025, fit on earlier seasons and predict that season's pairs. The correction is the mean forward residual (realized − predicted max(0, VOR)) of players aged 24 or younger (season minus birth year) minus the mean of older players. It's added to young players' *S*, and its own bootstrap draw (residual rows resampled) goes into each draw.
- **Target.** The 2.5th percentile of *S* over 1,000 draws is above 0.

<!-- results:start -->
## Results

Written by `scripts/keeper_set_results.py` from `outputs/draft/keeper_set_backtest.json`, `outputs/draft/keeper_set_backtest_rows.csv`, and `outputs/draft/keeper_targets_2027.json`.

**Outcome: fail against both.** The v2 flags stay; `keeper_set_v3` isn't built, and `src.trades` is unchanged.

Units: 36 team-seasons, 80 actual keepers. Players kept: rule 79, v2 53, actual 80. The rule chose the same set as the team in 5 team-seasons and the same set as v2 in 5. 2026 uses Weeks 1–11, scaled to 17.

Pooled realized surplus: rule +873.9, actual +2052.6, v2 +620.0.

| Comparison (all 3 seasons) | Pooled total | 95% interval | By season | Better / worse / same |
|---|---|---|---|---|
| Rule − actual | -1178.6 | -2144.4 to -332.7 | 2024 -95.8, 2025 +86.3, 2026 -1169.2 | 9 / 20 / 7 |
| Rule − v2 | +254.0 | -354.2 to +796.4 | 2024 +237.2, 2025 +268.5, 2026 -251.7 | 17 / 14 / 5 |

2024–2025 only (complete seasons; reported, doesn't decide):

| Comparison | Pooled total | 95% interval | By season | Better / worse / same |
|---|---|---|---|---|
| Rule − actual | -9.5 | -460.6 to +412.7 | 2024 -95.8, 2025 +86.3 | 8 / 10 / 6 |
| Rule − v2 | +505.7 | +169.5 to +838.2 | 2024 +237.2, 2025 +268.5 | 14 / 6 / 4 |

### Future-keeper targets

120 eligible rival skill players (174 rival roster rows; 120 listed in the 2026-11-27 dynasty ranks). Fit pairs 1872, slot picks 417.

Young-player bias (aged 24 or younger minus older, forward residuals 2022–2025, 399 young and 1139 older rows): -1.6 points (interval -5.0 to +1.5). Residual rows are resampled within age group, so every draw has both groups.

Targets (2.5th percentile of S above 0): 6. The interval covers the estimate of the expected surplus, not one player's season, which varies far more.

| Player | Team | Pos | Cost round | Dynasty rank | Age 2027 | S | Interval |
|---|---|---|---|---|---|---|---|
| Jordyn Tyson | 5 | WR | 15 (undrafted) | WR21 | 23 | +30.5 | +17.2 to +41.9 |
| Jonah Coleman | 2 | RB | 15 (undrafted) | RB23 | 24 | +21.5 | +1.0 to +34.6 |
| Jordan Love | 11 | QB | 13 | QB10 | 29 | +16.3 | +2.6 to +30.4 |
| Parker Washington | 6 | WR | 6 | WR19 | 25 | +16.0 | +1.4 to +29.1 |
| Carnell Tate | 10 | WR | 5 | WR14 | 22 | +15.2 | +1.7 to +30.3 |
| Denzel Boston | 12 | WR | 11 | WR30 | 24 | +10.7 | +0.2 to +20.5 |
<!-- results:end -->
