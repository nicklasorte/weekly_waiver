# Suggested improvements, ranked by the decision they'd change

Drawn from the [system map](system_map.md), the [gaps research](gaps_research.md), and the open items in [plans_and_reviews.md](plans_and_reviews.md). Each improvement has a pass rule to register before it's built, as every other test here has had. None is built yet.

## Before the Week 14 claims (Dec 1)

| # | Improvement | Decision it changes | Pass rule (register before building) | Effort |
|---|---|---|---|---|
| 1 | **Calibrate Questionable players, with a team-tendency term.** Players predicted 0.90–0.95 to play played 0.78. Add each team's past Questionable play rate and recalibrate within the Questionable group. | Who might sit; insurance-board order | Brier score on Questionable rows, 2023–2026 walk-forward, better than the current model in 3 of 4 seasons, and calibration within 0.05 in every 0.1 bin with 30 or more rows | Half a day |
| 2 | **Tier-aware ranges.** Compute residual quantiles by projection tier. Startable players' 80% ranges cover only 51–63% today. | Tie-breaks and two-week ranges | Coverage of 0.75–0.85 for startable players at every position, on league-started rows, 2024–2026 | Half a day |
| 3 | **Re-score `hgb_all_vegas_rbv` against `hgb_all_vegas` on one frame.** The red team found the overall gain is a null. | Whether vacated-carries handcuff claims cite evidence | Same rule as the original E6 (3 of 4 seasons, interval below zero) on the 143 vacated rows; if it fails, the checklist drops the E6 claim | An hour |

## During the playoffs (Weeks 14–17)

| # | Improvement | Decision it changes | Pass rule | Effort |
|---|---|---|---|---|
| 4 | **Wind for K and D/ST.** Add game wind (and dome) to the streamer projections. | D/ST and kicker choice | Rank correlation with points rises in 3 of 4 seasons, 2023–2026, for D/ST or K | Half a day |
| 5 | **Record what was known at run time.** Snapshot Tuesday and Wednesday lines, injury reports, and projections each week. That's the fix for the red team's timing finding. | Every backtest of a midweek decision | Pipeline check: each weekly run saves a dated snapshot, and a backtest can read features as of that snapshot | Half a day, then weekly |
| 6 | **Two-week win probability for the matchup.** Pick the lineup with the highest chance to beat your opponent, using calibrated ranges (needs #2). | Close lineup calls in a two-week matchup | On the 9 past winners-bracket matchups, the win-probability lineup's realized margin beats the ESPN lineup's in at least 6 | A day |

## Offseason (before the July draft refresh)

| # | Improvement | Decision it changes | Pass rule | Effort |
|---|---|---|---|---|
| 7 | **Route features from participation data (X5).** Route share, targets per route, and yards per route, season to date and last 3. | Weekly projections; WR and TE pickups | Same rule as X1 (3 of 4 seasons, interval below zero, 2014–2022 replication in direction), for WR and TE rows | 1–2 days |
| 8 | **Monotone pick-value curve for keepers, with inflation.** Fit pick value on all 12 teams' non-keeper picks (about 48 per round, not 2–3). Adjust for 21–31 keepers a year, and report P(surplus > 0). | Which players to keep | The curve is monotone, and keeper surplus intervals are reported. Decision rule: keep only players with P(surplus > 0) of 0.7 or more | Half a day |
| 9 | **Bag the weekly model.** Average 10 subsample fits and report the spread. | Tie thresholds in every tool | The spread is computed for every projection, and a gap smaller than the spread is labeled a tie | Half a day |
| 10 | **Snapshot weekly player props from 2027 on,** then test them as a source after one season. | Weekly projections | Same rule as S1, run after the 2027 season | An hour to set up |
| 11 | **Trade search.** Search trades that raise your playoff-week lineup points more than the partner's. | Trade offers before the deadline | Each proposed trade must raise your projected Weeks 14–17 lineup points by more than the projection spread from #9 | 1–2 days |

## A bigger change to consider

**Grade every decision automatically.** The ledger already grades claims. It could also grade each lineup, D/ST, and keeper call against the best alternative available at the time, so the season produces its own evidence about which tools help. That needs #5's run-time snapshots first.

## Not worth doing now

- **FTN charting features:** context without a clear decision they'd change. Revisit after #7.
- **Following the most accurate individual experts:** FantasyPros' leaderboards change every year, and this repo hasn't tested whether accuracy persists.

## Clarification for #6 (registered Nov 28, 2026, before any #6 code ran)

The #6 rule didn't say whose lineup is tested or how ties count. It's applied to both teams in each of the 9 winners-bracket matchups (18 team-matchups), for each week with ESPN projections (Weeks 15–17, since Week 18 has none). At each week, the win-probability lineup maximizes the chance of winning the two-week matchup. That chance uses ESPN projections as means, tier-based spreads from the lab's past errors, the first week's actual margin when deciding the second week, and the opponent's ESPN-best lineup. K and D/ST are left as they are.

It passes if the win-probability lineup's realized points beat the ESPN lineup's in at least two-thirds of the team-matchups where the two lineups differ, and in at least 6 team-matchups. Otherwise ESPN keeps setting lineups.
