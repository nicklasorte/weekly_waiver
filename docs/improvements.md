# Suggested improvements, ranked by the decision they'd change

Drawn from the [system map](system_map.md), the [gaps research](gaps_research.md), and the open items in [plans_and_reviews.md](plans_and_reviews.md). Each improvement has a pass rule to register before it's built, as every other test here has had. All were built and run on Nov 28; results are below.

## Before the Week 13 claims (Dec 1)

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

<!-- results:start -->

## Results (run Nov 28, 2026)

Generated by `scripts/improve_results.py`.

| # | Result | Rule met? | What changed |
|---|---|---|---|
| 1 | Questionable rows 2023–2026 (n = 1,186): Brier better in 4 of 4 seasons (2023 0.216 against 0.226, 2024 0.198 against 0.209, 2025 0.209 against 0.211, 2026 0.214 against 0.222); worst calibration bin off by 0.089 (current model: 0.127). | No | Adopted by Nick despite missing the 0.05 calibration bar (better than the current model on both measures); live in availability.py |
| 2 | 80% range coverage for league starters in the top and starter tiers (fringe tier excluded), 2024–2026, tier-aware against pooled: QB 0.81 against 0.80, RB 0.78 against 0.61, TE 0.77 against 0.51, WR 0.79 against 0.57 (3,497 started rows, keys realigned by the red team review). Fringe tier (19% of starters): QB 0.76, RB 0.57, TE 0.54, WR 0.58; Week 14 and later, all tiers: 0.71 (720 rows). | Yes | Live ranges now tier-aware; read fringe and playoff-week ranges as narrow |
| 3 | Vacated RB rows (n = 142; the registered 143 counted the frame before the first review rebuilt the panel, and every current row has both predictions): -0.115 (95% interval -0.255 to +0.022), better in 2 of 4 seasons, 1 tied. | No | Checklist item 3 no longer cites E6 |
| 4 (DST) | Weekly rank correlation, Vegas plus wind against Vegas: 2024 0.401 against 0.396, 2025 0.237 against 0.260, 2026 0.393 against 0.412; rises in 1 of 3 (2023 had no earlier season to fit). | No | No change |
| 4 (K) | Weekly rank correlation, Vegas plus wind against Vegas: 2024 0.128 against 0.106, 2025 0.171 against 0.146, 2026 0.031 against 0.022; rises in 3 of 3 (2023 had no earlier season to fit). | Yes | Kicker wind check added to the weekly prompt (no free forecast feed, so not automated) |
| 5 | `src/snapshot.py` saves lines, injury reports, ESPN and RotoWire projections with a UTC timestamp; `as_of()` reads the latest snapshot before a given time. First Week 14 snapshot taken Nov 28. | Yes (check) | Added to weekly prompt step 1 |
| 6 | 18 team-matchups: lineups differed in 1, better in 1, worse in 0. Two method notes (red team RT-16): Week 2 starts from the ESPN lineup's Week 1 margin even where the lineups differed, and tiers rank ESPN projections among rostered players while the spreads come from tiers ranked among all players; with 1 of 18 lineups differing, neither can change the verdict. | No | ESPN keeps setting lineups |
| 7 | WR and TE rows, 2023–2026 (n = 10,668): +0.0088 (95% interval -0.0045 to +0.0218), better in 1 of the 3 seasons with route data (2026 participation isn't published); 2014–2022 (route data from 2016): -0.0003 (95% interval -0.0043 to +0.0038). | No | No change |
| 8 | Monotone pick-value curve from 416 league picks (mid-round values: Round 1 88.1, Round 8 0.1, Round 15 -44.7). Keepers with P(surplus > 0) of 0.7 or more: Emmett Johnson (0.72). | Yes (check) | `python -m src.draft keepers_v2` replaces the noisy slot values |
| 9 | Bagged spread (10 refits on 90% of players), Week 12: median QB 0.77, RB 0.53, TE 0.33, WR 0.23 points. `is_tie` labels a gap smaller than the spread of the gap as a tie. | Yes (check) | Weekly prompt step 3 |
| 10 | `src/props_snapshot.py` flattens The Odds API player props; it runs only with an `ODDS_API_KEY`, which needs a free sign-up. | Blocked | Waiting for a key |
| 11 | Week 13 live rosters with the red team fixes (byes, ESPN's weekly projections for every roster, injury cases for Walker and Purdy, keeper flags): 29 trades pass in every case and both views; 11 give a flagged keeper; 25 have ESPN numbers for every player moved. Top: give Rashee Rice, Tony Pollard to team 5 for Bijan Robinson, Tyler Shough (worst case +7.9 over Weeks 14–17). | Yes (check) | Weekly prompt step 6; check the trade on ESPN before offering |
| 12 | Return after an Out tag, fit 2014–2022, tested 2023–2025: k=1 0.21 against 0.27 (n = 874), k=2 0.37 against 0.45 (n = 815), k=3 0.47 against 0.53 (n = 730), k=4 0.50 against 0.58 (n = 659), k=5 0.54 against 0.56 (n = 618); largest gap 0.079. | Yes | Board weights Out players by these rates and never drops an Out or IR player |
| 13 | First game back after 2+ missed team games (802 rows), residual minus the season's other rows: 2023 -1.32, 2024 -0.96, 2025 -1.25, 2026 +0.05; pooled -1.02 (95% interval -1.40 to -0.67); QB -2.98, others -0.71. | Yes | `ranges` shifts returning players by these offsets |
| 14 | Playoff-week quantiles on 572 started, non-fringe rows from Week 14 on (2024–2025; 2026 has none yet): coverage 0.759 against 0.752 for the current method; by position QB 0.75, RB 0.72, TE 0.72, WR 0.80. | No | No change; playoff ranges still run narrow |

<!-- results:end -->


## Gap review rules (registered Nov 28, 2026, before any run)

From the gaps review (`reviews/red-team/2026-11-28-gaps.md`). Row counts were taken before registering.

**#12. Return rates after an Out tag (RT-31).**
- **Rows:** skill players tagged Out for a regular-season week *t* (nflverse injuries), whose team plays in week *t* + *k*. "Played" means a stats row in week *t* + *k* (a skill player who played without a stat line counts as not playing).
- **Method:** the share who played, by *k* = 1 to 5, fit on 2014–2022 (2,344 to 1,817 rows per *k*).
- **Pass:** on 2023–2025 (874, 815, 730, 659, and 618 rows for *k* = 1 to 5), the fitted rate is within 0.10 of the actual rate for every *k*.
- **If it passes:** the playoff board multiplies an Out (not IR) player's weekly points by the rate for weeks after his tagged week (0 for the tagged week). **If it fails:** the board counts Out players at full points. **Either way:** the board never proposes dropping an Out or IR player.

**#13. First game back (RT-35).**
- **Rows:** default-projection (`hgb_all_vegas_rbv`) walk-forward rows, 2023–2026, whose target game follows 2 or more missed team games (the reviewer counted at least 165 per season).
- **Measure:** residual (actual minus predicted) on those rows, minus the same season's mean residual on all other rows.
- **Pass:** negative in at least 3 of the 4 seasons, and the pooled player-cluster bootstrap 95% interval below zero. The run stops and the rule becomes 3 of 3 if any season has fewer than 30 rows.
- **If it passes:** `ranges` shifts `q10`, `q50`, `q90`, and `exp_next` by the measured offset (QBs on their own, other positions pooled) for players returning from 2 or more missed games. ESPN still sets lineups. **If it fails:** no change.

**#14. Playoff-week ranges (RT-52).**
- **Rows:** league-started, non-fringe rows with target week 14 or later, 2024–2026 (572 rows).
- **Method:** tier quantiles fit only on rows with target week 14 or later from earlier seasons.
- **Pass:** pooled 80% coverage between 0.77 and 0.83, and no position with 50 or more rows below 0.70.
- **If it passes:** `ranges` uses these quantiles when the target week is 14 or later. **If it fails:** no change, and the weekly prompt keeps saying playoff ranges run narrow.
