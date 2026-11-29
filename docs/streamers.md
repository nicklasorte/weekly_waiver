# K and D/ST streaming: plan and results

**Status:** plan registered Fri Nov 27, 2026, before any streaming code ran. Results are added below the plan in a later commit.

Code: `src/streamers.py`. Evaluate: `python -m src.streamers eval`. Rank a week: `python -m src.streamers rank --season 2026 --week 14`.

## Why

The playoff pickup scorer covers QB, RB, WR, and TE only. In this league the one bench move with measured playoff value is a good D/ST for the semifinal week (Nov 24 semifinal simulation: about +2.5 points of win chance). The October research found one usable signal for each:

- **D/ST:** the opponent's implied total. Spearman −0.33 with D/ST points on 684 rostered unit-weeks in 2023–2026; project doc `ncfom-research-findings-2026-10.md`.
- **Kickers:** their own team's implied total, a weak signal.

This test makes those findings a tool and checks them walk-forward.

## Data

- **Points:** every rostered D/ST and K unit-week in this league, from `data/history/league/roster_points_espn_proj.csv`: 2023–2025 Weeks 1–17 and 2026 Weeks 1–11, league scoring, with ESPN's projection.
- **Teams:** D/ST team from the unit's name (for example "Lions D/ST" is DET). A kicker's team is his latest nflverse team that season, up to the week.
- **Betting lines and scores:** nflverse `games.csv` gives implied totals and points scored to date.
- **Excluded:** rows where the unit's team has no game that week (byes).

## Predictors (per position, fit on earlier seasons only)

- **Baseline:** the unit's season-to-date points per game before the week, or the training-season position average if he has no earlier game.
- **Vegas:** a + b × implied total. For D/ST that's the opponent's; for K it's his own team's.
- **Scoring average:** a + b × points per game so far this season. For D/ST that's the opponent's points scored; for K it's his own team's. This one is usable before betting lines post (Weeks 14–17 aren't posted on Nov 27).
- **ESPN's projection:** reported for reference only. It exists only in the week itself.

## Test

- **Seasons:** 2024, 2025, and 2026 through Week 11, each trained on all earlier seasons back to 2023.
- **Metric:** MAE on next-week points. Within-week rank correlation is reported alongside.
- **Comparisons:** paired difference against the baseline, with a bootstrap that resamples whole units (NFL team for D/ST, kicker for K), 2,000 draws.

## Decision rules

- **S1, with lines:** for each position, Vegas is the streaming projection when lines are posted if it beats the baseline in at least 2 of 3 test seasons and its 95% interval lies entirely below zero. Otherwise the baseline is used.
- **S2, before lines:** the scoring average is used when lines aren't posted if it beats the baseline by the same rule. Otherwise, before lines post, the tool shows the baseline and says lines aren't out.
- **Scope:** both rules are judged on rostered units only, which are mostly better-than-average units. That means the result may understate how much a matchup signal helps choose among free agents.


---

## Results (added after the run)

Run Nov 27, 2026. Raw output: `outputs/experiments/streamers/eval.json` and `unit_weeks.csv`. Rostered unit-weeks matched to a team and game: 1,620 of 1,627 (99.6%).

### D/ST (574 test unit-weeks, 2024–2026)

| Projection | MAE | Within-week rank corr |
|---|---:|---:|
| base | 6.02 | -0.07 |
| vegas | 4.78 | 0.35 |
| scoring | 4.99 | 0.23 |
| ESPN projection (reference) | 4.91 | 0.24 |

- **S1 (with lines): Vegas.** Against the baseline: -1.24 (interval -1.48 to -1.02, better in 3 of 3 seasons).
- **S2 (before lines): scoring average.** -1.03 (interval -1.27 to -0.82, better in 3 of 3 seasons).
- **A defense's own season average has no predictive value** (rank correlation -0.07). The matchup is what matters, as the October research found.
- **On these rows, the Vegas projection also beat ESPN's own D/ST projection** on both MAE and ranking. That comparison wasn't registered, so treat it as descriptive.

### K (510 test unit-weeks)

| Projection | MAE | Within-week rank corr |
|---|---:|---:|
| base | 4.55 | 0.04 |
| vegas | 4.07 | 0.12 |
| scoring | 4.09 | 0.01 |
| ESPN projection (reference) | 3.95 | 0.15 |

- **S1: Vegas** (-0.48 (interval -0.75 to -0.23, better in 3 of 3 seasons)). **S2: scoring average** (-0.45 (interval -0.71 to -0.24, better in 3 of 3 seasons)).
- **The kicker signal is weak.** Rank correlations are 0.15 or less, and ESPN's projection has the lowest MAE. Kicker streaming is close to a coin flip; don't spend waiver priority on it.
- **Part of the MAE gain over the baseline is shrinkage:** a fitted line pulls every projection toward the average, and a noisy unit average doesn't. The rank correlations show the real signal is in D/ST.

### This week's boards (`outputs/playoffs/2026/streamers_wk13.csv`, `wk14.csv`)

- **Week 13 (lines 86% posted):**
  - **Lions D/ST:** 5.7 (16 of 28, vs ATL).
  - **Best available D/STs:** Bills D/ST 10.2, Eagles D/ST 9.4, Cardinals D/ST 7.4. The Bills are 4.5 points over the Lions this week, which matters for the weekly prize.
  - **Jake Bates (DET):** 9.1 (4 of 33). Best available kickers: Jason Myers 9.6, Eddy Pineiro 9.2, Evan McPherson 9.1.
- **Week 14 (semifinal week 1, no lines yet, scoring average):**
  - **Lions D/ST:** 7.8 (7 of 30, vs TEN).
  - **Best available D/STs:** Raiders D/ST 8.5, Patriots D/ST 8.1, Falcons D/ST 8.0.
  - **Lions against the field:** the gap to the best available defense is under 1 point, smaller than the Nov 24 simulation assumed. Recheck when Week 14 lines post (around Dec 6–8).
- **Caveat:** these were judged on rostered units only, which skew toward good defenses.

## Two-week D/ST rule (RT-07, registered Nov 28, 2026, before any run)

The red team found that single-week Vegas gaps of 2–3 points still gained about 3.5 points on average, but the registered rule moves only on 3 or more. A playoff matchup lasts two weeks, so this rule is tested on two-week windows.

- **Population:** pairs of rostered D/ST units in the same two-week window (weeks *w* and *w* + 1) of 2024, 2025, and 2026, with both units rostered in both weeks. Projections are the walk-forward Vegas projections (`streamers.predictions`, `p_vegas`), fit on earlier seasons only. Free-agent units aren't in the data, so the population is rostered units only.
- **Gap:** the difference between the two units' summed two-week projections.
- **Test band:** gaps from 2 to under 6 points, the band where the current rule (3 or more in one week, about 6 over two weeks) mostly doesn't act.
- **Gain:** the higher-projected unit's realized two-week points minus the lower one's. A gain of exactly 0 counts as 0.
- **Data available (counted before registering):** 345, 312, and 185 pairs in the band, over 16, 16, and 10 season-weeks. So the rule asks for seasons, not weeks.
- **Pass:** the band's mean gain is above 0, with the 95% bootstrap interval (resampling season-weeks) above 0, in at least 2 of the 3 seasons.
- **If it passes:** the weekly prompt's D/ST rule for a two-week matchup becomes "switch when the summed two-week Vegas gap is 2 or more and the better unit is a free agent (no waiver priority spent)". The 3-point single-week rule stays for waiver claims.
- **If it fails (1 or 0 seasons):** the 3-point rule stays, and the prompt says smaller gaps are unproven.

<!-- rt07:start -->

### Two-week rule results

Generated by `scripts/rt07_dst_twoweek.py` from `outputs/experiments/streamers/rt07_two_week.json`. Rostered units only, gaps of 2 to under 6 points.

| Season | Pairs | Season-weeks | Mean gain | 95% interval | Higher unit wins | Meets the bar |
|---|---|---|---|---|---|---|
| 2024 | 345 | 16 | +5.75 | +4.12 to +7.19 | 67% | Yes |
| 2025 | 312 | 16 | +5.28 | +2.73 to +7.61 | 64% | Yes |
| 2026 | 185 | 10 | +2.39 | +0.02 to +4.86 | 56% | Yes |

The rule meets the bar in 3 of 3 seasons, so it passes: in a two-week matchup, switch when the summed two-week Vegas gap is 2 or more and the better unit is a free agent.

<!-- rt07:end -->
