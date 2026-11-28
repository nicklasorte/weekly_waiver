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
